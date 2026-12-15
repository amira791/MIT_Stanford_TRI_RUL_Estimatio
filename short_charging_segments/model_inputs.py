"""
Step 4b - Dataset: turns rows of samples.csv into model inputs.

One sample (cell c, prediction cycle t):
  x       (K=10, 3, 64)  V, I, dT over a 0.10 Ah charge window, for cycles t-45, t-40, ..., t
  s       (2,)           [t / 1000, window start / 1.1 Ah]
  bin     int            RUL bin (50-cycle bins, 0..49); for censored cells: bin of the lower bound
  event   int            1 = exact RUL, 0 = censored (RUL >= rul)

Window modes:
  "B"      main design: a window of WINDOW_AH anywhere in the charge (random start in training,
           fixed start in evaluation). The same start is used for all K cycles of a sample.
  "A_end"  comparison: the last WINDOW_A_AH of each charge (shared final stage of all protocols).

Run this file directly to build fold 0, fit the normalizer, time the loader and save a check plot.
"""
import os
import time
import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset as _Base
except ImportError:          # lets you test the data part without torch installed
    torch = None
    _Base = object

DATA = r"X:\129963\Desktop\DR2\3 Contributions\MIT_Stanford_TRI_RUL_Estimatio\dataset\data_clean"

K, SPACING = 10, 5                # cycles per sample and spacing between them
N_POINTS = 64                     # points per window after resampling
WINDOW_AH = 0.10                  # option B window length
WINDOW_A_AH = 0.05                # option A_end window length
BIN_WIDTH, N_BINS = 50, 50        # RUL bins: 0-50, 50-100, ..., 2450+
ANOMALY_AH = 0.025                # drop cycles whose total charge deviates > 25 mAh from neighbours
ANOMALY_HALF_WIN = 10             # neighbours = +-10 cycles
EVAL_STARTS = [0.10, 0.30, 0.50, 0.70]   # Ah, fixed window starts used in evaluation (option B)
HISTORY = "recent"                # "recent": cycles t-45..t | "full": K cycles evenly spaced from REF_CYCLE to t
REF_CYCLE = 10                    # first cycle of a "full" history (early-life reference, like Severson's cycle 10)
DELTA = False                     # add a 4th channel: V minus V of the first cycle of the sequence
LOW_MEMORY = False                # True: store I and T as float16 (~0.9 GB instead of ~1.4 GB for all cells)


# ------------------------------------------------------------------ cell cache
class CellStore:
    """Loads every cell's charge curves once and flags anomalous cycles.
    V is kept in float32 (aging changes are mV-level; float16 steps are ~2 mV at 3.4 V);
    I and T in float16 only if LOW_MEMORY (float16 adds small quantization steps visible in the check plots)."""

    def __init__(self, cell_ids, data=DATA, verbose=True):
        self.cells = {}
        small = np.float16 if LOW_MEMORY else np.float32
        n_bad_total, n_total = 0, 0
        for cid in cell_ids:
            z = np.load(os.path.join(data, "curves", f"cell_{cid:03d}.npz"))
            V, I, T, Q = z["V"], z["I"], z["T"], z["Q"]
            cycles = z["cycles"].astype(int)
            ok = np.isfinite(V) & np.isfinite(I)
            # valid charge range per cycle on the fixed capacity axis
            q_lo = np.array([Q[j][ok[j]].min() if ok[j].any() else np.nan for j in range(len(cycles))])
            q_hi = np.array([Q[j][ok[j]].max() if ok[j].any() else np.nan for j in range(len(cycles))])
            total = q_hi - q_lo
            med = pd.Series(total).rolling(2 * ANOMALY_HALF_WIN + 1, center=True, min_periods=3).median().to_numpy()
            good = np.isfinite(total) & (np.abs(total - med) <= ANOMALY_AH) & (ok.sum(1) >= 100)
            n_bad_total += int((~good).sum())
            n_total += len(good)
            self.cells[cid] = dict(
                cycles=cycles, row={c: j for j, c in enumerate(cycles)},
                good=set(cycles[good].tolist()),
                q_axis=Q[0].astype(np.float32),          # the axis is the same for every cycle of a cell
                V=V.astype(np.float32), I=I.astype(small), T=T.astype(small),
                q_lo=q_lo, q_hi=q_hi)
        if verbose:
            print(f"Loaded {len(cell_ids)} cells | anomalous cycles filtered: {n_bad_total} of {n_total} "
                  f"({100 * n_bad_total / max(n_total, 1):.2f}%)")

    def nearest_good(self, cid, cycle, tol=2):
        good = self.cells[cid]["good"]
        for d in [0] + [x for k in range(1, tol + 1) for x in (-k, k)]:
            if cycle + d in good:
                return cycle + d
        return None


# ------------------------------------------------------------------ dataset
class RULDataset(_Base):
    def __init__(self, samples, store, mode="B", train=True, eval_start=None, norm=None, rng_seed=0):
        """samples: DataFrame with cell_id, t, rul, event (already filtered to the wanted folds)."""
        assert mode in ("B", "A_end")
        self.store, self.mode, self.train, self.eval_start, self.norm = store, mode, train, eval_start, norm
        self.rng = np.random.default_rng(rng_seed)
        keep, self.skipped = [], 0
        for r in samples.itertuples(index=False):
            cyc = self._history(r.cell_id, r.t)
            if cyc is None:
                self.skipped += 1
                continue
            keep.append((r.cell_id, r.t, r.rul, r.event, cyc))
        self.items = keep

    def _history(self, cid, t):
        cyc = []
        if HISTORY == "full":
            targets = np.unique(np.round(np.linspace(REF_CYCLE, t, K)).astype(int))
        else:
            targets = range(t - SPACING * (K - 1), t + 1, SPACING)
        for c in targets:
            g = self.store.nearest_good(cid, c)
            if g is None:
                return None
            cyc.append(g)
        return cyc

    def __len__(self):
        return len(self.items)

    def _window(self, cell, j, start, length):
        """Resample V, I, dT on [start, start+length] using only valid (non-NaN) points."""
        ok = np.isfinite(cell["V"][j]) & np.isfinite(cell["I"][j]) & np.isfinite(cell["T"][j])
        q = cell["q_axis"][ok]
        grid = np.linspace(start, start + length, N_POINTS)
        v = np.interp(grid, q, cell["V"][j][ok].astype(np.float32))
        i = np.interp(grid, q, cell["I"][j][ok].astype(np.float32))
        tt = np.interp(grid, q, cell["T"][j][ok].astype(np.float32))
        return np.stack([v, i, tt - tt[0]])          # temperature as change within the window

    def get_numpy(self, idx):
        cid, t, rul, event, cyc = self.items[idx]
        cell = self.store.cells[cid]
        rows = [cell["row"][c] for c in cyc]
        if self.mode == "B":
            lo = float(np.max(cell["q_lo"][rows]))
            hi = float(np.min(cell["q_hi"][rows])) - WINDOW_AH      # window must fit in all K cycles
            if self.train:
                start = self.rng.uniform(lo, max(lo, hi))
            else:
                start = float(np.clip(self.eval_start if self.eval_start is not None else 0.3, lo, max(lo, hi)))
            x = np.stack([self._window(cell, j, start, WINDOW_AH) for j in rows])
        else:                                                       # A_end: last WINDOW_A_AH of each charge
            x = np.stack([self._window(cell, j, cell["q_hi"][j] - WINDOW_A_AH, WINDOW_A_AH) for j in rows])
            # NOT the absolute position: q_hi is the total charged capacity, i.e. the state of health itself.
            # A BMS only knows "this is the end of the charge", so the position input is set to 0.
            start = 0.0
        x = x.astype(np.float32)
        if DELTA:                                   # change of the voltage curve since the first cycle
            x = np.concatenate([x, x[:, :1] - x[:1, :1]], axis=1)
        if self.norm is not None:
            x = (x - self.norm["mean"][None, :, None]) / self.norm["std"][None, :, None]
        s = np.array([t / 1000.0, start / 1.1], np.float32)
        b = min(int(rul // BIN_WIDTH), N_BINS - 1)
        return x, s, b, int(event), int(rul), int(cid), int(t)

    def __getitem__(self, idx):
        x, s, b, e, rul, cid, t = self.get_numpy(idx)
        if torch is None:
            return x, s, b, e, rul, cid, t
        return dict(x=torch.from_numpy(x), s=torch.from_numpy(s), bin=torch.tensor(b), event=torch.tensor(e),
                    rul=torch.tensor(rul), cell_id=torch.tensor(cid), t=torch.tensor(t))


def fit_normalizer(train_ds, n=2000, seed=0):
    """Channel mean/std from TRAINING samples only (no information from test folds)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train_ds), size=min(n, len(train_ds)), replace=False)
    saved, train_ds.norm = train_ds.norm, None
    xs = np.stack([train_ds.get_numpy(i)[0] for i in idx])        # (n, K, 3, 64)
    train_ds.norm = saved
    mean = xs.mean(axis=(0, 1, 3))
    std = xs.std(axis=(0, 1, 3)) + 1e-6
    return dict(mean=mean.astype(np.float32), std=std.astype(np.float32))


def make_fold(test_fold, mode="B", data=DATA):
    """Train = all other folds, test = test_fold. Returns (train_ds, test_dss) where test_dss has one
    dataset per fixed evaluation start for option B (or a single one for A_end)."""
    samples = pd.read_csv(os.path.join(data, "samples.csv"))
    store = CellStore(sorted(samples.cell_id.unique()), data)
    tr = samples[samples.fold != test_fold]
    te = samples[samples.fold == test_fold]
    train_ds = RULDataset(tr, store, mode=mode, train=True)
    norm = fit_normalizer(train_ds)
    train_ds.norm = norm
    if mode == "B":
        test_dss = {s0: RULDataset(te, store, mode=mode, train=False, eval_start=s0, norm=norm) for s0 in EVAL_STARTS}
    else:
        test_dss = {"end": RULDataset(te, store, mode=mode, train=False, norm=norm)}
    return train_ds, test_dss, norm, store


def plot_check(ds, out_png, n=4, seed=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    fig, axes = plt.subplots(3, n, figsize=(4 * n, 8), squeeze=False)
    for col, i in enumerate(idx):
        x, s, b, e, rul, cid, t = ds.get_numpy(i)
        for ch, name in enumerate(["V", "I", "dT"]):
            for k in range(K):
                axes[ch, col].plot(x[k, ch], color=(k / K, 0.2, 1 - k / K), lw=0.9)
            axes[ch, col].set_ylabel(name + (" (normalized)" if ds.norm else ""))
        axes[0, col].set_title(f"cell {cid}, t={t}\nRUL={rul}{'' if e else '+'} (bin {b}), start={s[1]*1.1:.2f} Ah",
                               fontsize=9)
    axes[2, 0].set_xlabel("point in window (blue = oldest cycle, red = cycle t)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    for mode in ["B", "A_end"]:
        print(f"\n===== mode {mode}, test fold 0 =====")
        train_ds, test_dss, norm, store = make_fold(0, mode=mode)
        print(f"train samples: {len(train_ds)} (skipped, no usable history: {train_ds.skipped})")
        for k, d in test_dss.items():
            print(f"test samples (start {k}): {len(d)} (skipped: {d.skipped})")
        print("channel mean:", np.round(norm["mean"], 4), " std:", np.round(norm["std"], 4))
        t0 = time.time()
        for i in range(200):
            train_ds.get_numpy(i % len(train_ds))
        print(f"speed: {(time.time() - t0) / 200 * 1000:.1f} ms per sample")
        x = train_ds.get_numpy(0)[0]
        print("one sample x shape:", x.shape, "| any NaN:", bool(np.isnan(x).any()))
        plot_check(train_ds, os.path.join(DATA, f"check_inputs_{mode}.png"))
        print("saved", os.path.join(DATA, f"check_inputs_{mode}.png"))
        del store