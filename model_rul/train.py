"""
Step 5 - Train the 1D-CNN + GRU with the censoring-aware loss on one leave-protocol-out fold,
then evaluate on the held-out protocols (preliminary results).

Usage:
    python train.py --fold 0 --mode B          # main design
    python train.py --fold 0 --mode A_end      # comparison (shared final stage)
    python train.py --fold 0 --mode B --drop_censored   # ablation: discard censored cells

Splits inside the training folds (all by PROTOCOL, never by cycle or by cell):
    training protocols   80%  -> fit the network
    calibration protocols 20% -> early stopping + conformal correction of the lower bound

Outputs in DATA/results/<run name>/:
    metrics.json        MAE / RMSE / C-index / coverage, per evaluation window start
    predictions.csv     one row per test sample: true RUL, predicted median, raw and conformal lower bounds
    model.pt            trained weights + normalizer
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import importlib.util

# full path of dataset.py (change it if you move the file)
DATASET_PY = r"X:\129963\Desktop\DR2\3 Contributions\MIT_Stanford_TRI_RUL_Estimatio\model_rul\model_inputs.py"
if not os.path.exists(DATASET_PY):                       # fallback: dataset.py next to this script
    DATASET_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.py")
_spec = importlib.util.spec_from_file_location("dataset", DATASET_PY)
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

ALPHA = 0.10            # target: lower bound holds for 90% of samples


# ------------------------------------------------------------------ model
class CNNGRU(nn.Module):
    def __init__(self, n_ch=3, n_scalar=2, emb=32, hid=64, n_bins=D.N_BINS, dropout=0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_ch, 16, 5, padding=2), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, emb, 5, padding=2), nn.BatchNorm1d(emb), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.gru = nn.GRU(emb + n_scalar, hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, n_bins))

    def forward(self, x, s):                      # x: (B, K, C, L), s: (B, 2)
        B, K, C, L = x.shape
        e = self.cnn(x.reshape(B * K, C, L)).reshape(B, K, -1)          # one vector per cycle
        e = torch.cat([e, s[:, None, :].expand(B, K, s.shape[1])], dim=2)
        _, h = self.gru(e)
        return self.head(h[-1])                   # logits over RUL bins


def censored_nll(logits, b, event):
    """event=1: -log P(bin = b);  event=0: -log P(bin >= b)  (life known to be at least the observed one)."""
    logp = torch.log_softmax(logits, dim=1)
    exact = logp.gather(1, b[:, None]).squeeze(1)
    mask = torch.arange(logits.shape[1], device=logits.device)[None, :] >= b[:, None]
    at_least = torch.logsumexp(logp.masked_fill(~mask, -1e9), dim=1)
    return -(event * exact + (1 - event) * at_least).mean()


# ------------------------------------------------------------------ prediction helpers
def predict(model, loader, device):
    model.eval()
    out = {k: [] for k in ["p", "rul", "event", "cell_id", "t"]}
    with torch.no_grad():
        for batch in loader:
            p = torch.softmax(model(batch["x"].to(device), batch["s"].to(device)), 1).cpu().numpy()
            out["p"].append(p)
            for k in ["rul", "event", "cell_id", "t"]:
                out[k].append(batch[k].numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def quantile_from_pmf(p, q):
    """q-quantile of the predicted RUL distribution, linear inside the bin."""
    cdf = np.cumsum(p, axis=1)
    j = np.argmax(cdf >= q, axis=1)
    prev = np.where(j > 0, cdf[np.arange(len(j)), j - 1], 0.0)
    frac = (q - prev) / np.maximum(p[np.arange(len(j)), j], 1e-12)
    return (j + np.clip(frac, 0, 1)) * D.BIN_WIDTH


def c_index(pred, rul, event, max_n=4000, seed=0):
    """Harrell's C: among comparable pairs (shorter one is an observed EOL), share ranked correctly."""
    rng = np.random.default_rng(seed)
    if len(pred) > max_n:
        i = rng.choice(len(pred), max_n, replace=False)
        pred, rul, event = pred[i], rul[i], event[i]
    shorter = (rul[:, None] < rul[None, :]) & (event[:, None] == 1)
    conc = (pred[:, None] < pred[None, :]) & shorter
    ties = (pred[:, None] == pred[None, :]) & shorter
    return float((conc.sum() + 0.5 * ties.sum()) / max(shorter.sum(), 1))


def conformal_correction(lb_cal, rul_cal, event_cal, alpha=ALPHA):
    """Split-conformal shift for a lower bound, using calibration samples with observed EOL.
    (With only ~7% censored cells this simple version is used for the preliminary results;
    the censoring-weighted version of Candes et al. comes next.)"""
    m = event_cal == 1
    scores = lb_cal[m] - rul_cal[m]               # > 0 when the bound was too optimistic
    n = len(scores)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(scores)[k - 1])


def metrics(pr, lb_raw, lb_conf):
    med = quantile_from_pmf(pr["p"], 0.5)
    ev = pr["event"] == 1
    err = med[ev] - pr["rul"][ev]
    return dict(
        n_samples=int(len(med)), n_cells=int(len(np.unique(pr["cell_id"]))),
        MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt((err ** 2).mean())),
        C_index=c_index(med, pr["rul"], pr["event"]),
        coverage_raw=float((pr["rul"][ev] >= lb_raw[ev]).mean()),
        coverage_conformal=float((pr["rul"][ev] >= lb_conf[ev]).mean()),
        mean_lower_bound_gap=float((pr["rul"][ev] - lb_conf[ev]).mean()),   # how conservative the bound is
    )


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--mode", default="B", choices=["B", "A_end"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--drop_censored", action="store_true", help="ablation: remove censored cells from training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--history", default="recent", choices=["recent", "full"],
                    help="recent: cycles t-45..t | full: 10 cycles evenly spaced from cycle 10 to t")
    ap.add_argument("--delta", action="store_true", help="add channel: V minus V of the first cycle in the sequence")
    ap.add_argument("--data", default=D.DATA)
    a = ap.parse_args()
    D.HISTORY, D.DELTA = a.history, a.delta

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = (f"fold{a.fold}_{a.mode}" + ("" if a.history == "recent" else "_full") + ("_delta" if a.delta else "")
           + ("_dropcens" if a.drop_censored else "") + f"_seed{a.seed}")
    out_dir = os.path.join(a.data, "results", run)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Run {run} on {device}")

    samples = pd.read_csv(os.path.join(a.data, "samples.csv"))
    cells = pd.read_csv(os.path.join(a.data, "cells_labeled.csv"))
    store = D.CellStore(sorted(samples.cell_id.unique()), a.data)

    # protocol-level split of the training folds into train / calibration
    train_cells = cells[cells.fold != a.fold]
    protos = np.array(sorted(train_cells.protocol_key.unique()))
    rng = np.random.default_rng(a.seed)
    cal_protos = set(rng.choice(protos, size=max(1, int(round(0.2 * len(protos)))), replace=False))
    cal_ids = set(train_cells[train_cells.protocol_key.isin(cal_protos)].cell_id)
    fit_ids = set(train_cells.cell_id) - cal_ids
    if a.drop_censored:
        fit_ids -= set(cells[cells.event == 0].cell_id)

    s_fit = samples[samples.cell_id.isin(fit_ids)]
    s_cal = samples[samples.cell_id.isin(cal_ids)]
    s_test = samples[samples.fold == a.fold]
    print(f"cells: fit {len(fit_ids)} | calibration {len(cal_ids)} | test {s_test.cell_id.nunique()}")

    fit_ds = D.RULDataset(s_fit, store, mode=a.mode, train=True, rng_seed=a.seed)
    norm = D.fit_normalizer(fit_ds)
    fit_ds.norm = norm
    eval_starts = D.EVAL_STARTS if a.mode == "B" else [None]
    cal_dss = {e: D.RULDataset(s_cal, store, mode=a.mode, train=False, eval_start=e, norm=norm) for e in eval_starts}
    test_dss = {e: D.RULDataset(s_test, store, mode=a.mode, train=False, eval_start=e, norm=norm) for e in eval_starts}
    print(f"samples: fit {len(fit_ds)} | calibration {len(next(iter(cal_dss.values())))} "
          f"| test {len(next(iter(test_dss.values())))}")

    fit_loader = DataLoader(fit_ds, batch_size=a.batch, shuffle=True, num_workers=0)
    cal_loaders = {e: DataLoader(d, batch_size=512) for e, d in cal_dss.items()}
    test_loaders = {e: DataLoader(d, batch_size=512) for e, d in test_dss.items()}

    n_ch = fit_ds.get_numpy(0)[0].shape[1]
    model = CNNGRU(n_ch=n_ch).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    best, best_state, bad = np.inf, None, 0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for batch in fit_loader:
            logits = model(batch["x"].to(device), batch["s"].to(device))
            loss = censored_nll(logits, batch["bin"].to(device), batch["event"].float().to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(batch["bin"])
            n += len(batch["bin"])
        # validation loss on calibration protocols (all eval starts)
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for loader in cal_loaders.values():
                for batch in loader:
                    logits = model(batch["x"].to(device), batch["s"].to(device))
                    vl += censored_nll(logits, batch["bin"].to(device), batch["event"].float().to(device)).item() * len(batch["bin"])
                    vn += len(batch["bin"])
        vl /= max(vn, 1)
        print(f"epoch {ep:2d} | train loss {tot / n:.3f} | calibration loss {vl:.3f} | {time.time() - t0:.0f}s")
        if vl < best - 1e-3:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
    model.load_state_dict(best_state)
    torch.save(dict(state=best_state, norm=norm, args=vars(a)), os.path.join(out_dir, "model.pt"))

    # evaluation
    all_metrics, pred_rows = {}, []
    for e in eval_starts:
        pc = predict(model, cal_loaders[e], device)
        corr = conformal_correction(quantile_from_pmf(pc["p"], ALPHA), pc["rul"], pc["event"])
        pt = predict(model, test_loaders[e], device)
        lb_raw = quantile_from_pmf(pt["p"], ALPHA)
        lb_conf = np.maximum(lb_raw - corr, 0)
        key = "end" if e is None else f"start_{e:.2f}Ah"
        all_metrics[key] = dict(conformal_shift=corr, **metrics(pt, lb_raw, lb_conf))
        pred_rows.append(pd.DataFrame(dict(window=key, cell_id=pt["cell_id"], t=pt["t"], rul=pt["rul"], event=pt["event"],
                                           pred_median=quantile_from_pmf(pt["p"], 0.5), lb_raw=lb_raw, lb_conformal=lb_conf)))
    pd.concat(pred_rows).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("\n" + pd.DataFrame(all_metrics).T.round(3).to_string())
    print(f"\nSaved in {out_dir}")


if __name__ == "__main__":
    main()