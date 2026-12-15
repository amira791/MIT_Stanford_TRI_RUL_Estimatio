"""
Step 4a - Look at the charge curves to choose the window design (option A: final 1C+CV stage, option B: anywhere).

Inputs : cells_labeled.csv and curves/cell_XXX.npz (from build_dataset.py / make_labels_splits.py)
Outputs (in DATA/plots_charge/):
  cell_XXX.png           V, I, T vs charged capacity at 5 ages, for a few representative cells
  stage_lengths.csv      for EVERY cell, at 10 ages: total charge, where the fast charge ends, final-stage length
  stage_lengths.png      final-stage length vs fraction of life, all cells (the decision plot)
  console summary        share of cycles where a 0.05 / 0.10 Ah window fits in the final stage
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = r"X:\129963\Desktop\DR2\3 Contributions\MIT_Stanford_TRI_RUL_Estimatio\dataset\data_clean"
OUT = os.path.join(DATA, "plots_charge")
FAST_I = 1.5            # A; above this the cell is in a fast-charge step (1C = 1.1 A)
CV_V = 3.59             # V; at or above this the cell is in the constant-voltage step
WINDOWS = [0.05, 0.10]  # Ah; candidate window lengths
AGES = [0.02, 0.25, 0.50, 0.75, 1.00]   # fractions of T for the per-cell plots
N_EXAMPLE_CELLS = 6


def load_curves(cid):
    return np.load(os.path.join(DATA, "curves", f"cell_{cid:03d}.npz"))


def nearest_cycle(cycles, target):
    return int(cycles[np.argmin(np.abs(cycles - target))])


def stage_info(V, I, Q):
    """Describe one charge curve. Returns dict with total charge, end of fast charge, final-stage length, CV length."""
    ok = np.isfinite(V) & np.isfinite(I)
    if ok.sum() < 10:
        return None
    v, i, q = V[ok], I[ok], Q[ok]
    q_start, q_end = float(q.min()), float(q.max())
    fast = np.flatnonzero(i > FAST_I)
    q_fast_end = float(q[fast[-1]]) if len(fast) else q_start
    cv = np.flatnonzero(v >= CV_V)
    q_cv_start = float(q[cv[0]]) if len(cv) else q_end
    return dict(q_start=q_start, q_end=q_end, charged=q_end - q_start,
                q_fast_end=q_fast_end, final_stage=q_end - q_fast_end,
                cv_length=q_end - q_cv_start, n_valid=int(ok.sum()))


def pick_examples(cells):
    """Representative cells: one per batch, plus the lowest and highest first C-rate, plus the shortest and longest life."""
    ev = cells[cells.event == 1]
    picks = []
    for b in sorted(ev.batch.unique()):
        sub = ev[ev.batch == b]
        picks.append(int(sub.iloc[(sub["T"] - sub["T"].median()).abs().argsort().iloc[0]].cell_id))
    picks += [int(ev.loc[ev.c1.idxmin(), "cell_id"]), int(ev.loc[ev.c1.idxmax(), "cell_id"]),
              int(ev.loc[ev["T"].idxmin(), "cell_id"]), int(ev.loc[ev["T"].idxmax(), "cell_id"])]
    return list(dict.fromkeys(picks))[:N_EXAMPLE_CELLS + 2]


def plot_cell(cell):
    cid, T = int(cell.cell_id), int(cell["T"])
    z = load_curves(cid)
    cycles = z["cycles"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    cmap = plt.get_cmap("viridis")
    for k, a in enumerate(AGES):
        c = nearest_cycle(cycles, max(2, a * T))
        j = int(np.flatnonzero(cycles == c)[0])
        V, I, Tm, Q = z["V"][j], z["I"][j], z["T"][j], z["Q"][j]
        info = stage_info(V, I, Q)
        lab = f"cycle {c} ({a:.0%} of life)" + (f", final stage {info['final_stage']*1000:.0f} mAh" if info else "")
        col = cmap(k / (len(AGES) - 1))
        axes[0].plot(Q, V, color=col, label=lab, lw=1.2)
        axes[1].plot(Q, I, color=col, lw=1.2)
        axes[2].plot(Q, Tm, color=col, lw=1.2)
        if info:
            axes[1].axvline(info["q_fast_end"], color=col, ls=":", lw=0.8)
    axes[0].set_ylabel("Voltage (V)")
    axes[1].set_ylabel("Current (A)")
    axes[2].set_ylabel("Temperature (°C)")
    axes[2].set_xlabel("Charged capacity (Ah)")
    for ax in axes:
        ax.axvline(0.88, color="grey", ls="--", lw=0.8)
        ax.grid(alpha=0.3)
    axes[1].axhline(1.1, color="grey", ls=":", lw=0.8)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Cell {cid} | {cell.protocol} | {cell.batch} | T = {T} ({'EOL' if cell.event else 'censored'})\n"
                 "dashed grey: 0.88 Ah (80% of nominal) | dotted coloured: end of fast charge", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"cell_{cid:03d}.png"), dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    cells = pd.read_csv(os.path.join(DATA, "cells_labeled.csv"))

    # 1) per-cell plots
    ex = pick_examples(cells)
    print("Example cells:", ex)
    for cid in ex:
        plot_cell(cells[cells.cell_id == cid].iloc[0])

    # 2) stage lengths for every cell at 10 ages
    rows = []
    for _, cell in cells.iterrows():
        z = load_curves(int(cell.cell_id))
        cycles = z["cycles"]
        for a in np.linspace(0.05, 1.0, 10):
            c = nearest_cycle(cycles, max(2, a * cell["T"]))
            j = int(np.flatnonzero(cycles == c)[0])
            info = stage_info(z["V"][j], z["I"][j], z["Q"][j])
            if info:
                rows.append(dict(cell_id=int(cell.cell_id), batch=cell.batch, protocol=cell.protocol,
                                 c1=cell.c1, event=int(cell.event), life_frac=round(a, 2), cycle=c, **info))
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(OUT, "stage_lengths.csv"), index=False)

    # 3) decision plot
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for cid, g in st.groupby("cell_id"):
        ax[0].plot(g.life_frac, g.final_stage * 1000, color="tab:blue", alpha=0.25, lw=0.8)
        ax[1].plot(g.life_frac, g.charged * 1000, color="tab:green", alpha=0.25, lw=0.8)
    for w in WINDOWS:
        ax[0].axhline(w * 1000, color="red", ls="--", lw=1)
        ax[0].text(0.02, w * 1000 + 3, f"{w*1000:.0f} mAh window", color="red", fontsize=8)
    ax[0].set(xlabel="Fraction of life (t / T)", ylabel="Final 1C + CV stage length (mAh)",
              title="Option A: room left after the fast charge")
    ax[1].set(xlabel="Fraction of life (t / T)", ylabel="Total charged capacity (mAh)",
              title="Option B: room for a window anywhere in the charge")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stage_lengths.png"), dpi=120)
    plt.close(fig)

    # 4) console summary
    print("\nFinal-stage length (mAh) by fraction of life, over all cells:")
    print((st.groupby("life_frac")["final_stage"].describe()[["min", "25%", "50%", "75%", "max"]] * 1000).round(0).to_string())
    for w in WINDOWS:
        share = st.groupby("life_frac")["final_stage"].apply(lambda s: (s >= w).mean() * 100).round(0)
        print(f"\n% of cells where a {w*1000:.0f} mAh window fits in the final stage (option A):\n{share.to_string()}")
    print("\nTotal charged capacity (mAh) by fraction of life (option B room):")
    print((st.groupby("life_frac")["charged"].describe()[["min", "50%", "max"]] * 1000).round(0).to_string())
    print(f"\nPlots and stage_lengths.csv saved in {OUT}")


if __name__ == "__main__":
    main()