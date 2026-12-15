"""
Step 3 - Labels, protocol groups, leave-protocol-out folds, and the training index.

Inputs  (from build_dataset.py):  cells.csv, cycles.csv
Outputs (same folder):
  cells_labeled.csv   cells.csv + T, event, eol_rule_note, protocol_key, fold
  samples.csv         training index: cell_id, t, rul, event, fold   (one row per prediction point)
  label_report.txt    counts and checks to report in the paper
"""
import os
import numpy as np
import pandas as pd

DATA = r"X:\129963\Desktop\DR2\3 Contributions\MIT_Stanford_TRI_RUL_Estimatio\dataset\data_clean"

EOL_AH = 0.881        # 0.88 Ah (80% of 1.1 Ah) + 1 mAh tolerance: the tester stops at ~0.8800-0.8806 Ah
CONFIRM = 5           # EOL must be confirmed by the median of the next CONFIRM cycles (robust to one noisy cycle)
MIN_CYCLE = 10        # ignore the first cycles when searching for EOL
N_FOLDS = 5
SEED = 0
# prediction points (samples.csv)
HISTORY = 45          # the model looks at cycles t-45 .. t (10 cycles, every 5)
T_STEP = 10           # one prediction point every 10 cycles

lines = []
def rep(msg=""):
    print(msg)
    lines.append(str(msg))


def find_eol(cyc, q):
    for i in range(len(q)):
        if cyc[i] < MIN_CYCLE or q[i] > EOL_AH:
            continue
        if np.median(q[i:i + CONFIRM]) <= EOL_AH:
            return int(cyc[i])
    return None


def assign_folds(cells):
    """Leave-protocol-out: every protocol (same recipe = same group, across batches) is entirely in one fold.
    Greedy balancing: largest groups first, each into the fold with the fewest cells so far,
    which also keeps the number of censored cells and the life distribution roughly balanced."""
    rng = np.random.default_rng(SEED)
    g = cells.groupby("protocol_key").agg(n=("cell_id", "size"), cens=("event", lambda e: int((e == 0).sum())),
                                          life=("T", "median")).reset_index()
    g = g.sample(frac=1, random_state=SEED).sort_values(["n", "cens"], ascending=False)  # random tie-breaking
    load = np.zeros(N_FOLDS)
    cens = np.zeros(N_FOLDS)
    fold_of = {}
    for _, r in g.iterrows():
        cand = np.flatnonzero(load == load.min())
        if len(cand) > 1:                                    # tie: put censored-heavy groups where few are censored
            cand = cand[np.argsort(cens[cand])]
        f = int(cand[0]) if r["cens"] else int(rng.choice(cand))
        fold_of[r["protocol_key"]] = f
        load[f] += r["n"]
        cens[f] += r["cens"]
    return cells["protocol_key"].map(fold_of)


def main():
    cells = pd.read_csv(os.path.join(DATA, "cells.csv"))
    cyc = pd.read_csv(os.path.join(DATA, "cycles.csv"), usecols=["cell_id", "cycle", "discharge_capacity"])

    # ---------------- labels ----------------
    T, ev = [], []
    for cid in cells["cell_id"]:
        d = cyc[cyc["cell_id"] == cid].sort_values("cycle")
        e = find_eol(d["cycle"].to_numpy(), d["discharge_capacity"].to_numpy())
        T.append(e if e is not None else int(d["cycle"].max()))
        ev.append(int(e is not None))
    cells["T"] = T
    cells["event"] = ev

    rep(f"EOL rule: first cycle >= {MIN_CYCLE} with discharge capacity <= {EOL_AH} Ah, "
        f"confirmed by the median of the next {CONFIRM} cycles. Censored otherwise (T = last measured cycle).")
    rep(f"\nCells: {len(cells)} | reached EOL: {cells.event.sum()} | censored: {(cells.event == 0).sum()}")
    rep("\nBy batch:\n" + pd.crosstab(cells["batch"], cells["event"]).rename(columns={0: "censored", 1: "EOL"}).to_string())
    rep("\nCensored cells:\n" + cells[cells.event == 0][["cell_id", "batch", "protocol", "T", "q_last"]]
        .sort_values("q_last").to_string(index=False))
    near = cells[(cells.event == 0) & (cells.q_last < 0.89)]
    if len(near):
        rep(f"\n!! {len(near)} censored cells end within 9 mAh of the threshold: check them (tester stop vs real censoring).")
    rep("\nLife T of cells that reached EOL:\n" + cells[cells.event == 1]["T"].describe().round(0).to_string())
    # joined cells: compare with Severson et al. published lives
    rep("\nJoined cells (expected about 1852, 2160, 2237, 1435, 1709):\n"
        + cells[cells.n_parts > 1][["cell_id", "barcode", "T", "event"]].to_string(index=False))

    # ---------------- protocol groups and folds ----------------
    cells["protocol_key"] = (cells["c1"].round(2).astype(str) + "C_" + cells["soc_switch"].astype("Int64").astype(str)
                             + "per_" + cells["c2"].round(2).astype(str) + "C")
    cells.loc[cells["c1"].isna(), "protocol_key"] = cells["protocol"]   # unparsed: use the raw name
    cells["fold"] = assign_folds(cells)

    multi_batch = cells.groupby("protocol_key")["batch"].nunique()
    rep(f"\nDistinct protocols (same recipe merged across batches): {cells.protocol_key.nunique()} "
        f"| recipes used in more than one batch: {(multi_batch > 1).sum()}")
    rep("\nFolds (leave-protocol-out):\n" + cells.groupby("fold").agg(
        cells=("cell_id", "size"), protocols=("protocol_key", "nunique"), censored=("event", lambda e: int((e == 0).sum())),
        median_T=("T", "median"), min_c1=("c1", "min"), max_c1=("c1", "max")).to_string())
    leak = cells.groupby("protocol_key")["fold"].nunique().max()
    rep(f"\nCheck: max folds per protocol = {leak} (must be 1)")
    rep(f"Check: max folds per cell = {cells.groupby('barcode')['fold'].nunique().max()} (must be 1)")

    # ---------------- training index ----------------
    rows = []
    for _, c in cells.iterrows():
        for t in range(HISTORY + 5, int(c["T"]) + 1, T_STEP):     # needs cycles t-45..t, all >= 1... starts at t=50
            rows.append((int(c.cell_id), t, int(c["T"]) - t, int(c.event), int(c.fold)))
    samples = pd.DataFrame(rows, columns=["cell_id", "t", "rul", "event", "fold"])
    rep(f"\nsamples.csv: {len(samples)} prediction points "
        f"({(samples.event == 0).sum()} from censored cells, where rul means 'at least rul')")
    rep("Per fold:\n" + samples.groupby("fold").size().to_string())

    cells.to_csv(os.path.join(DATA, "cells_labeled.csv"), index=False)
    samples.to_csv(os.path.join(DATA, "samples.csv"), index=False)
    with open(os.path.join(DATA, "label_report.txt"), "w") as f:
        f.write("\n".join(lines))
    rep(f"\nSaved cells_labeled.csv, samples.csv, label_report.txt in {DATA}")


if __name__ == "__main__":
    main()