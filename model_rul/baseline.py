"""
Severson et al. (2019) baseline on the SAME leave-protocol-out folds.

Features from the first 100 cycles (full discharge curves + summary data), elastic net on log10(cycle life):
  - log10 |var(dQ_100-10(V))|, log10 |min(dQ_100-10(V))|   (dQ = Qd(V) at cycle 100 minus cycle 10)
  - slope and intercept of discharge capacity, cycles 2-100
  - discharge capacity at cycle 2, max capacity - capacity at cycle 2
  - min internal resistance (2-100), internal resistance change (100 - 2)
Only cells that reached EOL can be used for training (the method needs the full life as a label).

Comparison point: prediction at t = 100. RUL_pred = predicted life - 100.
If results of train.py exist, the script also reports the network's error at t = 100 on the same cells.

Outputs: DATA/results/baseline_severson.csv and a printed summary.
"""
import glob, json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = r"X:\129963\Desktop\DR2\3 Contributions\MIT_Stanford_TRI_RUL_Estimatio\dataset\data_clean"
T_PRED = 100


def nearest_row(cycles, c):
    return int(np.argmin(np.abs(cycles - c)))


def features(cid, cyc_df):
    z = np.load(os.path.join(DATA, "curves", f"cell_{cid:03d}.npz"))
    dc, Qd = z["dis_cycles"], z["Qd"]
    dq = Qd[nearest_row(dc, 100)].astype(float) - Qd[nearest_row(dc, 10)].astype(float)
    dq = dq[np.isfinite(dq)]
    d = cyc_df[(cyc_df.cycle >= 2) & (cyc_df.cycle <= 100)].sort_values("cycle")
    q, c, ir = d.discharge_capacity.to_numpy(), d.cycle.to_numpy(), d.dc_internal_resistance.to_numpy()
    slope, intercept = np.polyfit(c, q, 1)
    return dict(
        log_var_dq=np.log10(np.var(dq) + 1e-12), log_min_dq=np.log10(np.abs(dq.min()) + 1e-12),
        slope_2_100=slope, intercept_2_100=intercept, q2=q[0], qmax_minus_q2=q.max() - q[0],
        ir_min=np.nanmin(ir), ir_diff=ir[-1] - ir[0])


def main():
    cells = pd.read_csv(os.path.join(DATA, "cells_labeled.csv"))
    cyc = pd.read_csv(os.path.join(DATA, "cycles.csv"), usecols=["cell_id", "cycle", "discharge_capacity",
                                                                 "dc_internal_resistance"])
    feats = pd.DataFrame([dict(cell_id=cid, **features(cid, cyc[cyc.cell_id == cid])) for cid in cells.cell_id])
    df = cells[["cell_id", "fold", "T", "event"]].merge(feats, on="cell_id")
    X_cols = [c for c in feats.columns if c != "cell_id"]

    rows = []
    for f in sorted(df.fold.unique()):
        tr = df[(df.fold != f) & (df.event == 1)]
        te = df[(df.fold == f) & (df.event == 1) & (df["T"] > T_PRED)]
        model = make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=5, max_iter=50000))
        model.fit(tr[X_cols], np.log10(tr["T"]))
        life_pred = 10 ** model.predict(te[X_cols])
        rows.append(pd.DataFrame(dict(fold=f, cell_id=te.cell_id, T=te["T"], life_pred=life_pred,
                                      rul_true=te["T"] - T_PRED, rul_pred=np.maximum(life_pred - T_PRED, 0))))
    res = pd.concat(rows)
    res["abs_err"] = (res.rul_pred - res.rul_true).abs()
    res["ape_life"] = (res.life_pred - res["T"]).abs() / res["T"] * 100
    os.makedirs(os.path.join(DATA, "results"), exist_ok=True)
    res.to_csv(os.path.join(DATA, "results", "baseline_severson.csv"), index=False)

    summ = res.groupby("fold").agg(cells=("cell_id", "size"), MAE_RUL=("abs_err", "mean"),
                                   RMSE_RUL=("abs_err", lambda e: np.sqrt((e ** 2).mean())),
                                   MAPE_life=("ape_life", "mean"))
    print("Severson baseline at t = 100 (leave-protocol-out, cells that reached EOL):")
    print(summ.round(1).to_string())
    print(f"ALL folds: MAE {res.abs_err.mean():.1f} cycles | RMSE {np.sqrt((res.abs_err ** 2).mean()):.1f} "
          f"| MAPE(life) {res.ape_life.mean():.1f}%")

    # network at t = 100 on the same cells, if train.py results exist
    for p in sorted(glob.glob(os.path.join(DATA, "results", "fold*", "predictions.csv"))):
        pr = pd.read_csv(p)
        run = os.path.basename(os.path.dirname(p))
        f = int(run.split("_")[0].replace("fold", ""))
        same = res[res.fold == f][["cell_id"]]
        pr = pr[(pr.t == T_PRED) & (pr.event == 1)].merge(same, on="cell_id")
        if len(pr) == 0:
            continue
        b = res[(res.fold == f) & res.cell_id.isin(pr.cell_id)]
        for w, g in pr.groupby("window"):
            print(f"{run:28s} window {w:13s}: network MAE at t=100 = {(g.pred_median - g.rul).abs().mean():6.1f} "
                  f"| baseline MAE on the same {len(b)} cells = {b.abs_err.mean():6.1f}")


if __name__ == "__main__":
    main()