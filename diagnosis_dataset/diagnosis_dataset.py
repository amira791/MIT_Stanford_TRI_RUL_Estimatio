"""
Diagnose the two problems seen in build_dataset.py output:
  A) why almost no charge curves were kept (NaN pattern in the interpolated charge data)
  B) why discharge capacity is ~1.76 Ah at the end of the 2018-04-12 batch
"""
import json, os
import numpy as np
import pandas as pd

FOLDER = r"X:\129963\Desktop\DR2\3 Contributions\dataset\FastCharge"
FILES = ["FastCharge_000000_CH19_structure.json",   # 2017-06-30, 0 curves kept
         "FastCharge_000017_CH33_structure.json",   # 2018, many curves kept
         "FastCharge_000001_CH16_structure.json"]   # 2018, 0 curves kept

for fn in FILES:
    print("\n" + "=" * 90 + f"\n{fn}")
    d = json.load(open(os.path.join(FOLDER, fn)))

    # ---------- B) summary capacity over the whole life ----------
    s = pd.DataFrame(d["summary"])
    q = s["discharge_capacity"]
    picks = [1, 2, 5, 10, 50, 100, 200, 300, 500, 800, 1000, 1500, 2000, int(s["cycle_index"].max())]
    print("\n[B] summary capacity at selected cycles:")
    print(s[s["cycle_index"].isin(picks)][["cycle_index", "discharge_capacity", "charge_capacity"]].to_string(index=False))
    big = s[q > 1.3]
    print(f"cycles with discharge_capacity > 1.3 Ah (impossible for a 1.1 Ah cell): {len(big)}"
          + (f", first at cycle {int(big['cycle_index'].min())}, last at {int(big['cycle_index'].max())}" if len(big) else ""))

    # ---------- A) NaN pattern in interpolated charge curves ----------
    c = pd.DataFrame(d["cycles_interpolated"])
    ch = c[(c["step_type"] == "charge") & (c["cycle_index"] >= 1)]
    print("\n[A] NaN fraction per column in charge curves:")
    print(ch.isna().mean().round(3).to_string())
    for cyc in [10, 100, int(ch["cycle_index"].max()) - 5]:
        g = ch[ch["cycle_index"] == cyc]
        if len(g) == 0:
            continue
        nan_v = g["voltage"].isna().to_numpy()
        qax = g["charge_capacity"].to_numpy()
        print(f"  cycle {cyc}: {len(g)} pts | NaN voltage: {nan_v.sum()} "
              f"(first NaN at point {int(np.argmax(nan_v)) if nan_v.any() else '-'}) | "
              f"charge_capacity axis: {np.nanmin(qax):.4f} .. {np.nanmax(qax):.4f}, "
              f"evenly spaced: {np.allclose(np.diff(qax[~np.isnan(qax)]), np.diff(qax[~np.isnan(qax)])[0], atol=1e-4)}")
    # same for the discharge curves (used for the Severson baseline)
    di = c[(c["step_type"] == "discharge") & (c["cycle_index"] >= 1)]
    print("\n[A] NaN fraction per column in discharge curves:")
    print(di.isna().mean().round(3).to_string())
    del d, c, ch, di