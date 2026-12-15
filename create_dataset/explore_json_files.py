"""
Step 1 - Explore the MIT/Stanford/Toyota fast-charging dataset (BEEP *_structure.json files).

Usage (from a terminal / Anaconda prompt):
    python explore_mit_json.py "PATH\\TO\\FastCharge" --inspect        # detailed look at ONE file
    python explore_mit_json.py "PATH\\TO\\FastCharge" --index          # one row per file -> cell_index.csv

Each file is loaded, summarised, and released, so memory stays at about one file at a time.
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd

EOL_AH = 0.88  # 80% of 1.1 Ah nominal (Severson et al., 2019)


def load(path):
    with open(path, "r") as f:
        return json.load(f)


def describe(obj, name="root", depth=0, max_depth=2):
    """Print keys, types and array lengths of a nested JSON object."""
    pad = "  " * depth
    if isinstance(obj, dict):
        print(f"{pad}{name}: dict with {len(obj)} keys")
        if depth < max_depth:
            for k, v in obj.items():
                describe(v, k, depth + 1, max_depth)
    elif isinstance(obj, list):
        first = obj[0] if obj else None
        print(f"{pad}{name}: list[{len(obj)}] first={str(first)[:60]!r}")
    else:
        print(f"{pad}{name}: {type(obj).__name__} = {str(obj)[:100]!r}")


def inspect_file(path):
    print(f"\n=== {os.path.basename(path)} ({os.path.getsize(path)/1e6:.0f} MB) ===")
    d = load(path)
    describe(d)

    s = pd.DataFrame(d["summary"])
    print("\n--- summary: first 5 rows ---")
    print(s.head().to_string())
    print("\n--- summary: last 5 rows ---")
    print(s.tail().to_string())
    print("\nNaN count per summary column:\n", s.isna().sum().to_string())

    ci = d.get("cycles_interpolated")
    if ci is None:
        print("\n!! No 'cycles_interpolated' key. Look at the other top-level keys above.")
        return
    c = pd.DataFrame(ci)
    print(f"\n--- cycles_interpolated: {c.shape[0]} rows, columns: {list(c.columns)}")
    print(c.head().to_string())
    if "step_type" in c:
        print("\nstep_type counts:\n", c["step_type"].value_counts().to_string())
    # points per cycle and value ranges, per step type
    grp = ["cycle_index"] + (["step_type"] if "step_type" in c else [])
    print("\npoints per cycle (by step type):")
    print(c.groupby(grp).size().groupby(level=grp[1:] if len(grp) > 1 else None).describe().to_string()
          if len(grp) > 1 else c.groupby("cycle_index").size().describe().to_string())
    for st in (c["step_type"].unique() if "step_type" in c else [None]):
        sub = c if st is None else c[c["step_type"] == st]
        print(f"\n[{st}] value ranges:")
        print(sub.describe().T[["min", "max"]].to_string())
    # one example charge cycle, to see whether the CV stage survives interpolation
    if "step_type" in c and "charge" in set(c["step_type"]):
        cyc = sorted(c["cycle_index"].unique())[min(100, c["cycle_index"].nunique() - 1)]
        ex = c[(c["cycle_index"] == cyc) & (c["step_type"] == "charge")]
        out = f"example_charge_cycle_{cyc}.csv"
        ex.to_csv(out, index=False)
        print(f"\nSaved one charge cycle ({len(ex)} points) to {out}. Check whether the current decays at 3.6 V (CV stage).")


def eol_cycle(cyc, q, start=10, confirm=5):
    """First cycle >= start where discharge capacity <= EOL and stays there (median of the next `confirm` cycles)."""
    for i in range(len(q)):
        if cyc[i] < start or not np.isfinite(q[i]) or q[i] > EOL_AH:
            continue
        nxt = q[i:i + confirm]
        if np.nanmedian(nxt) <= EOL_AH:
            return int(cyc[i])
    return None


def index_all(folder):
    files = sorted(glob.glob(os.path.join(folder, "*_structure.json")))
    print(f"Found {len(files)} files")
    rows = []
    for k, path in enumerate(files, 1):
        name = os.path.basename(path)
        try:
            d = load(path)
            s = pd.DataFrame(d["summary"]).sort_values("cycle_index")
            cyc = s["cycle_index"].to_numpy()
            q = s["discharge_capacity"].to_numpy(dtype=float)
            q_init = np.nanmedian(q[(cyc >= 2) & (cyc <= 10)]) if (cyc >= 2).any() else np.nan
            e = eol_cycle(cyc, q)
            proto = d.get("protocol", "")
            rows.append(dict(
                file=name,
                barcode=str(d.get("barcode", "")).lower(),
                channel_id=d.get("channel_id"),
                protocol_raw=proto,
                protocol=re.sub(r"\.sdu$", "", os.path.basename(proto.replace("\\", "/"))),
                batch=proto.replace("\\", "/").split("/")[0] if proto else "",
                n_summary_rows=len(s),
                first_cycle=int(cyc.min()), last_cycle=int(cyc.max()),
                q_init=round(float(q_init), 4),
                q_min=round(float(np.nanmin(q)), 4), q_last=round(float(q[np.isfinite(q)][-1]), 4),
                n_nan_q=int(np.isnan(q).sum()),
                eol_cycle_088=e, event=int(e is not None),
                has_interpolated="cycles_interpolated" in d,
                top_keys="|".join(d.keys()),
            ))
            print(f"[{k}/{len(files)}] {name}: {rows[-1]['protocol']} | last={rows[-1]['last_cycle']} | EOL={e}")
            del d, s
        except Exception as ex:
            print(f"[{k}/{len(files)}] {name}: ERROR {ex}")
            rows.append(dict(file=name, error=str(ex)))
    df = pd.DataFrame(rows)
    df["dup_barcode"] = df["barcode"].duplicated(keep=False) if "barcode" in df else False
    df.to_csv("cell_index.csv", index=False)
    print("\nSaved cell_index.csv")
    if "event" in df:
        print("\nEvent (reached 0.88 Ah) by batch:\n", pd.crosstab(df["batch"], df["event"]).to_string())
        print("\nNumber of distinct protocols:", df["protocol"].nunique())
        print("Duplicated barcodes:\n", df[df["dup_barcode"]][["file", "barcode", "batch", "last_cycle", "q_init", "q_last"]].to_string())


DATA_FOLDER = r"X:\129963\Desktop\DR2\3 Contributions\dataset\FastCharge"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=DATA_FOLDER)
    ap.add_argument("--inspect", action="store_true", help="detailed look at one file")
    ap.add_argument("--file", default=None, help="which file to inspect (default: first)")
    ap.add_argument("--index", action="store_true", help="index all files -> cell_index.csv")
    a = ap.parse_args()
    if not (a.inspect or a.index):
        a.inspect = True          # default when no option is given: inspect only
    if a.inspect:
        f = os.path.join(a.folder, a.file) if a.file else sorted(glob.glob(os.path.join(a.folder, "*_structure.json")))[0]
        inspect_file(f)
    if a.index:
        index_all(a.folder)