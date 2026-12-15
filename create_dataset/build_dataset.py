"""
Step 2 - Build the clean dataset from the BEEP *_structure.json files.

Outputs (in OUT_FOLDER):
  cells.csv               one row per PHYSICAL cell (split cells joined), with parsed protocol
  cycles.csv              one row per cell x cycle (summary data, continuous cycle numbering)
  curves/cell_XXX.npz     per cell: charge curves  cycles (n,), V, I, T, Q (n, 1000)
                                    discharge curves dis_cycles (m,), Vd, Qd (m, 1000)   [float32]
  build_log.txt           what was dropped / joined and why

Labels (T, event) are NOT computed here; they come in the next step from cycles.csv,
so the EOL rule can be changed without re-reading the JSON files.
"""
import glob, json, os, re
import numpy as np
import pandas as pd

DATA_FOLDER = r"X:\129963\Desktop\DR2\3 Contributions\dataset\FastCharge"
OUT_FOLDER = r"X:\129963\Desktop\DR2\3 Contributions\MIT_Stanford_TRI_RUL_Estimatio\data_clean"
EXCLUDE = {"FastCharge_000002_CH26_structure.json": "no cycling data beyond formation cycle"}
N_POINTS = 1000          # interpolated points per charge curve in the BEEP files
Q_MAX_PHYSICAL = 1.3     # Ah; summary rows above this are artefacts (formation / diagnostic steps)
MIN_VALID_POINTS = 100   # a charge curve needs at least this many non-NaN voltage points
SUMMARY_COLS = ["discharge_capacity", "charge_capacity", "discharge_energy", "charge_energy",
                "dc_internal_resistance", "temperature_maximum", "temperature_average",
                "temperature_minimum", "charge_duration", "date_time_iso"]

log_lines = []
def log(msg):
    print(msg)
    log_lines.append(msg)


def parse_protocol(proto):
    """'2017-06-30_tests\\20170630-4_4C_55per_6C.sdu' -> name, C1, SOC switch, C2."""
    name = os.path.basename(proto.replace("\\", "/"))
    name = re.sub(r"\.sdu$", "", name, flags=re.I)
    core = name.split("-", 1)[1] if "-" in name else name
    core = re.sub(r"_newstructure$", "", core, flags=re.I).lower()
    m = re.match(r"^([\d_.]+)c[-_](\d+)per_([\d_.]+)c$", core)
    if not m:
        return name, np.nan, np.nan, np.nan
    num = lambda s: float(s.replace("_", "."))
    return name, num(m.group(1)), float(m.group(2)), num(m.group(3))


def read_file(path):
    d = json.load(open(path, "r"))
    s = pd.DataFrame(d["summary"])
    s = s[[c for c in ["cycle_index"] + SUMMARY_COLS if c in s.columns]]
    s = s[s["cycle_index"] >= 1]                        # cycle 0 = formation / conditioning
    s = s.dropna(subset=["discharge_capacity"]).sort_values("cycle_index")
    n_bad = int((s["discharge_capacity"] > Q_MAX_PHYSICAL).sum())
    s = s[s["discharge_capacity"] <= Q_MAX_PHYSICAL]    # >1.3 Ah is impossible for a 1.1 Ah cell

    call = pd.DataFrame(d["cycles_interpolated"])
    c = call[(call["step_type"] == "charge") & (call["cycle_index"] >= 1)]
    # discharge curves Qd(V) on BEEP's fixed voltage grid, needed for the Severson Delta-Q(V) baseline
    dis = call[(call["step_type"] == "discharge") & (call["cycle_index"] >= 1)]
    dcurves = {}
    for cyc, g in dis.groupby("cycle_index", sort=True):
        if len(g) == N_POINTS:
            dcurves[int(cyc)] = g[["voltage", "discharge_capacity"]].to_numpy(np.float32)
    del call, dis
    curves = {}
    for cyc, g in c.groupby("cycle_index", sort=True):
        if len(g) != N_POINTS:
            continue
        arr = g[["voltage", "current", "temperature", "charge_capacity"]].to_numpy(np.float32)
        # The charge curve lives on a FIXED charge-capacity axis (0 .. max charge ever seen by the cell),
        # so points above the cycle's actual capacity are NaN by construction. Keep the NaN, and only
        # reject curves that are essentially empty.
        if np.isfinite(arr[:, 0]).sum() < MIN_VALID_POINTS:
            continue
        curves[int(cyc)] = arr
    keep = set(s["cycle_index"].astype(int))
    curves = {k: v for k, v in curves.items() if k in keep}   # keep curves only for valid summary cycles
    dcurves = {k: v for k, v in dcurves.items() if k in keep}
    meta = dict(barcode=str(d.get("barcode", "")).lower(), channel_id=d.get("channel_id"),
                protocol_raw=d.get("protocol", ""),
                first_time=s["date_time_iso"].iloc[0] if "date_time_iso" in s and len(s) else "")
    del d, c
    meta["n_bad_capacity_rows"] = n_bad
    return meta, s, curves, dcurves


def main():
    os.makedirs(os.path.join(OUT_FOLDER, "curves"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA_FOLDER, "*_structure.json")))
    log(f"Found {len(files)} files")

    # pass 1: read metadata only for barcode matching (cheap enough to just read everything once)
    parts = []   # each: dict(file, meta, summary, curves)
    for k, path in enumerate(files, 1):
        fn = os.path.basename(path)
        if fn in EXCLUDE:
            log(f"[{k}/{len(files)}] EXCLUDED {fn}: {EXCLUDE[fn]}")
            continue
        meta, s, curves, dcurves = read_file(path)
        if len(s) < 10:
            log(f"[{k}/{len(files)}] EXCLUDED {fn}: only {len(s)} valid summary cycles")
            continue
        n_missing_curves = len(s) - len(curves)
        log(f"[{k}/{len(files)}] {fn}: {len(s)} cycles, {len(curves)} charge curves"
            + (f" ({n_missing_curves} cycles without a usable curve)" if n_missing_curves else "")
            + (f" | dropped {meta['n_bad_capacity_rows']} rows with capacity > {Q_MAX_PHYSICAL} Ah" if meta["n_bad_capacity_rows"] else ""))
        parts.append(dict(file=fn, meta=meta, summary=s, curves=curves, dcurves=dcurves))

    # pass 2: group parts by barcode, join in chronological order
    by_bc = {}
    for p in parts:
        by_bc.setdefault(p["meta"]["barcode"], []).append(p)

    cell_rows, cycle_frames = [], []
    for cell_id, (bc, plist) in enumerate(sorted(by_bc.items(), key=lambda kv: kv[1][0]["file"])):
        plist = sorted(plist, key=lambda p: p["meta"]["first_time"])
        offset, sums, curves, dcurves = 0, [], {}, {}
        for p in plist:
            s = p["summary"].copy()
            s["cycle"] = s["cycle_index"] + offset
            s["source_file"] = p["file"]
            sums.append(s)
            for cyc, arr in p["curves"].items():
                curves[cyc + offset] = arr
            for cyc, arr in p["dcurves"].items():
                dcurves[cyc + offset] = arr
            offset = int(s["cycle"].max())
        if len(plist) > 1:
            log(f"JOINED barcode {bc}: " + " -> ".join(p["file"] for p in plist) + f" (total {offset} cycles)")
        s = pd.concat(sums, ignore_index=True)
        s.insert(0, "cell_id", cell_id)
        cycle_frames.append(s.drop(columns=["cycle_index"]))

        cyc_sorted = np.array(sorted(curves), dtype=np.int32)
        stack = np.stack([curves[c] for c in cyc_sorted]) if len(cyc_sorted) else np.zeros((0, N_POINTS, 4), np.float32)
        dcyc = np.array(sorted(dcurves), dtype=np.int32)
        dstack = np.stack([dcurves[c] for c in dcyc]) if len(dcyc) else np.zeros((0, N_POINTS, 2), np.float32)
        np.savez_compressed(os.path.join(OUT_FOLDER, "curves", f"cell_{cell_id:03d}.npz"),
                            cycles=cyc_sorted, V=stack[:, :, 0], I=stack[:, :, 1], T=stack[:, :, 2], Q=stack[:, :, 3],
                            dis_cycles=dcyc, Vd=dstack[:, :, 0], Qd=dstack[:, :, 1])

        first = plist[0]["meta"]
        name, c1, soc, c2 = parse_protocol(first["protocol_raw"])
        q = s["discharge_capacity"].to_numpy()
        cyc = s["cycle"].to_numpy()
        init_mask = (cyc >= 2) & (cyc <= 10)
        cell_rows.append(dict(
            cell_id=cell_id, barcode=bc, channel_id=first["channel_id"],
            files="|".join(p["file"] for p in plist), n_parts=len(plist),
            batch=first["protocol_raw"].replace("\\", "/").split("/")[0],
            protocol=name, c1=c1, soc_switch=soc, c2=c2,
            last_cycle=int(cyc.max()), n_cycles=len(s), n_curves=len(cyc_sorted),
            q_init=float(np.nanmedian(q[init_mask])) if init_mask.any() else np.nan,
            q_min=float(np.nanmin(q)), q_last=float(q[-1]),
            qc_last=float(s["charge_capacity"].iloc[-1]),
        ))

    cells = pd.DataFrame(cell_rows)
    cycles = pd.concat(cycle_frames, ignore_index=True)
    cells.to_csv(os.path.join(OUT_FOLDER, "cells.csv"), index=False)
    cycles.to_csv(os.path.join(OUT_FOLDER, "cycles.csv"), index=False)

    log(f"\n{len(cells)} physical cells, {len(cycles)} cycle rows")
    log("Cells per batch:\n" + cells["batch"].value_counts().to_string())
    unparsed = cells[cells["c1"].isna()]
    if len(unparsed):
        log("Protocols NOT parsed (check regex):\n" + unparsed[["cell_id", "protocol"]].to_string())
    log("\nLast discharge capacity by batch (to decide the EOL rule):\n"
        + cells.groupby("batch")[["q_last", "qc_last"]].describe().round(4).T.to_string())
    with open(os.path.join(OUT_FOLDER, "build_log.txt"), "w") as f:
        f.write("\n".join(log_lines))


if __name__ == "__main__":
    main()