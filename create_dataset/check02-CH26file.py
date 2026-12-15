"""
Check one BEEP *_structure.json file:
  1. Is it valid STRICT JSON? If not, show the exact position and the text around the error.
  2. Does Python's normal json loader accept it? (It accepts NaN/Infinity, which strict JSON does not.)
  3. What does the loaded data contain (summary rows, interpolated cycles)?
"""
import json, os, re
import pandas as pd

FILE = r"X:\129963\Desktop\DR2\3 Contributions\dataset\FastCharge\FastCharge_000002_CH26_structure.json"

print(f"File: {os.path.basename(FILE)}  ({os.path.getsize(FILE)/1e6:.1f} MB)")
with open(FILE, "r") as f:
    text = f.read()

# 1) strict JSON: NaN / Infinity are NOT allowed
def reject(c):
    raise ValueError(f"non-standard constant {c}")
try:
    json.loads(text, parse_constant=reject)
    print("1) Strict JSON: OK")
except Exception as e:
    print(f"1) Strict JSON: FAILED -> {e}")
    m = re.search(r"char (\d+)", str(e))
    pos = int(m.group(1)) if m else None
    if pos is None:
        for tok in ("NaN", "Infinity", "-Infinity"):
            p = text.find(tok)
            if p >= 0:
                pos = p
                break
    if pos is not None:
        print(f"   context around char {pos}:\n   ...{text[max(0, pos-150):pos+150]}...")
    print(f"   counts: NaN={text.count('NaN')}, Infinity={text.count('Infinity')}")

# 2) Python's normal loader
try:
    d = json.loads(text)
    print("2) Python json.load: OK (NaN/Infinity accepted)")
except Exception as e:
    print(f"2) Python json.load: FAILED -> {e}")
    m = re.search(r"char (\d+)", str(e))
    if m:
        p = int(m.group(1))
        print(f"   context: ...{text[max(0, p-150):p+150]}...")
    print(f"   last 300 characters of the file:\n   {text[-300:]!r}")
    raise SystemExit

# 3) content
print("\n3) Content")
print("top-level keys:", list(d.keys()))
s = d.get("summary")
if s:
    s = pd.DataFrame(s)
    print(f"summary: {len(s)} rows, cycles {s['cycle_index'].min()}..{s['cycle_index'].max()}")
    print(s[["cycle_index", "discharge_capacity", "charge_capacity"]].head(10).to_string())
else:
    print("summary: EMPTY or missing")
ci = d.get("cycles_interpolated")
if ci:
    c = pd.DataFrame(ci)
    print(f"cycles_interpolated: {len(c)} rows, cycles {c['cycle_index'].min()}..{c['cycle_index'].max()}, "
          f"{c['cycle_index'].nunique()} distinct cycles")
else:
    print("cycles_interpolated: EMPTY or missing")