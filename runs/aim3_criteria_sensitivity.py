"""Hub #5: how much do the Aim 3 thresholds, and the 3.7x point-source figure,
depend on the activation criterion?

Run ONLY after notes/aim3_criteria.json is committed and tagged
aim3-criteria-v1 (the script records the commit it ran on).

Representative cases (src/aim3_setup.py): 1 um Mainen 37 C axon (Na 8000),
1 um above the chip, offsets 0 (over the pad), 10 and 20 um; solved field and
point source. For the primary criterion and each alternative in the file
(crossing at -20 / +20 mV, local-only spike, 1.5 / 2.5 ms window): the
threshold, its change from the primary, the block flag, and the
point-source / solved-field threshold ratio over the pad (the "3.7x").

    python runs/aim3_criteria_sensitivity.py          (~10-15 min)
    python runs/aim3_criteria_sensitivity.py --quick
"""
import sys
import json
import time
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from aim3_setup import (load_criteria, production_field, unit_current, profiles, make_axon, criterion,
                        threshold_search, pulse_end_ms, OFFSETS_UM)

QUICK = "--quick" in sys.argv
NAME = "aim3_criteria_quick" if QUICK else "aim3_criteria"
OUT = ROOT / "results" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True)
DT, N = 0.001, (500 if QUICK else 1000)
t0 = time.time()
crit = load_criteria()
try:
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    tags = subprocess.run(["git", "-C", str(ROOT), "tag", "--contains", "HEAD"], capture_output=True,
                          text=True).stdout.split()
except Exception:
    commit, tags = "unknown", []
F = production_field(quick=QUICK)
full, point = profiles(F, N)
t_end = pulse_end_ms() + max(v.get("window_after_pulse_end_ms", 0) for v in
                             [crit["primary"], *crit["sensitivity_alternatives"].values()])
iu = unit_current(F, DT, t_end)
print(f"field solved ({time.time()-t0:.0f} s); {N} compartments, dt {DT*1e3:g} us, simulated to {t_end:g} ms")
names = ["primary"] + list(crit["sensitivity_alternatives"])
res = {}
for name in names:
    cv = criterion(crit, name)
    row = {}
    for model, Phi in (("full", full), ("point", point)):
        th, blk = threshold_search(make_axon(N, DT), Phi, iu, DT, cv, crit)
        row[model] = {"threshold_mV": [None if not np.isfinite(v) else float(v * 1e3) for v in th],
                      "block_flag": [bool(b) for b in blk]}
    f0, p0 = row["full"]["threshold_mV"][0], row["point"]["threshold_mV"][0]
    row["dose_ratio_over_pad_full_over_point"] = None if (f0 is None or p0 is None) else f0 / p0
    res[name] = row
    print(f"  {name:14s} full {row['full']['threshold_mV']} mV; point {row['point']['threshold_mV']} mV; "
          f"full/point over the pad {row['dose_ratio_over_pad_full_over_point']}", flush=True)
prim = res["primary"]
for name in names[1:]:
    r = res[name]
    r["change_vs_primary_rel"] = {m: [None if (a is None or b is None) else a / b - 1 for a, b in
                                      zip(r[m]["threshold_mV"], prim[m]["threshold_mV"])] for m in ("full", "point")}
    d0, d1 = prim["dose_ratio_over_pad_full_over_point"], r["dose_ratio_over_pad_full_over_point"]
    r["dose_ratio_change_rel"] = None if (d0 is None or d1 is None) else d1 / d0 - 1
summary = {"criteria_version": crit["version"], "commit": commit, "tags_on_commit": tags, "quick": QUICK,
           "offsets_um": OFFSETS_UM, "compartments": N, "dt_ms": DT, "results": res}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"\n{'criterion':14s} " + " ".join(f"{'full '+str(int(o))+'um':>11}" for o in OFFSETS_UM) + "  full/point over pad")
for name in names:
    r = res[name]
    f = " ".join(f"{('>3000' if v is None else f'{v:.1f}'):>11}" for v in r["full"]["threshold_mV"])
    d = r["dose_ratio_over_pad_full_over_point"]
    ch = "" if name == "primary" else "   changes: " + ", ".join(
        "n/a" if c is None else f"{c*100:+.1f}%" for c in r["change_vs_primary_rel"]["full"])
    print(f"{name:14s} {f}  {('n/a' if d is None else f'{d:.2f}x'):>8}{ch}")
if not any(t.startswith("aim3-criteria-v1") for t in tags):
    print("\nNOTE: this commit is not tagged aim3-criteria-v1. Tag the criterion first, then rerun for the record.")
print(f"\ntotal {time.time()-t0:.0f} s; wrote {OUT.relative_to(ROOT)}/summary.json")
