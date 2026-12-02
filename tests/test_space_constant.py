"""Checks for the space-constant report (runs/space_constant.py), on its
quick (coarse) grids.

1. the script runs and every solve conserves current
2. top-plate return: the solver matches the exact series for a point source
   in a fluid layer with an insulating floor and a grounded top
   (phi = sum_m K0((m+1/2) pi r / h) / (pi sigma h)) within 3% at 50-200 pitches
3. phi scales exactly as 1/sigma (phi * sigma identical at 1.5 and 1.2 S/m)
4. next to the pad the model agrees with I/(2 pi sigma r) within 3% (1-5 pitches),
   and its 1/e and 10% distances are those of a point source within 10%
5. a single exponential does not describe the decay: the fitted lambda grows
   with the fit window, for the model and for the point source
"""
import sys
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

r = subprocess.run([sys.executable, str(ROOT / "runs" / "space_constant.py"), "--quick"], capture_output=True, text=True)
p = ROOT / "results" / "runs" / "space_constant_quick" / "summary.json"
if r.returncode != 0 or not p.exists():
    check("space_constant.py --quick runs", False, r.stderr[-400:])
    print("SOME FAILED"); sys.exit(1)
S = json.loads(p.read_text())
cc = [v["current_check"] for v in S["cases"].values()]
check("runs; current conserved in every solve", all(abs(c - 1) < 1e-6 for c in cc), f"{len(cc)} solves, worst {max(abs(c-1) for c in cc):.1e}")
T = S["top_plate_layer_check"]
check("top plate vs exact layer series", T["solver_vs_exact_series_max_dev_50_200_pitches"] < 0.03,
      f"max deviation {T['solver_vs_exact_series_max_dev_50_200_pitches']*100:.2f}% at 50-200 pitches; "
      f"lambda = 2h/pi = {T['lambda_2h_over_pi_um']:.0f} um")
check("phi scales as 1/sigma", S["sigma_scaling_max_dev"] < 1e-6, f"{S['sigma_scaling_max_dev']:.1e}")
ps = S["point_source"]
good, det = True, []
for ret, v in S["model_vs_point_source"].items():
    c = S["cases"][f"small pad 5x9 um | {ret}"]
    good &= v["max_abs_dev_1_5_pitches"] < 0.03
    good &= abs(c["d_1_over_e_pitches"] / ps["d_1_over_e_pitches"] - 1) < 0.1
    good &= abs(c["d_10pct_pitches"] / ps["d_10pct_pitches"] - 1) < 0.1
    det.append(f"{ret}: {v['max_abs_dev_1_5_pitches']*100:.1f}%, 1/e {c['d_1_over_e_pitches']:.2f}, 10% {c['d_10pct_pitches']:.1f}")
check("near the pad = point source", good, "; ".join(det) + f" (point: {ps['d_1_over_e_pitches']:.2f}, {ps['d_10pct_pitches']:.1f})")
lam = lambda fits: [fits[w]["lambda_pitches"] for w in ("1-10", "10-50", "50-100")]
lm, lp = lam(S["cases"]["small pad 5x9 um | top_plate"]["exp_fits"]), lam(ps["exp_fits"])
check("fitted lambda grows with the window", lm[0] < lm[1] < lm[2] and lp[0] < lp[1] < lp[2],
      f"model {', '.join(f'{v:.1f}' for v in lm)}; point source {', '.join(f'{v:.1f}' for v in lp)} pitches")
print("ALL PASS" if ok_all else "SOME FAILED")
