"""Checks for the single-channel Aim 2 benchmark on recorded traces
(runs/aim2_scope.py), on made-up scope files.

1. the demo runs; "no correction" cannot meet the false-detection limit;
   blanking finds (almost) none of the spikes it blanks; the blind physics
   template and the per-pulse physics fit find >= 90% of spikes after the pulse
2. the same from CSV files on disk, with clipping at +-2 mV (the nonlinear
   branch of the per-pulse fit and the file loader); the frozen split file is
   written and reused
3. a record with the wrong sample interval is refused with a clear message
"""
import sys
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN = [sys.executable, str(ROOT / "runs" / "aim2_scope.py")]
ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

r = subprocess.run(RUN + ["--demo"], capture_output=True, text=True)
S = json.loads((ROOT / "results/runs/aim2_scope_quick/summary.json").read_text()) if r.returncode == 0 else None
if S:
    R = S["results"]
    g = lambda key: next(v for k, v in R.items() if k.startswith(key))
    fx, pp, bl, no = g("physics fixed")["all"], g("physics per-pulse")["all"], g("blanking")["all"], g("no correction")["all"]
    check("demo: arms behave as expected", not no["fp_target_met_on_validation"] and bl["recall"] < 0.1
          and fx["recall_after_pulse"] >= 0.9 and pp["recall_after_pulse"] >= 0.9
          and any(k.startswith("temporal PCA") for k in R) and not any("low-rank" in k and "replaces" not in k for k in R),
          f"after the pulse: physics fixed {fx['recall_after_pulse']:.2f}, per-pulse {pp['recall_after_pulse']:.2f}; "
          f"blanking {bl['recall']:.2f}; no correction fails the limit ({no['false_per_s']:.0f}/s)")
else:
    check("demo runs", False, r.stderr[-400:])

# 2 -- files on disk, with clipping
rng = np.random.default_rng(8)
tmp = Path(tempfile.mkdtemp())
dt, PH = 2e-6, 200e-6
t = -1e-3 + np.arange(3000) * dt
lsb = 0.002 * 8 / 256
files = []
for k in range(20):
    A = 4e-3 * (1 + rng.normal(0, 0.01)); v = np.zeros_like(t)
    for j, sgn in ((0, 1.0), (1, -1.0)):
        m = (t >= j * PH) & (t < (j + 1) * PH)
        v[m] = sgn * A * (1 - 0.04 * ((t[m] - j * PH) / PH - 0.5))
    q = np.round((v + rng.normal(0, 150e-6, len(t))) / lsb) * lsb
    p = tmp / f"artifact_{k:02d}.csv"
    p.write_text("Time (s),CH1\n" + "\n".join(f"{a:.9e},{b:.9e}" for a, b in zip(t, q)))
    files.append(str(p))
args = files + ["--phase-us", "200", "--clip-mV", "2", "--quick", "--label", "aim2_scope_quick"]
(ROOT / "results/runs/aim2_scope_quick/aim2_scope_quick_split.json").unlink(missing_ok=True)
r1 = subprocess.run(RUN + args, capture_output=True, text=True)
sp1 = (ROOT / "results/runs/aim2_scope_quick/aim2_scope_quick_split.json").read_text() if r1.returncode == 0 else ""
r2 = subprocess.run(RUN + args, capture_output=True, text=True)
sp2 = (ROOT / "results/runs/aim2_scope_quick/aim2_scope_quick_split.json").read_text() if r2.returncode == 0 else ""
if r2.returncode == 0:
    S = json.loads((ROOT / "results/runs/aim2_scope_quick/summary.json").read_text())
    pp = next(v for k, v in S["results"].items() if k.startswith("physics per-pulse"))["all"]
    check("CSV files + clipping; split frozen", sp1 == sp2 and sp1 and S["amplifier_model"]["clip_mV"] == 2.0
          and pp["recall_after_pulse"] >= 0.8 and "physics fixed" not in " ".join(S["results"]),
          f"per-pulse recall after the pulse {pp['recall_after_pulse']:.2f} with +-2 mV clipping; "
          f"physics fixed skipped (no template); split identical on rerun")
else:
    check("CSV files + clipping", False, (r1.stderr + r2.stderr)[-400:])

# 3 -- wrong sample interval
bad = []
for k in range(12):
    p = tmp / f"bad_{k:02d}.csv"
    tb = -1e-3 + np.arange(2000) * 3e-6
    p.write_text("Time (s),CH1\n" + "\n".join(f"{a:.9e},{0.0:.9e}" for a in tb))
    bad.append(str(p))
r3 = subprocess.run(RUN + bad + ["--phase-us", "200", "--quick"], capture_output=True, text=True)
check("wrong sample interval refused", r3.returncode != 0 and "whole number" in r3.stderr, r3.stderr.strip()[:90])

print("ALL PASS" if ok_all else "SOME FAILED")
