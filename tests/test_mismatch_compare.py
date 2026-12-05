"""Step 28 addendum (Dec 5): two-probe mismatch loader/compare path
(runs/mismatch_compare.py), on SYNTHETIC pulses only.

1. highpass: a unit step gives exp(-t/tau) (exact for any sample interval)
2. demo: 48 synthetic pulse files through read_scope_csv; the right model
   (tau 100 us) passes (Wilcoxon p < 0.05, fitted tau in band); a model with
   R_in x 10 fails
3. guards: a data run is REFUSED while R_input_ohm is blank
"""
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs"))
from mismatch_compare import highpass, make_demo, compare, MISMATCH

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

t = np.concatenate([[-1e-6], np.cumsum(np.random.default_rng(1).uniform(1e-6, 5e-6, 400))])
v = (t >= 0).astype(float)
y = highpass(t, v, 1e-4)
k = np.searchsorted(t, 0)
err = np.max(np.abs(y[k + 1:] - np.exp(-(t[k + 1:] - t[k]) / 1e-4) * (1 - np.exp(-(t[k] - t[k - 1]) / 1e-4)) * 1e-4 / (t[k] - t[k - 1])))
check("highpass step response", err < 1e-12 and y[k] > 0.98, f"max error {err:.1e}")

files = make_demo(Path(tempfile.mkdtemp()), tau_true=100e-6)
m = dict(MISMATCH, R_input_ohm=100e3, R_input_tolerance_rel=0.05)
r = compare(files, m, window=2.4e-3)
rw = compare(files, dict(m, R_input_ohm=1e6), window=2.4e-3)
check("demo: right model passes, R x 10 fails", r["n_pulses"] == 48 and r["pass"] and not rw["pass"],
      f"p {r['wilcoxon_p_prediction_better_than_null']:.1e}, tau fit {r['tau_fit_median_s']*1e6:.1f} us")

q = subprocess.run([sys.executable, str(ROOT / "runs" / "mismatch_compare.py"), "--data", str(files[0].parent)],
                   capture_output=True, text=True)
check("data run refused while R_input is blank", MISMATCH["R_input_ohm"] is None and q.returncode != 0
      and "REFUSED" in q.stderr + q.stdout)

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
