"""Item 7: strength-duration fitting (synthetic).

1. exact Weiss data (rheobase 2 uA, chronaxie 150 us) at 10 log-spaced
   widths 20-1000 us: the fit returns both to 1e-9 and R^2 = 1
2. 1% multiplicative noise: chronaxie within 5%
3. Lapicque definition on exact Weiss data: chronaxie = c / (1 + c/1000 us)
   scaling (rheobase taken at 1000 us), checked against the closed form
4. the committed run (if present) used aim3-criteria-v1 and names its source
"""
import sys
import json
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("sd", ROOT / "runs" / "strength_duration.py")
sd = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd)

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

pw = np.geomspace(20, 1000, 10) * 1e-6
I = 2e-6 * (1 + 150e-6 / pw)
rh, ch, r2 = sd.weiss_fit(pw, I)
check("Weiss fit, exact data", abs(rh / 2e-6 - 1) < 1e-9 and abs(ch / 150e-6 - 1) < 1e-9 and abs(r2 - 1) < 1e-12,
      f"rheobase {rh*1e6:.4f} uA, chronaxie {ch*1e6:.2f} us")

rng = np.random.default_rng(0)
ch_n = [sd.weiss_fit(pw, I * (1 + 0.01 * rng.normal(size=pw.size)))[1] for _ in range(200)]
check("Weiss fit, 1% noise", np.max(np.abs(np.array(ch_n) / 150e-6 - 1)) < 0.05,
      f"chronaxie spread {np.std(ch_n)*1e6:.2f} us over 200 draws")

rl, cl = sd.lapicque(pw, I)
# rheobase_L = I(1000us) = 2(1 + 0.15); 2 rheobase_L = 2(1 + c/PW) -> PW = c / (1 + 2 c/1000us)
expected = 150e-6 / (1 + 2 * 150e-6 / 1000e-6)
check("Lapicque definition", abs(rl - I[-1]) < 1e-18 and abs(cl / expected - 1) < 0.02,
      f"{cl*1e6:.1f} us vs closed form {expected*1e6:.1f} us (log-log interpolation)")

f = ROOT / "results" / "runs" / "strength_duration" / "strength_duration.json"
if f.exists():
    d = json.loads(f.read_text())
    check("committed run", d["criterion"].startswith("aim3-criteria-v1") and "Ranck" in d["published"]["source"]
          and len(d["rows"]) == 10, f"chronaxie over the pad {d['fits']['0.0']['weiss_chronaxie_us']:.1f} us")
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
