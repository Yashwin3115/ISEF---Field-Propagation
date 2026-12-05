"""P1 quasi-static check (Dec 5).

1. aCSF at 100 kHz: omega eps / sigma < 1e-3; skin depth and wavelength
   larger than the tank, and the induction term (r / skin depth)^2 below 1%
   at the farthest probe (60 mm)
2. the numbers against hand values: eps / sigma = 80 eps0 / 1.55 S/m; skin
   depth sqrt(2 / (omega mu0 sigma)); in a good conductor the wavelength is
   2 pi x skin depth (to 1e-3)
3. runs/quasistatic_check.py runs and writes its table
"""
import sys
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from quasistatic import quasistatic_numbers, EPS0, MU0
from phantom import load_setup

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

s = load_setup()
sig = s["saline_concentrations"]["solutions"]["acsf"]["nominal_sigma_S_per_m"]
size = max(s["part6"]["tank_inside_mm"]) * 1e-3
q = quasistatic_numbers(sig, 80.0, 100e3, size)
check("aCSF at 100 kHz is quasi-static", q["omega_eps_over_sigma"] < 1e-3 and q["skin_depth_over_size"] > 3
      and q["wavelength_over_size"] > 10 and (0.060 / q["skin_depth_m"]) ** 2 < 0.01,
      f"omega eps/sigma {q['omega_eps_over_sigma']:.2e}; skin depth {q['skin_depth_m']:.2f} m; wavelength "
      f"{q['wavelength_m']:.2f} m; tank {size*1e3:.0f} mm")
w = 2 * np.pi * 100e3
check("hand values", abs(q["relaxation_time_s"] / (80 * EPS0 / sig) - 1) < 1e-12
      and abs(q["skin_depth_m"] / np.sqrt(2 / (w * MU0 * sig)) - 1) < 1e-12
      and abs(q["wavelength_m"] / (2 * np.pi * q["skin_depth_m"]) - 1) < 1e-3,
      f"eps/sigma {q['relaxation_time_s']*1e9:.3f} ns; wavelength / (2 pi delta) - 1 = "
      f"{q['wavelength_m'] / (2 * np.pi * q['skin_depth_m']) - 1:.1e}")
r = subprocess.run([sys.executable, str(ROOT / "runs" / "quasistatic_check.py")], capture_output=True, text=True)
check("runs/quasistatic_check.py", r.returncode == 0 and "acsf" in r.stdout and "quasi-static" in r.stdout,
      r.stdout.strip().splitlines()[-2] if r.returncode == 0 else r.stderr[-300:])
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
