"""Item 18 (Dec 5): Kolber CytoView MEA 48 well model (src/kolber.py).

1. geometry: 16 electrodes, 4 x 4 at 350 um; square pad of the 50 um disk's
   area; equal-area square well; fluid height = 400 uL / well area (18.1 mm)
2. solver checks (quick grid): reciprocity phi_5(stim 0) = phi_0(stim 5);
   the square's mirror symmetry (electrodes 1 and 4 seen from corner 0);
   stimulating-electrode resistance: a node-based pad acts half a cell wider
   on each side, so R x (1 + h/side) must be within 3% of the disk value
   1/(4 sigma a) (quick h = side/4: 5.26 kOhm x 1.25; fine h = side/8 gives
   5.87 kOhm x 1.125, the same 6.6 kOhm)
3. the ground matters: with a floor ground pad the 15-electrode pattern is
   much flatter than with the side wall (the far electrode is > 0.8 of the
   nearest vs < 0.3), so the prediction is a band over candidates
4. ground_positions is a REQUIRED blank: runs/kolber_predict.py without
   --quick / --draft is REFUSED and writes nothing
"""
import sys
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from kolber import KOLBER, SIDE, HEIGHT, PAD, electrode_xy, solve_well, normalized_pattern

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

# 1
E = electrode_xy()
a = KOLBER["well_diameter_m"] / 2
check("geometry", len(E) == 16 and abs(np.diff(np.unique(E[:, 0])).min() - 350e-6) < 1e-12
      and abs(PAD ** 2 - np.pi * 25e-6 ** 2) < 1e-15 and abs(SIDE ** 2 - np.pi * a ** 2) < 1e-12
      and abs(HEIGHT - 18.13e-3) < 0.05e-3,
      f"well side {SIDE*1e3:.2f} mm, fluid {HEIGHT*1e3:.2f} mm, pad {PAD*1e6:.1f} um")

# 2
p0, R0 = solve_well(0, "side wall", quick=True)
p5, R5 = solve_well(5, "side wall", quick=True)
rec = p0[5] / p5[0] - 1
sym = p0[1] / p0[4] - 1
Rd = 1 / (4 * KOLBER["sigma_S_per_m"] * 25e-6)
check("reciprocity, symmetry, spreading resistance",
      abs(rec) < 0.01 and abs(sym) < 1e-6 and abs(R0 * 1.25 / Rd - 1) < 0.03,
      f"reciprocity {rec:+.1e}, symmetry {sym:+.1e}, R {R0/1e3:.2f} kOhm vs disk {Rd/1e3:.2f} kOhm "
      f"(x 1.25 = {R0*1.25/1e3:.2f})")

# 3
recw, vw = normalized_pattern(p0, 0)
pf, _ = solve_well(0, "floor pad +x", quick=True)
recf, vf = normalized_pattern(pf, 0)
far = int(np.argmax(np.hypot(*(E[recw] - E[0]).T)))
check("ground position changes the normalized pattern", vw[far] < 0.3 and vf[far] > 0.8,
      f"farthest electrode: side wall {vw[far]:.2f}, floor pad {vf[far]:.2f} of the nearest")

# 4
out = ROOT / "results" / "runs" / "kolber"
existed = out.exists()
r = subprocess.run([sys.executable, str(ROOT / "runs" / "kolber_predict.py")], capture_output=True, text=True)
check("required ground_positions: committed run refused",
      KOLBER["ground_positions"] is None and r.returncode != 0 and "REFUSED" in (r.stderr + r.stdout)
      and out.exists() == existed, "")

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
