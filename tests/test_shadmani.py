"""Item 17 (Dec 5): Shadmani 2019 saturation radius (runs/shadmani_saturation.py).

1. radius_el: 0 when nothing saturates, grows with amplitude and shrinks
   with the input range, and excludes the stimulating electrode
2. the quick run: R_solution positive, radii monotonic over the family, the
   required inputs are blank so the verdict is None, and the pairs giving
   5 +- 1 electrodes are listed
"""
import sys
import json
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs"))
sys.path.insert(0, str(ROOT / "src"))
from shadmani_saturation import radius_el, AMPS_MV, RANGES_MV

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

d = np.arange(0, 30, dtype=float)
Z = 1e4 / (1 + d)
r1 = radius_el(Z, d, 1e-6, 1e-3)          # |Z| I > 1 mV  -> d < 9
r2 = radius_el(Z, d, 2e-6, 1e-3)
r3 = radius_el(Z, d, 1e-6, 3e-3)
r0 = radius_el(Z, d, 1e-6, 1.0)
check("radius_el", r1 == 8 and r2 > r1 and r3 < r1 and r0 == 0.0, f"{r1}, {r2}, {r3}, {r0}")

r = subprocess.run([sys.executable, str(ROOT / "runs" / "shadmani_saturation.py"), "--quick"],
                   capture_output=True, text=True)
j = json.loads((ROOT / "results" / "runs" / "shadmani_saturation_quick" / "shadmani_saturation.json").read_text())
tp = j["by_return"]["top_plate"]
fam = tp["radius_electrodes"]
mono = all(fam[str(A)][str(R1)] >= fam[str(A)][str(R2)] for A in AMPS_MV for R1, R2 in zip(RANGES_MV, RANGES_MV[1:])) \
    and all(fam[str(A1)][str(R)] <= fam[str(A2)][str(R)] for R in RANGES_MV for A1, A2 in zip(AMPS_MV, AMPS_MV[1:]))
check("quick run: family monotonic, no verdict without the paper's inputs",
      r.returncode == 0 and tp["R_solution_ohm"] > 0 and mono and j["verdict"] is None
      and j["required_inputs"]["stim_amplitude_mV"] is None,
      f"pairs giving 5 +- 1 electrodes: {tp['pairs_within_1_electrode_of_5']}")

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
