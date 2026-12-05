"""Published chip specifications (Dec 5, item 5).

1. Ballini 2014 and Shadmani 2019 chips are in CHIPS with the published
   numbers and their sources
2. per-chip layout: the dual-mode chip has 332 x 180 = 59,760 electrodes at
   13.5 um over 4.48 x 2.43 mm; every MaxOne variant keeps the 220 x 120,
   17.5 um layout (identical coordinates to before)
3. the small published pad is the default for NEW runs; PROVISIONAL is
   unchanged and results/predictions is identical to provisional-prediction-v1
4. a coarse field solve on the dual-mode chip conserves current and decays
   with distance
"""
import sys
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from maxone import (CHIPS, PROVISIONAL, NEW_RUN_CHIP, layout, all_electrodes, array_extent, transfer_run,
                    PITCH, um, mm)

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

B, D = CHIPS["MaxOne (Ballini 2014, 9.3x5.4)"], CHIPS["DualMode (Shadmani 2019, 3x7.5)"]
check("published chips in CHIPS",
      abs(B["pad_x"] * B["pad_y"] - 9.3 * 5.4 * um ** 2) < 1e-18 and "JSSC" in B["source"]
      and abs(D["pad_x"] - 3 * um) < 1e-15 and abs(D["pad_y"] - 7.5 * um) < 1e-15 and D["z_1kHz"] == (450e3, 450e3)
      and D["measured_saturation_radius_um"] == 67.5 and "TBME" in D["source"],
      "Ballini 9.3 x 5.4 um Pt; Shadmani 3 x 7.5 um Pt black, 450 kOhm, saturation 67.5 um")

c, r, x, y = all_electrodes("DualMode (Shadmani 2019, 3x7.5)")
ax, ay = array_extent("DualMode (Shadmani 2019, 3x7.5)")
c0, r0, x0, y0 = all_electrodes()
same = all(np.array_equal(all_electrodes(k)[2], x0) and np.array_equal(all_electrodes(k)[3], y0)
           for k in CHIPS if "pitch" not in CHIPS[k])
check("per-chip layout", len(c) == 59760 and abs(2 * ax - 4.482 * mm) < 1e-9 and abs(2 * ay - 2.43 * mm) < 1e-9
      and abs(np.diff(np.unique(x))[0] - 13.5 * um) < 1e-12 and same and len(c0) == 26400
      and layout() == (PITCH, 220, 120),
      f"dual-mode {len(c)} electrodes, {2*ax/mm:.3f} x {2*ay/mm:.2f} mm; MaxOne variants unchanged")

g = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "provisional-prediction-v1", "--",
                    "results/predictions"], capture_output=True)
check("small pad is the NEW-run default; provisional outputs untouched",
      NEW_RUN_CHIP == "MaxOne (Ballini 2014, 9.3x5.4)" and PROVISIONAL["chip"] == "MaxOne"
      and CHIPS["MaxOne"]["pad_x"] == 8.75 * um and g.returncode == 0,
      f"new runs: {NEW_RUN_CHIP}; PROVISIONAL: {PROVISIONAL['chip']}; results/predictions == tag")

f = transfer_run({"chip": "DualMode (Shadmani 2019, 3x7.5)", "stim_col_row": (166, 90)}, n_pad=3,
                 growth=1.3, h_array=150 * um, h_far=1.5 * mm, verbose=False)
k1 = (f["row"] == 90) & (f["col"] == 167); k5 = (f["row"] == 90) & (f["col"] == 171)
check("dual-mode field solve", abs(f["current_check"] - 1) < 1e-6 and abs(f["return_check"] - 1) < 1e-3
      and f["transfer_ohm"][k1][0] > f["transfer_ohm"][k5][0] > 0,
      f"R_solution {f['R_solution_ohm']/1e3:.1f} kOhm; 1 pitch {f['transfer_ohm'][k1][0]:.0f} Ohm, "
      f"5 pitches {f['transfer_ohm'][k5][0]:.0f} Ohm")

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
