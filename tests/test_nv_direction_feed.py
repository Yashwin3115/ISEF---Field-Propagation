"""NV ideas 3-4 (Dec 5), SIMULATED: direction readout and feed cancellation.

1. perp_ratio: a stimulus along x and an axon field along y give leak
   |Bs| sin(delta) / |Bax|; an axon field parallel to the stimulus keeps 0
2. NV axes: four unit <111> vectors, pairwise |cos| = 1/3
3. polyline_B equals the segment sum; a closed square loop's centre field;
   a gradiometer in a uniform field gives 0 stimulus
4. runs/nv_uses.py --quick: for a tangential axon the perpendicular readout
   (1 deg) beats |B| and the electric ratio at every distance at depths 10
   and 30 um (at 100 um it loses: the axon's field is too weak there); for a
   radial axon with the vertical feed it keeps < 1% of the axon; the
   bipolar electric ratio is below the monopolar one
"""
import sys
import json
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from nv_uses import NV_AXES, perp_ratio, axis_ratios, polyline_B, gradiometer_ratio
from magnetic import biot_savart_segments, MU0

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

# 1
r1, k1 = perp_ratio([1e-7, 0, 0], [0, 1e-11, 0], 1.0)
r0, k0 = perp_ratio([1e-7, 0, 0], [1e-11, 0, 0], 1.0)
check("perp_ratio", abs(r1 - 1e4 * np.sin(np.radians(1))) < 1e-9 and k1 == 1e-11 and k0 == 0.0, f"{r1:.2f}")

# 2
G = np.abs(NV_AXES @ NV_AXES.T)
check("NV axes", np.allclose(np.diag(G), 1) and np.allclose(G[~np.eye(4, dtype=bool)], 1 / 3), "")

# 3
a = 1e-3
sq = [[-a/2, -a/2, 0], [a/2, -a/2, 0], [a/2, a/2, 0], [-a/2, a/2, 0], [-a/2, -a/2, 0]]
Bp = polyline_B(sq, 1.0, [[0, 0, 0]])[0]
check("polyline and gradiometer", abs(Bp[2] / (2 * np.sqrt(2) * MU0 / (np.pi * a)) - 1) < 1e-12
      and gradiometer_ratio([1, 2, 3], [1, 2, 3], [1, 0, 0], [0, 0, 0]) == 0.0, "")

# 4
r = subprocess.run([sys.executable, str(ROOT / "runs" / "nv_uses.py"), "--quick"], capture_output=True, text=True)
j = json.loads((ROOT / "results" / "runs" / "nv_uses_quick" / "nv_uses.json").read_text())
t = [q for q in j["idea3_direction"] if q["axon"] == "tangential" and q["depth_um"] <= 30.0]
rad = [q for q in j["idea3_direction"] if q["axon"] == "radial" and q["feed"] == "vertical feed"]
bip = [q for q in j["idea4a_bipolar_paired"] if q["separation_um"] == 17.5 and q["depth_um"] == 10.0]
mono = {q["rho_um"]: q["electric_ratio"] for q in j["idea3_direction"] if q["depth_um"] == 10.0 and q["azimuth_deg"] == 0.0}
check("quick run: tangential perpendicular readout wins; radial vertical-feed keeps nothing; bipolar electric lower",
      r.returncode == 0 and j["simulated"]
      and all(q["perp_ratio_delta_1deg"] < q["magnitude_ratio"] and q["perp_ratio_delta_1deg"] < q["electric_ratio"]
              for q in t)
      and all(q["axon_perp_fraction"] < 0.01 for q in rad)
      and all(q["electric_ratio_bipolar"] < mono[q["rho_um"]] for q in bip if q["azimuth_deg"] == 0.0),
      f"{len(t)} tangential cases, {len(rad)} radial vertical-feed cases")
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
