"""Item 11 (Dec 5, P3): the phantom space-constant layouts.

1. E4_top_mesh_20mm and E4_top_mesh_40mm: top mesh at the surface at two
   PLANNED fill depths; a committed run refuses until they are confirmed
2. both solve on a coarse grid with current conserved; the shallow layer
   decays faster (G(25)/G(10) smaller at 20 mm than at 40 mm)
3. far out, each decays like the layer's exponential: the log-slope between
   45 and 60 mm is within 25% of -pi/(2h) at 20 mm, h = saline above the floor
   (the 80 x 80 mm plate ends 40 mm from the disk, so the floor is the
   tank floor there)
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phantom import load_setup, solve_tank, missing_inputs

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

s = load_setup()
miss = [m for m in missing_inputs(s) if m.startswith("experiments.E4")]
check("planned fill depths gate the committed run", len(miss) == 2 and all("PLANNED" in m for m in miss),
      "; ".join(m.split(" (")[0] for m in miss))

res = {}
for name in ("E4_top_mesh_20mm", "E4_top_mesh_40mm"):
    r = solve_tank(s, f=6.0, verbose=False, layout=name)
    d = r["geo"]["dist"] / 1e-3
    G = r["G"]
    res[name] = (d, G, r)
d, G20, r20 = res["E4_top_mesh_20mm"]; _, G40, r40 = res["E4_top_mesh_40mm"]
i10, i25, i45, i60 = (int(np.argmin(np.abs(d - v))) for v in (10, 25, 45, 60))
check("both layouts solve; shallow decays faster",
      abs(r20["current_check"] - 1) < 1e-3 and abs(r40["current_check"] - 1) < 1e-3
      and G20[i25] / G20[i10] < G40[i25] / G40[i10],
      f"G(25)/G(10): 20 mm {G20[i25]/G20[i10]:.3f}, 40 mm {G40[i25]/G40[i10]:.3f}")

out = []
for h_mm, G in ((20.0, G20), (40.0, G40)):
    slope = np.log(G[i60] / G[i45]) / ((d[i60] - d[i45]) * 1e-3)
    exp_ = -np.pi / (2 * h_mm * 1e-3)
    out.append((h_mm, slope / exp_))
check("far-field decay near the layer exponential (20 mm)", abs(out[0][1] - 1) < 0.25,
      "; ".join(f"h {h:.0f} mm: slope / (-pi/2h) = {q:.2f}" for h, q in out))
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
