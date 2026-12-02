"""v1.1 tolerances for the on-the-day inputs of a phantom prediction set
(rule of Dec 2, 2026; notes/phantom_pass_criteria.md, "v1.1 tolerances").

    python runs/phantom_tolerances.py results/phantom_predictions/<label> [--grids 8,4,2]

phantom_predict.py already writes the table into pass_criteria.json (grid x4).
This script recomputes it from a prediction set's predictions.json (its setup
and its committed bands) on one or more grids, to show that the sensitivity
grid is adequate: the rounded tolerances must not change between x4 and x2.
Writes results/phantom_tolerances/<label>/tolerances.json.
"""
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phantom import v11_tolerances

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    sys.exit(__doc__)
grids = [4.0]
if "--grids" in sys.argv:
    g = sys.argv[sys.argv.index("--grids") + 1]
    args = [a for a in args if a != g]
    grids = [float(v) for v in g.split(",")]
pdir = Path(args[0])
pred = json.loads((pdir / "predictions.json").read_text())
if pred.get("quick"):
    print("WARNING: QUICK predictions (coarse bands): the table is for testing only.")
if not pred.get("setup_file"):
    print("WARNING: ASSUMED geometry (no setup file): the table shows the method, not the final numbers.")
res = {}
for f in grids:
    t = time.time()
    res[f"x{f:g}"] = v11_tolerances(pred["setup"], pred["experiments"], f, verbose=False)
    print(f"grid x{f:g}: {time.time() - t:.0f} s")
names = list(next(iter(res.values()))["inputs"])
print(f"\n{'input':48s}" + "".join(f"{'x'+format(f, 'g')+' computed':>16}{'rounded':>9}" for f in grids)
      + "   binding reading (finest grid)")
for n in names:
    cells = ""
    for f in grids:
        v = res[f"x{f:g}"]["inputs"][n]
        cells += (f"{v['computed_mm']:16.3f}{v['rounded_mm']:9.1f}" if v["computed_mm"] is not None
                  else f"{'n/a':>16}{'n/a':>9}")
    fin = res[f"x{grids[-1]:g}"]["inputs"][n]
    print(f"{fin['description'][:48]:48s}{cells}   {fin['binding_reading']}")
out = ROOT / "results" / "phantom_tolerances" / pdir.name
out.mkdir(parents=True, exist_ok=True)
(out / "tolerances.json").write_text(json.dumps({"predictions": str(pdir), "by_grid": res}, indent=2))
print(f"\nwrote {out.relative_to(ROOT)}/tolerances.json")
