"""Sensitivity of a phantom prediction set to the on-the-day inputs: a
DESCRIPTIVE report (no threshold, no verdict). The v1.1 rule (Dec 2, 2026;
notes/phantom_pass_criteria.md) reruns the prediction with the measured
inputs every time; this only records how much each input matters.

    python runs/phantom_sensitivity.py results/phantom_predictions/<label> [--grids 8,4,2]

phantom_predict.py already writes the table into pass_criteria.json (grid x4).
This script recomputes it from a prediction set's predictions.json (its setup
and its committed bands) on one or more grids, to show how much the numbers
depend on the grid.
Writes results/phantom_sensitivity/<label>/sensitivity.json.
"""
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phantom import on_day_sensitivity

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
    res[f"x{f:g}"] = on_day_sensitivity(pred["setup"], pred["experiments"], f, verbose=False)
    print(f"grid x{f:g}: {time.time() - t:.0f} s")
names = list(next(iter(res.values()))["inputs"])
print("\nInput change (mm) that moves the most sensitive committed reading by 10% of its band half-width")
print(f"{'input':48s}" + "".join(f"{'x' + format(f, 'g'):>10}" for f in grids) + "   most sensitive reading (finest grid)")
for n in names:
    cells = ""
    for f in grids:
        v = res[f"x{f:g}"]["inputs"][n]["change_moving_a_reading_by_10pct_of_its_band_mm"]
        cells += f"{v:10.3f}" if v is not None else f"{'n/a':>10}"
    fin = res[f"x{grids[-1]:g}"]["inputs"][n]
    print(f"{fin['description'][:48]:48s}{cells}   {fin['most_sensitive_reading']}")
out = ROOT / "results" / "phantom_sensitivity" / pdir.name
out.mkdir(parents=True, exist_ok=True)
(out / "sensitivity.json").write_text(json.dumps({"predictions": str(pdir), "by_grid": res}, indent=2))
print(f"\nwrote {out.relative_to(ROOT)}/sensitivity.json")
