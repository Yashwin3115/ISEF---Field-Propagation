"""Checks for src/layer_theory.py (single electrode and endless row under a plate).

1. mirror images and K0 series give the same potential
2. one K0 term beats 10 image pairs at r = 2h
3. far out the decay length tends to 2h/pi once the 1/sqrt(r) factor is removed
4. the p. 253 formula holds (F added directly = F from the flip)
5. row formulas = adding the row electrode by electrode (same sign, alternating)
6. the short row formula is refused for p > h, where it is inaccurate
7. the solver's saved single-electrode profiles, added up as a row, match the
   row formula within 1% (h = 1, 2, 3.5, 5 mm; theory beyond 220 pitches)
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs"))
from layer_theory import (layer_images, layer_series, decay_length, divisor_sum, divisor_sum_flipped,
                          row_voltage, row_voltage_exact, row_voltage_alternating, row_direct)
from row_formula import solver_rows, PITCH, SIGMA

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

rel = lambda a, b: float(np.max(np.abs(np.asarray(a) / np.asarray(b) - 1)))
h, s = 3.5e-3, SIGMA
r = np.array([0.05, 0.5, 1.0, 2.0]) * h
N = 200000                                       # alternating sum: average two cut-offs
im = (layer_images(r, h, s, N) + layer_images(r, h, s, N + 1)) / 2
e = rel(im, layer_series(r, h, s))
check("images = K0 series", e < 1e-7, f"worst {e:.1e}")

ex = layer_series(2 * h, h, s)
e1, e10 = rel(layer_series(2 * h, h, s, terms=1), ex), rel(layer_images(2 * h, h, s, 10), ex)
check("one term beats 10 image pairs at r = 2h", e1 < 0.002 and e10 > 0.5, f"{e1:.2%} vs {e10:.0%}")

q = np.array([20.0, 21.0]) * h
y = np.log(layer_series(q, h, s) * np.sqrt(q))
L = -(q[1] - q[0]) / (y[1] - y[0])
check("tail decay length = 2h/pi", abs(L / decay_length(h) - 1) < 0.001, f"ratio {L / decay_length(h):.5f}")

e = max(rel(divisor_sum_flipped(x), divisor_sum(x)) for x in (0.01, 0.1, 0.7, 2.0))
check("p. 253 formula", e < 1e-9, f"worst {e:.1e}")

e = max(rel(row_voltage(p, h, s), row_direct(p, h, s)) for p in (PITCH, h / 10, h / 2))
check("short row formula, p <= h/2", e < 1e-8, f"worst {e:.1e}")
e = max(rel(row_voltage_exact(p, h, s), row_direct(p, h, s)) for p in (h / 2, h, 2 * h, 3 * h))
check("exact row formula, wide spacing", e < 1e-8, f"worst {e:.1e}")
e = rel(row_voltage_alternating(PITCH, h, s), row_direct(PITCH, h, s, alternating=True))
check("alternating row", e < 1e-8, f"{e:.1e}")

try:
    row_voltage(2 * h, h, s); refused = False
except ValueError:
    refused = True
check("short formula refused for p > h", refused)

rows = solver_rows()
check("solver rows within 1% of the formula", len(rows) == 4 and all(abs(v["solver_over_formula_minus_1"]) < 0.01 for v in rows),
      "; ".join(f"h {v['h_mm']} mm {v['solver_over_formula_minus_1']:+.2%}" for v in rows))

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
