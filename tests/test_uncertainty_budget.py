"""R1 (Dec 5, item 13): uncertainty budget per reading, SYNTHETIC.

A fake fine solution with G = 1 / (2 pi r) along the recording line (no
height dependence), a constant reference wire, d ln G / d ln a = 0.3, grid
U = 2%:
1. each input's contribution matches its linearised value: position along
   the line sp / r, across ~ 0 (second order), height 0, electrode
   diameter 0.3 x its rel SD, grid U / 2; condition A only
2. the quadrature sum of the contributions matches the joint Monte Carlo
   within 5% at every reading
3. only=None is the full band; an unknown input name is refused
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phantom import uncertainty_budget, tank_bands, BAND_INPUTS, mm

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

dist = np.array([5.0, 10.0, 20.0, 40.0]) * mm
xy = np.column_stack([np.zeros(4), dist])
fine = {"geo": {"rec_xy": xy, "direction": np.array([0.0, 1.0]), "tip_z": np.array([0.5, 1.5]) * mm},
        "G_at": lambda P, dz: 1 / (2 * np.pi * np.hypot(P[:, 0], P[:, 1])),
        "G_reference": lambda rxy, z0, z1: np.full(len(rxy), 0.5),
        "ref_xy": np.array([0.0, 0.2]), "ref_z": (0.05, 0.051)}
unc = {"probe_position_sd_mm": 0.1, "probe_height_sd_mm": 0.1, "reference_position_sd_mm": 1.0,
       "electrode_diameter_rel_sd": 0.01, "sigma_meter_rel_sd": 0.01, "sigma_temp_coeff_per_C": 0.02,
       "temperature_sd_C": 0.5, "current_rel_sd": 0.01, "scope_gain_rel_sd": 0.015, "mc_samples": 20000,
       "mc_seed": 1}
UA = np.full(4, 0.02); UB = np.full(4, 0.02)
dl = np.full(4, 0.3)
b = uncertainty_budget(fine, UA, UB, 0.0, dl, 0.0, unc)
A = {k: np.array(v) for k, v in b["A"].items()}
exp_pos = 0.1 * mm / dist
ok1 = (np.allclose(A["probe position along the line"], exp_pos, rtol=0.05)
       and np.all(A["probe position across the line"] < 0.1 * exp_pos) and np.all(A["probe height"] == 0)
       and np.allclose(A["electrode diameter"], 0.003, rtol=0.05) and np.allclose(A["grid (numerical)"], 0.01, rtol=0.05)
       and np.allclose(A["temperature (through sigma)"], 0.01))
check("each contribution = its linearised value", ok1,
      "along: " + ", ".join(f"{a*100:.2f}%" for a in A["probe position along the line"]) +
      f" (sp/r {', '.join(f'{e*100:.2f}%' for e in exp_pos)}); largest at 5 mm: {b['largest_A'][0]}")
q, j = np.array(b["quadrature_A"]), np.array(b["joint_A"])
check("quadrature sum = joint Monte Carlo", np.all(np.abs(q / j - 1) < 0.05),
      "ratio " + ", ".join(f"{x:.3f}" for x in q / j))
full = tank_bands(fine, UA, UB, 0.0, dl, 0.0, unc)
full2 = tank_bands(fine, UA, UB, 0.0, dl, 0.0, unc, only=None)
try:
    tank_bands(fine, UA, UB, 0.0, dl, 0.0, unc, only="moon phase"); refused = False
except ValueError:
    refused = True
check("full band unchanged; unknown input refused", np.array_equal(full["A"], full2["A"]) and refused,
      f"{len(BAND_INPUTS)} geometric inputs + 4 common")
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
