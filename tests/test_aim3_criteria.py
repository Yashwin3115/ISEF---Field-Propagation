"""Checks for the Aim 3 activation criterion (notes/aim3_criteria.json) and
its implementation (src/aim3_setup.py, Axon.run fire_level_mV / fire_until_ms).
Fast: a point-source field on a short axon, no solver.

1. the criterion file loads, is version aim3-criteria-v1, and has the primary
   rule and all five alternatives
2. defaults unchanged: fire_level_mV=0 and no window give the same result as
   before (the existing tests in tests/test_neuron.py also cover this)
3. a regenerative spike crosses -20, 0 and +20 mV alike: the threshold is the
   same at the three levels
4. the window matters only if it is shorter than the propagation time: a
   0.05 ms window after the pulse cannot see a spike 500 um away (no
   threshold), the local-only criterion still finds one
5. check sites: 500 um either side of the centre; local = the centre
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from aim3_setup import (load_criteria, criterion, check_sites, threshold_search, unit_current, pulse_end_ms,
                        make_axon, LENGTH, OFFSETS_UM)
from neuron import straight_axon_points
from maxone import um, mm

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

crit = load_criteria()
alts = set(crit["sensitivity_alternatives"])
check("criterion file", crit["version"] == "aim3-criteria-v1" and crit["primary"]["level_mV"] == 0.0
      and crit["primary"]["check_distance_um"] == 500.0
      and alts == {"level_minus20", "level_plus20", "local_only", "window_1p5", "window_2p5"},
      f"{crit['version']}: {crit['primary']['level_mV']} mV at {crit['primary']['check_distance_um']} um, "
      f"window {crit['primary']['window_after_pulse_end_ms']} ms; alternatives {sorted(alts)}")

N, DT = 400, 0.002
sigma, sx, sy = 1.5, 0.0, 0.0
F = {"R_sol": 27e3, "C": 0.53e-9, "sigma": sigma, "sx": sx, "sy": sy}
pts, _ = straight_axon_points(np.array([sx, sy + 10 * um, 5 * um]), np.array([1.0, 0.0]), LENGTH, N)
r = np.sqrt((pts[:, 0] - sx) ** 2 + (pts[:, 1] - sy) ** 2 + pts[:, 2] ** 2)
Phi = (1 / (2 * np.pi * sigma * r))[:, None]
t_end = pulse_end_ms() + 2.5
iu = unit_current(F, DT, t_end)
sites = check_sites(N, crit["primary"])
check("check sites", sites == [N // 2 - 100, N // 2 + 100] and check_sites(N, criterion(crit, "local_only")) == [N // 2],
      f"primary {sites} (5 um compartments: 100 = 500 um); local {check_sites(N, criterion(crit, 'local_only'))}")

th = {}
for name in ("primary", "level_minus20", "level_plus20", "local_only"):
    t, b = threshold_search(make_axon(N, DT), Phi, iu, DT, criterion(crit, name), crit)
    th[name] = float(t[0] * 1e3)
same = abs(th["level_minus20"] - th["primary"]) < 2 and abs(th["level_plus20"] - th["primary"]) < 2
check("crossing level does not change a propagated threshold", np.isfinite(th["primary"]) and same,
      f"-20 / 0 / +20 mV: {th['level_minus20']:.1f} / {th['primary']:.1f} / {th['level_plus20']:.1f} mV; "
      f"local only {th['local_only']:.1f} mV")
short = dict(criterion(crit, "primary")); short["window_after_pulse_end_ms"] = 0.05
t_short, _ = threshold_search(make_axon(N, DT), Phi, iu, DT, short, crit)
loc_short = dict(criterion(crit, "local_only")); loc_short["window_after_pulse_end_ms"] = 0.05
t_loc, _ = threshold_search(make_axon(N, DT), Phi, iu, DT, loc_short, crit)
check("window shorter than propagation", not np.isfinite(t_short[0]) and np.isfinite(t_loc[0]),
      f"0.05 ms window: propagated {'none' if not np.isfinite(t_short[0]) else f'{t_short[0]*1e3:.1f} mV'}, "
      f"local {t_loc[0]*1e3:.1f} mV")
print("ALL PASS" if ok_all else "SOME FAILED")
