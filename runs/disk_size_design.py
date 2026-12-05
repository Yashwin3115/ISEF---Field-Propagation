"""Choose the stimulating-disk diameter and the near probe distances so that
the experiment tests the FINITE ELECTRODE, not only the tank (Hub, Nov 16).

With a 0.5 mm disk the nearest probe (1 mm) is already four radii away, where
an equipotential disk and a point source differ by about 1%: the two models
can only be told apart far out, by the walls and the return. A larger disk
moves the probes inside a few radii, where the disk reads LOWER than a point
source (its potential is finite; the point source's is not).

For each diameter and each candidate distance (measured from the disk centre;
the probe tip is above the plate, so positions over the disk are allowed) this
prints the exact disk-on-insulating-plane reading, its 95% band, and the point
source at the same place. Band inputs are the setup's `uncertainties`: probe
position along and across, tip height, electrode diameter, plus a 2% grid
allowance. A distance counts as DISTINGUISHABLE if the point source lies
outside that band widened by the expected measurement uncertainty -- the same
rule as notes/phantom_pass_criteria.md.

This is an analytic design study (infinite plate, return far away). The
committed prediction still comes from the solver in the real tank
(runs/phantom_predict.py), which prints the same count for the real geometry.

    python runs/disk_size_design.py [notes/phantom_setup.json] [--tip 0.5,1.5] [--height-sd 0.1]
"""
import sys
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phantom import load_setup, disk_half_space, point_half_space, mm
from phantom_criteria import prior_meas_rel

args = [a for a in sys.argv[1:] if a.endswith(".json")]
setup = load_setup(args[0] if args else None)
unc = setup["uncertainties"]
tip = setup["part6"]["recording_tip_z_mm"]
if "--tip" in sys.argv:
    tip = [float(v) for v in sys.argv[sys.argv.index("--tip") + 1].split(",")]
m_rel = prior_meas_rel(unc)
GRID_REL = 0.02
DIAMS = [0.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
DIST = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.0, 10.0]
N = 20000
rng = np.random.default_rng(2026)
sp, sh = unc["probe_position_sd_mm"], unc["probe_height_sd_mm"]
if sh is None:                                   # Dec 5: a measured depth-stop repeatability is required
    from phantom import PROBE_HEIGHT_SD_PROVISIONAL_MM
    sh = PROBE_HEIGHT_SD_PROVISIONAL_MM
    print(f"probe_height_sd_mm not measured yet: using the provisional {sh} mm (design only)")
if "--height-sd" in sys.argv:
    sh = float(sys.argv[sys.argv.index("--height-sd") + 1])
zz = np.linspace(tip[0], tip[1], 21)


def reading(fn, rho_mm, dz_mm):
    """Tip-averaged G (1/m) for arrays of horizontal distance and height shift (mm)."""
    z = np.maximum(zz[None, :] + dz_mm[:, None], 0.02)
    return np.mean(fn(rho_mm[:, None] * mm, z * mm), axis=1)


print(f"probe tip {tip[0]:g}-{tip[1]:g} mm above the plate; position +-{sp:g} mm, height +-{sh:g} mm (1 SD); "
      f"expected measurement uncertainty {m_rel*100:.1f}% (95%)\n")
out = {"tip_z_mm": tip, "measurement_rel_95": m_rel, "diameters": {}}
for D in DIAMS:
    a = D / 2
    rows = []
    for d in DIST:
        da, dp = rng.normal(0, sp, N), rng.normal(0, sp, N)
        dz = np.maximum(rng.normal(0, sh, N), -(tip[0] - 0.05))
        rho = np.hypot(d + da, dp)
        aa = a * (1 + rng.normal(0, unc["electrode_diameter_rel_sd"], N))
        G = reading(lambda r, z: disk_half_space(r, z, aa[:, None] * mm), rho, dz) * (1 + rng.normal(0, GRID_REL / 2, N))
        lo, hi = np.percentile(G, [2.5, 97.5])
        z0 = np.zeros(1)
        g = float(reading(lambda r, z: disk_half_space(r, z, a * mm), np.array([d]), z0)[0])
        p = float(reading(lambda r, z: point_half_space(np.hypot(r, z)), np.array([d]), z0)[0])
        wl, wh = np.hypot(g - lo, m_rel * g), np.hypot(hi - g, m_rel * g)
        rows.append({"distance_mm": d, "disk": g, "lo": float(lo), "hi": float(hi), "point": p,
                     "point_over_disk": p / g, "band_rel": float((hi - lo) / 2 / g),
                     "distinguishable": bool(p < g - wl or p > g + wh)})
    n = sum(r["distinguishable"] for r in rows)
    out["diameters"][f"{D:g}"] = {"rows": rows, "n_distinguishable": n}
    print(f"disk {D:g} mm (radius {a:g} mm): point source distinguishable at {n} of {len(DIST)} candidate distances"
          + (": " + ", ".join(f"{r['distance_mm']:g}" for r in rows if r["distinguishable"]) + " mm" if n else ""))
    print("   mm from centre:  " + " ".join(f"{r['distance_mm']:6g}" for r in rows))
    print("   point / disk:    " + " ".join(f"{r['point_over_disk']:6.2f}" for r in rows))
    print("   band (+- %):     " + " ".join(f"{r['band_rel']*100:6.1f}" for r in rows))
    print("   distinguishable: " + " ".join(f"{'YES' if r['distinguishable'] else '-':>6}" for r in rows) + "\n")
d = ROOT / "results" / "runs" / "disk_size_design"
d.mkdir(parents=True, exist_ok=True)
(d / "design.json").write_text(json.dumps(out, indent=2))
print(f"wrote {d.relative_to(ROOT)}/design.json")
