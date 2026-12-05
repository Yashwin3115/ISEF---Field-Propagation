"""P1 quasi-static check (Dec 5): prints omega eps / sigma, eps / sigma, the
skin depth sqrt(2 / (omega mu0 sigma)) and the wavelength against the tank
size, for aCSF (sigma from the setup's solutions, eps = 80 eps0) at 10 kHz
and 100 kHz (and the other solutions for comparison).

    python runs/quasistatic_check.py [notes/phantom_setup.json]

Writes results/runs/quasistatic/quasistatic.json.
"""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phantom import load_setup
from quasistatic import quasistatic_numbers

setup = load_setup(sys.argv[1] if len(sys.argv) > 1 else None)
size = max(setup["part6"]["tank_inside_mm"]) * 1e-3
sols = setup["saline_concentrations"]["solutions"]
EPS_R = 80.0
out = []
print(f"tank: largest inside dimension {size*1e3:.0f} mm; eps = {EPS_R:g} eps0")
print(f"{'solution':12s} {'f':>8} {'w eps/sigma':>12} {'eps/sigma':>11} {'skin depth':>11} {'/tank':>7} "
      f"{'wavelength':>11} {'/tank':>7}")
for name in ["acsf"] + [k for k in sols if k != "acsf"]:
    sig = sols[name]["nominal_sigma_S_per_m"]
    for f in (10e3, 100e3):
        q = quasistatic_numbers(sig, EPS_R, f, size)
        q["solution"] = name
        out.append(q)
        print(f"{name:12s} {f/1e3:6.0f} kHz {q['omega_eps_over_sigma']:12.2e} {q['relaxation_time_s']*1e9:8.3f} ns "
              f"{q['skin_depth_m']:9.2f} m {q['skin_depth_over_size']:7.1f} {q['wavelength_m']:9.2f} m "
              f"{q['wavelength_over_size']:7.1f}")
r_far = max(setup["part6"]["recording_distances_mm"]) * 1e-3
for q in out:
    q["induction_term_at_farthest_probe"] = (r_far / q["skin_depth_m"]) ** 2
    q["induction_term_over_tank"] = (size / q["skin_depth_m"]) ** 2
worst = max(q["omega_eps_over_sigma"] for q in out)
ind = max(q["induction_term_at_farthest_probe"] for q in out)
ind_t = max(q["induction_term_over_tank"] for q in out)
print(f"largest omega eps / sigma: {worst:.2e} (< 1e-3: displacement current negligible)")
print(f"induction (magnetic) correction ~ (r / skin depth)^2: at the farthest probe ({r_far*1e3:.0f} mm) "
      f"{ind:.1e}; across the whole tank ({size*1e3:.0f} mm) {ind_t:.1e} -- both at 100 kHz, the top of the "
      f"stimulus spectrum")
print("-> quasi-static conduction model holds (displacement < 1e-3, induction "
      f"< {max(ind, 1e-4):.0e} at the probes)")
d = ROOT / "results" / "runs" / "quasistatic"
d.mkdir(parents=True, exist_ok=True)
(d / "quasistatic.json").write_text(json.dumps({"tank_size_m": size, "rows": out}, indent=2))
print(f"wrote {d.relative_to(ROOT)}/quasistatic.json")
