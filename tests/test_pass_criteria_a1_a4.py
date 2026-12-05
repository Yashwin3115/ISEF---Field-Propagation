"""Pass-criteria amendments A2-A4 (Dec 2, 2026, before any measurement), on
SYNTHETIC data. (A1, the droop-only interface verdict, is checked in
tests/test_interface_pipeline.py.)

1. A4: the uniform-current disk on an insulating plane. On the axis the
   numerical integral (evaluated a hair off the axis, so the quadrature path
   is used) matches the closed form G(z) = (sqrt(a^2 + z^2) - z) / (pi a^2);
   off the axis it matches a brute-force sum over the disk surface; far away
   it becomes the point source on the plane, 1 / (2 pi r).
2. A2: repeats of one (layout, condition, solution, position) are averaged
   before Rules 1-3: n counts positions, two sessions in different solutions
   are NOT averaged together, and the spread between repeats enters the
   averaged reading's noise term (SD / sqrt(n)).
3. A3/A4 roles at commit time: only the fairest (referenced) point source
   gets a verdict; the uniform-current disk gets one only with >= 3
   discriminating near-zone positions; every other model is descriptive.
4. End to end (runs/phantom_compare.py on a synthetic committed set): verdict
   lines name only the verdict-bearing models; the others are printed as
   "descriptive, no verdict"; coverage is counted on averaged readings.
5. v1.1 rule (Dec 2): always rerun with the measured on-the-day inputs. The
   on-the-day sensitivity is descriptive only: no threshold or rounded
   tolerance is produced, and the numbers are right on a synthetic case.
"""
import sys
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phantom import uniform_disk_half_space, point_half_space, sensitivity_from, V11_RULE
from phantom_analysis import predict_rows, average_repeats, coverage
from phantom_criteria import resolve_criteria, k_min, UNIFORM_DISK, RULES

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

# 1 ---------------------------------------------------------------- A4 formula
a = 4e-3
zs = np.array([0.0, 0.1e-3, 0.5e-3, 1e-3, 4e-3, 20e-3])
num = np.array([uniform_disk_half_space(1e-9, z, a) for z in zs])
exact = (np.sqrt(a ** 2 + zs ** 2) - zs) / (np.pi * a ** 2)
e_axis = float(np.max(np.abs(num / exact - 1)))
r0, z0 = 2.5e-3, 0.7e-3
n = 2001
xs = np.linspace(-a, a, n); X, Y = np.meshgrid(xs, xs); m = X ** 2 + Y ** 2 <= a ** 2
w = (xs[1] - xs[0]) ** 2
brute = np.sum(w / np.sqrt((X[m] - r0) ** 2 + Y[m] ** 2 + z0 ** 2)) / (np.pi * a ** 2) / (2 * np.pi)
e_off = abs(uniform_disk_half_space(r0, z0, a) / brute - 1)
e_far = abs(uniform_disk_half_space(0.3, 0.0, a) / point_half_space(0.3) - 1)
check("A4: uniform-current disk vs closed form on the axis, brute force off it, point source far away",
      e_axis < 1e-6 and e_off < 2e-3 and e_far < 1e-4,
      f"axis max rel. error {e_axis:.1e}; off-axis {e_off:.1e} (grid sum); far {e_far:.1e}")

# synthetic committed set: 8 mm disk (near zone = within 6 mm), B = 0.9/(2 pi r) - 2
d_mm = np.array([1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20.0])
half = 1 / (2 * np.pi * d_mm * 1e-3)
def layout_rows(GB, uni):
    GA = GB + 30.0
    return [{"distance_mm": float(d), "G_A_per_m": float(ga), "G_A_lo_per_m": float(ga * 0.97),
             "G_A_hi_per_m": float(ga * 1.03), "G_B_per_m": float(gb),
             "G_B_lo_per_m": float(gb * 0.97), "G_B_hi_per_m": float(gb * 1.03),
             "G_point_full_space_per_m": float(h / 2), "G_point_half_space_per_m": float(h),
             "G_disk_half_space_per_m": float(h), "G_uniform_disk_half_space_per_m": float(u),
             "G_point_half_space_referenced_per_m": float(h - 1.0),
             "G_point_full_space_referenced_per_m": float(h / 2 - 0.5)}
            for d, ga, gb, h, u in zip(d_mm, GA, GB, half, uni)]
GB = 0.9 * half - 2
s6 = {"stim_disk_diameter_mm": 8.0}
# layout U_far: the uniform disk differs from the full model near the electrode (x 1.3)
# layout U_near: it equals the full model near the electrode, differs only far away
EXP = {"U_far": {"rows": layout_rows(GB, 1.3 * GB), "setup_part6": s6,
                 "difference_A_minus_B": {"G_A_minus_B_per_m": 30.0, "G_lo_per_m": 29.0, "G_hi_per_m": 31.0}},
       "U_near": {"rows": layout_rows(GB, np.where(d_mm <= 6, GB, 1.3 * GB)), "setup_part6": s6,
                  "difference_A_minus_B": {"G_A_minus_B_per_m": 30.0, "G_lo_per_m": 29.0, "G_hi_per_m": 31.0}}}
setup = {"uncertainties": {"sigma_meter_rel_sd": 0.005, "sigma_temp_coeff_per_C": 0.02, "temperature_sd_C": 0.2,
                           "current_rel_sd": 0.005, "scope_gain_rel_sd": 0.005}}
pred = {"experiments": EXP, "derived": {}, "part7": [], "setup": setup}
crit = resolve_criteria(EXP, {}, [], setup)

# 3 ------------------------------------------------------------ A3/A4 roles
sm_f = crit["experiments"]["U_far"]["simple_models_condition_B"]
sm_n = crit["experiments"]["U_near"]["simple_models_condition_B"]
fair = crit["experiments"]["U_far"]["fairest_simple_model"]
roles_f = {k: v["role"] for k, v in sm_f.items()}
others = [k for k in roles_f if k not in (fair, UNIFORM_DISK)]
check("A3/A4: verdict only for the fairest point source and a near-testable uniform disk",
      fair == "point, half space, referenced" and roles_f[fair] == "verdict"
      and roles_f[UNIFORM_DISK] == "verdict" and sm_n[UNIFORM_DISK]["role"] == "descriptive"
      and all(roles_f[k] == "descriptive" for k in others) and len(others) == 4,
      f"U_far: uniform disk near positions {sm_f[UNIFORM_DISK]['near_distances_mm']} mm -> "
      f"{roles_f[UNIFORM_DISK]}; U_near: {sm_n[UNIFORM_DISK]['near_distances_mm']} -> "
      f"{sm_n[UNIFORM_DISK]['role']}; descriptive: {', '.join(others)}")

# 2 ------------------------------------------------------- A2 repeat averaging
# sessions 1 and 2 share solution S1 (repeats); session 3 is solution S2
sessions = [{"session": 1.0, "solution": "S1", "sigma_start": 1.55, "sigma_end": 1.55, "sigma_rel_sd": 0.005},
            {"session": 2.0, "solution": "S1", "sigma_start": 1.50, "sigma_end": 1.50, "sigma_rel_sd": 0.005},
            {"session": 3.0, "solution": "S2", "sigma_start": 0.80, "sigma_end": 0.80, "sigma_rel_sd": 0.005}]
rng = np.random.default_rng(3)
def make(lay="U_far", rel_offsets=(0.0, 0.0, 0.0), noise=3e-7, pulses=(100.0,)):
    meas = []
    for s, off in zip(sessions, rel_offsets):
        sig = s["sigma_start"]
        for k, row in enumerate(EXP[lay]["rows"]):
            for cond in ("A", "B"):
                for pw in pulses:
                    I = 1e-4 if pw == 100.0 else 5e-5
                    V = I * row[f"G_{cond}_per_m"] / sig * (1 + off) + rng.normal(0, noise)
                    meas.append({"part": 6.0, "session": s["session"], "layout": lay, "position": float(k),
                                 "condition": cond, "stim_index": 0.0, "pulse_width_us": pw, "current_A": I,
                                 "current_rel_sd": 0.005, "plateau_V": V, "noise_floor_V": noise})
    return meas
raw = predict_rows(make(pulses=(100.0, 200.0)), sessions, pred)
avg = average_repeats(raw, sessions, pred)
avgB = [r for r in avg if r["condition"] == "B"]
nrep = sorted(set((r["solution"], r["n_repeats"]) for r in avg))
_, kB, nB = coverage(avgB)
# repeats that disagree by +-4% (sessions 1, 2): the spread must show up in the noise term
raw2 = predict_rows(make(rel_offsets=(+0.04, -0.04, 0.0), noise=1e-9), sessions, pred)
avg2 = average_repeats(raw2, sessions, pred)
r_s1 = [r for r in avg2 if r["solution"] == "S1" and r["condition"] == "B" and int(r["position"]) == 3][0]
x_rel_sd = r_s1["repeat_sd_rel"]
expect = abs(r_s1["plateau_V"]) * x_rel_sd / np.sqrt(2)
check("A2: repeats averaged per (layout, condition, solution, position); spread enters the noise",
      len(raw) == 120 and len(avg) == 40 and nB == 20 and kB == 20 and nrep == [("S1", 4), ("S2", 2)]
      and abs(x_rel_sd - 0.08 / np.sqrt(2)) < 0.01 and abs(r_s1["noise_floor_V"] / expect - 1) < 0.01
      and k_min(nB) == k_min(20),
      f"{len(raw)} raw rows -> {len(avg)} averaged readings (n_B = {nB}, {kB} covered); "
      f"S1 averages 4 rows (2 sessions x 2 pulse settings), S2 2; +-4% repeats -> repeat SD "
      f"{x_rel_sd*100:.1f}%, noise term {r_s1['noise_floor_V']*1e6:.2f} uV (= SD/sqrt(2))")

# 4 ---------------------------------------------------- end to end (compare)
tmp = Path(tempfile.mkdtemp())
name = "_test_pass_criteria_a1_a4"
pdir = tmp / name; pdir.mkdir()
(pdir / "predictions.json").write_text(json.dumps(dict(pred, setup_file="synthetic")))
(pdir / "pass_criteria.json").write_text(json.dumps(crit))
meas = make() + make("U_near")
cols = list(meas[0])
(tmp / "m.csv").write_text(",".join(cols) + "\n" + "\n".join(",".join(str(r[c]) for c in cols) for r in meas))
(tmp / "s.csv").write_text("session,part,solution,sigma_start,sigma_end,sigma_rel_sd\n" + "\n".join(
    f"{s['session']},6,{s['solution']},{s['sigma_start']},{s['sigma_end']},{s['sigma_rel_sd']}" for s in sessions))
c = subprocess.run([sys.executable, str(ROOT / "runs" / "phantom_compare.py"), str(pdir), str(tmp / "m.csv"),
                    str(tmp / "s.csv")], capture_output=True, text=True)
out = c.stdout
vsec = out.split("8. VERDICTS")[-1] if "8. VERDICTS" in out else ""
vlines = [l for l in vsec.splitlines() if "full model vs" in l]
named = sorted(set(l.split("full model vs ")[1].split(":")[0].split(" [")[0] for l in vlines))
cov = [l for l in out.splitlines() if "U_far, condition B, S1" in l and "inside the committed band" in l]
check("end to end: verdicts only for verdict-bearing models; others descriptive; n = averaged positions",
      c.returncode == 0 and named == sorted([fair, UNIFORM_DISK])
      and not any("U_near: full model vs uniform" in l for l in vlines)
      and out.count("descriptive, no verdict") == 9 and bool(cov) and "/10 " in cov[0],
      f"verdict models: {named}; {out.count('descriptive, no verdict')} descriptive lines; "
      + (cov[0].strip() if cov else c.stderr[-400:]))
shutil.rmtree(tmp, ignore_errors=True)
for sub in ("results", "figures"):
    shutil.rmtree(ROOT / sub / "phantom_comparison" / name, ignore_errors=True)

# 5 ------------------------------------------------- v1.1 rule, sensitivity
hw = {"L": np.array([1.0, 2.0, 0.5])}
lab = {"L": ["G_A at 1 mm", "G_B at 1 mm", "A - B difference"]}
sens = {"fill_depth_mm": {"L": np.array([0.1, 0.1, 0.1])},       # worst: A - B, 0.2 half-widths / mm
        "probe_tip_height_mm": {"L": np.array([0.0, 0.0, 0.0])}}
sf = sensitivity_from(sens, hw, lab)
fd = sf["fill_depth_mm"]
keys = set(k for v in sf.values() for k in v)
check("v1.1: always rerun; sensitivity descriptive (no threshold, correct numbers)",
      RULES.get("v1_1_always_rerun") is True and "every time" in V11_RULE
      and abs(fd["max_shift_in_band_half_widths_per_mm"] - 0.2) < 1e-12
      and abs(fd["change_moving_a_reading_by_10pct_of_its_band_mm"] - 0.5) < 1e-12
      and fd["most_sensitive_reading"] == "L: A - B difference"
      and sf["probe_tip_height_mm"]["change_moving_a_reading_by_10pct_of_its_band_mm"] is None
      and not any("round" in k or "toleran" in k for k in keys)
      and not any("toleran" in k for k in RULES),
      f"fill depth: {fd['max_shift_in_band_half_widths_per_mm']:.2f} half-widths per mm "
      f"({fd['most_sensitive_reading']}); no rounded/tolerance fields")

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
