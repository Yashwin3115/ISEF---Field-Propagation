"""Three solutions (Dec 5): 9 g/L saline, 4.5 g/L saline and aCSF, on
SYNTHETIC data.

1. the setup declares the three solutions, the aCSF recipe included, and
   pass_criteria.json lists them
2. readings carry their solution; an undeclared solution name is refused,
   and so is a reading whose solution contradicts its session's
3. conductivity collapse across three solutions: exact data collapse onto
   saline_9g in both other solutions; a 10% error in the aCSF readings is
   caught (aCSF pairs outside), the 4.5 g/L pairs still inside
4. the measured start-end conductivity drift widens the band: a 7% offset in
   the aCSF readings is outside with no drift and inside when the aCSF
   session drifted 12% during the session
5. Rule 1 per solution: average_repeats keeps solutions apart
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phantom import load_setup, SOLUTIONS
from phantom_analysis import predict_rows, sigma_collapse_test, average_repeats
from phantom_criteria import resolve_criteria

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

# 1
setup = load_setup()
sol = setup["saline_concentrations"]["solutions"]
rec = sol["acsf"]["recipe"]
d_mm = np.array([1, 2, 3, 5, 7, 10, 15, 20.0])
half = 1 / (2 * np.pi * d_mm * 1e-3)
rows = [{"distance_mm": float(d), "G_A_per_m": float(g + 30), "G_A_lo_per_m": float((g + 30) * 0.98),
         "G_A_hi_per_m": float((g + 30) * 1.02), "G_B_per_m": float(g), "G_B_lo_per_m": float(g * 0.98),
         "G_B_hi_per_m": float(g * 1.02), "reposition_ratio_A_band": [0.97, 1.03],
         "reposition_ratio_B_band": [0.97, 1.03], "G_point_half_space_referenced_per_m": float(h - 1)}
        for d, g, h in zip(d_mm, 0.9 * half - 2, half)]
EXP = {"E1_distance": {"rows": rows, "difference_A_minus_B": {"G_A_minus_B_per_m": 30.0, "G_lo_per_m": 29.0,
                                                              "G_hi_per_m": 31.0}}}
crit = resolve_criteria(EXP, {}, [], setup)
check("solutions declared (aCSF recipe) and listed in pass_criteria.json",
      list(sol) == ["saline_9g", "saline_4.5g", "acsf"] and rec["volume_L"] == 6.00 and rec["KCl_mM"] == 3.0
      and rec["CaCl2_mM"] == 2.0 and rec["MgSO4_mM"] == 1.0 and "HEPES" in rec["omitted"]
      and list(crit["solutions"]) == list(sol) and "per solution" in crit["solution_rules"],
      f"{', '.join(sol)}; aCSF {rec['volume_L']} L, KCl {rec['KCl_mM']} mM, CaCl2 {rec['CaCl2_mM']} mM, "
      f"MgSO4 {rec['MgSO4_mM']} mM")

pred = {"experiments": EXP, "derived": {}, "part7": [], "setup": setup}
def sessions(acsf_drift=0.0):
    return [{"session": 1.0, "solution": "saline_9g", "sigma_start": 1.55, "sigma_end": 1.55, "sigma_rel_sd": 0.005},
            {"session": 2.0, "solution": "saline_4.5g", "sigma_start": 0.80, "sigma_end": 0.80, "sigma_rel_sd": 0.005},
            {"session": 3.0, "solution": "acsf", "sigma_start": 1.52 * (1 - acsf_drift / 2),
             "sigma_end": 1.52 * (1 + acsf_drift / 2), "sigma_rel_sd": 0.005}]
rng = np.random.default_rng(4)
def make(ss, acsf_err=1.0, solution_col=True):
    meas = []
    for s in ss:
        sig = 0.5 * (s["sigma_start"] + s["sigma_end"])
        for k, row in enumerate(rows):
            for c in ("A", "B"):
                err = acsf_err if s["solution"] == "acsf" else 1.0
                m = {"part": 6.0, "session": s["session"], "layout": "E1_distance", "position": float(k),
                     "condition": c, "stim_index": 0.0, "pulse_width_us": 100.0, "current_A": 1e-4,
                     "current_rel_sd": 0.005, "noise_floor_V": 2e-7,
                     "plateau_V": 1e-4 * row[f"G_{c}_per_m"] / sig * err + rng.normal(0, 2e-7)}
                if solution_col:
                    m["solution"] = s["solution"]
                meas.append(m)
    return meas

# 2
ss = sessions()
r = predict_rows(make(ss), ss, pred)
bad1 = make(ss); bad1[0]["solution"] = "seawater"
bad2 = make(ss); bad2[0]["solution"] = "acsf"            # session 1 is saline_9g
errs = []
for b in (bad1, bad2):
    try:
        predict_rows(b, ss, pred); errs.append(False)
    except ValueError:
        errs.append(True)
check("readings carry their solution; undeclared or contradicting names refused",
      sorted(set(x["solution"] for x in r)) == ["acsf", "saline_4.5g", "saline_9g"] and all(errs)
      and sorted(set(x["solution"] for x in predict_rows(make(ss, solution_col=False), ss, pred)))
      == ["acsf", "saline_4.5g", "saline_9g"],
      "solution from the measurements CSV, or from the session when the column is empty")

# 3
sc = sigma_collapse_test(r, pred)
by = {s_: [q for q in sc if q["solutions"][1] == s_] for s_ in ("saline_4.5g", "acsf")}
sc_bad = sigma_collapse_test(predict_rows(make(ss, 1.10), ss, pred), pred)
bad_by = {s_: [q for q in sc_bad if q["solutions"][1] == s_] for s_ in ("saline_4.5g", "acsf")}
check("collapse across three solutions (reference saline_9g)",
      all(q["solutions"][0] == "saline_9g" for q in sc) and len(by["acsf"]) == 16 and len(by["saline_4.5g"]) == 16
      and all(q["covered"] for q in sc) and not any(q["covered"] for q in bad_by["acsf"])
      and all(q["covered"] for q in bad_by["saline_4.5g"])
      and all(q["scaling_test"] for q in by["saline_4.5g"]) and not any(q["scaling_test"] for q in by["acsf"]),
      f"exact: {len(sc)}/{len(sc)} inside (median {np.median([q['collapse_ratio'] for q in sc]):.3f}); "
      f"aCSF +10%: {sum(q['covered'] for q in bad_by['acsf'])}/16 inside; 4.5 g/L still "
      f"{sum(q['covered'] for q in bad_by['saline_4.5g'])}/16")

# 4 drift
nd = sigma_collapse_test(predict_rows(make(ss, 1.07), ss, pred), pred)
s12 = sessions(0.12)
wd = sigma_collapse_test(predict_rows(make(s12, 1.07), s12, pred), pred)
a_nd = [q for q in nd if q["solutions"][1] == "acsf"]; a_wd = [q for q in wd if q["solutions"][1] == "acsf"]
check("measured start-end drift widens the collapse band",
      not any(q["covered"] for q in a_nd) and all(q["covered"] for q in a_wd)
      and abs(a_wd[0]["drift_rel"][1] - 0.12) < 1e-9,
      f"aCSF +7%: no drift {sum(q['covered'] for q in a_nd)}/16 inside (band {a_nd[0]['band'][1]-1:+.3f}); "
      f"12% drift {sum(q['covered'] for q in a_wd)}/16 (band {a_wd[0]['band'][1]-1:+.3f})")

# 5
avg = average_repeats(r, ss, pred)
check("Rule 1 per solution: repeats are never averaged across solutions",
      len(avg) == 3 * 2 * len(rows) and all(a["n_repeats"] == 1 for a in avg),
      f"{len(r)} readings -> {len(avg)} averaged readings (3 solutions x 2 conditions x {len(rows)} positions)")

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
