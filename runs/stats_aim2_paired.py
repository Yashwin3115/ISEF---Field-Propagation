"""Judge feedback (Dec 14, 2026): a paired statistical test for the Aim 2
accuracy difference (physics template vs blanking and the other arms).

The Dec 5 S1 run (runs/aim2_budget.py) reported F1 pooled over all 20 test
pulses, so it could not give a test. This script rebuilds EXACTLY the same
S1 setting (same code, seeds, split, calibration draw and frozen ranks: it
runs the setup part of runs/aim2_budget.py unchanged) at noise 5 uV
(SNR ~25), scores every test pulse separately, and runs paired tests on
the 20 per-pulse F1 values.

Check first: the pooled F1 of every arm must equal the committed
results/runs/aim2_budget/full_results.json S1 value at SNR 25.4; the script
stops if any differs by more than 1e-9.

SIMULATED data (synthetic spikes and noise), as in Aim 2. Analysis added
after the Dec 10 fair, on judge request; it changes no earlier number.

    python runs/stats_aim2_paired.py
"""
import sys
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "runs" / "aim2_budget.py"
OUT = ROOT / "results" / "stats" / "aim2_paired"
NOISE_S1 = 5e-6
FROZEN = {"low-rank fixed": 2, "low-rank per-pulse": 2, "hybrid (physics + learned correction)": 0}
N_BOOT = 20000
ALPHA = 0.05

# ---- run the setup part of aim2_budget.py unchanged (everything before the main loop)
text = SRC.read_text()
cut = text.index("for HP, level in itertools.product(HP_LIST, LEVELS):")
argv0 = sys.argv
sys.argv = [str(SRC)]                    # full (not quick) settings
g = {"__file__": str(SRC), "__name__": "aim2_setup"}
exec(compile(text[:cut], str(SRC), "exec"), g)
sys.argv = argv0

np_ = np
T = g["split"]["test"]
cal = g["draws"][g["BUDGETS"][-1]][0]
committed = json.loads((ROOT / "results/runs/aim2_budget/full_results.json").read_text())
assert committed["S1_precision_recall_f1"]["settings"]["frozen_ranks"] == FROZEN, "frozen ranks differ from the committed run"
assert committed["S1_precision_recall_f1"]["settings"]["calibration_pulses"] == cal, "calibration draw differs"

fit_physics, hybrid_template = g["fit_physics"], g["hybrid_template"]
blank_interp, perpulse_project, physics_perpulse = g["blank_interp"], g["perpulse_project"], g["physics_perpulse"]
t_samp, t_fine, T0, SUB, PHASE, WIN, C_GRID = (g[k] for k in ("t_samp", "t_fine", "T0", "SUB", "PHASE", "WIN", "C_GRID"))
Zp, Rp, S1_HP, POST, n = g["Zp"], g["Rp"], g["S1_HP"], g["POST"], g["n"]
score, S1_K = g["score"], g["S1_K"]

d1, _ = g["make_data"](S1_HP, "none", ids=sorted(set(cal) | set(T)), noise=NOISE_S1)
Ys = np.array([d1[p][0] for p in cal]); Us = np.array([d1[p][1] for p in cal])
cnt = Us.sum(0); U_all = cnt > 0
M = np.where(U_all, (Ys * Us).sum(0) / np.maximum(cnt, 1), 0.0)
Uf, sf_, Vtf = np.linalg.svd(M, full_matrices=False)
rf, rp = FROZEN["low-rank fixed"], FROZEN["low-rank per-pulse"]
Mr = (Uf[:, :rf] * sf_[:rf]) @ Vtf[:rf]; Ur = Uf[:, :rp]
pmodel, *_ = fit_physics(M, U_all, Zp, Rp, C_GRID, t_fine - T0, -T0, SUB, PHASE, window=WIN,
                         offset=True, hp_hz=S1_HP, refine=True)
HYB = "hybrid (physics + learned correction)"
hmodel, _ = hybrid_template(M, U_all, pmodel, FROZEN[HYB], WIN)
blank = (t_samp >= 0) & (t_samp < 1e-3)
arms = {"no correction": lambda y, p: y,
        "blanking 1 ms + interpolation": lambda y, p: blank_interp(y, t_samp, 0, 1e-3)[0],
        "per-channel average": lambda y, p: y - M,
        "low-rank fixed": lambda y, p: y - Mr,
        "low-rank per-pulse": lambda y, p: y - perpulse_project(y, d1[p][1], Ur),
        "physics fixed": lambda y, p: y - pmodel,
        "physics per-pulse": lambda y, p: y - physics_perpulse(y, d1[p][1], Zp, Rp, S1_HP)[0],
        HYB: lambda y, p: y - hmodel}


def counts(c, u, s_, tr, ui, k=S1_K):
    """Same counting as s1_scores in aim2_budget.py, for one pulse."""
    f, fps = score(c, u, s_, k, tr)
    tm = np.array([x[3] for x in tr]); smp = np.array([min(max(x[1], 0), n - 1) for x in tr], int)
    sat = ~ui[np.array([x[0] for x in tr], int), smp] if len(tr) else np.zeros(0, bool)
    m = (tm >= 0) & (tm < 3e-3) & ~sat
    return int(f[m].sum()), (int(POST[fps].sum()) if len(fps) else 0), int(m.sum())


def prf(tp, fp, nt):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / nt if nt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


per = {}
for nm, fn in arms.items():
    rows = []
    for p in T:
        u = d1[p][1] & ~blank[None, :] if nm.startswith("blanking") else d1[p][1]
        rows.append(counts(fn(d1[p][0], p), u, d1[p][2], d1[p][3], d1[p][1]))
    per[nm] = np.array(rows)            # (20, 3): tp, fp, n_true

# ---- reproducibility check against the committed pooled S1 values
ref = committed["S1_precision_recall_f1"]["by_snr"]["25.4"]["methods"]
for nm, a in per.items():
    pooled = prf(*a.sum(0))[2]
    assert abs(pooled - ref[nm]["f1"]) < 1e-9, f"{nm}: pooled F1 {pooled} != committed {ref[nm]['f1']}"
print("pooled F1 of every arm equals the committed Dec 5 S1 values (SNR 25.4)")

f1 = {nm: np.array([prf(*r)[2] for r in a]) for nm, a in per.items()}


def paired(a, b, label_a, label_b, seed=0):
    """a, b: per-pulse F1 (same 20 pulses). Matched-pairs t-test (one-sided,
    H_a: mean(a - b) > 0), Wilcoxon signed-rank (one-sided), Shapiro-Wilk on
    the differences, 95% t-interval and bootstrap percentile CI of the mean
    difference, Cohen's d_z, and how many pulses a wins."""
    d = a - b
    t = stats.ttest_rel(a, b, alternative="greater")
    w = stats.wilcoxon(a, b, alternative="greater") if np.any(d != 0) else None
    sw = stats.shapiro(d) if np.ptp(d) > 0 else None
    se = d.std(ddof=1) / np.sqrt(len(d))
    tcrit = stats.t.ppf(0.975, len(d) - 1)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return {"A": label_a, "B": label_b, "n_pulses": int(len(d)),
            "mean_F1_A": float(a.mean()), "mean_F1_B": float(b.mean()),
            "mean_difference": float(d.mean()), "sd_difference": float(d.std(ddof=1)),
            "t": float(t.statistic), "df": int(len(d) - 1), "p_t_one_sided": float(t.pvalue),
            "t_CI95": [float(d.mean() - tcrit * se), float(d.mean() + tcrit * se)],
            "bootstrap_CI95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "wilcoxon_W": None if w is None else float(w.statistic),
            "p_wilcoxon_one_sided": None if w is None else float(w.pvalue),
            "shapiro_p_differences": None if sw is None else float(sw.pvalue),
            "cohens_dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else None,
            "A_better_on": int((d > 0).sum()), "ties": int((d == 0).sum()), "B_better_on": int((d < 0).sum())}


PHYS = "physics fixed"
comparisons = [paired(f1[PHYS], f1[o], PHYS, o) for o in arms if o not in (PHYS, HYB)]
n_tests = len(comparisons)
for c in comparisons:
    c["p_t_bonferroni"] = min(1.0, c["p_t_one_sided"] * n_tests)
    c["significant_at_0.05_bonferroni"] = bool(c["p_t_bonferroni"] < ALPHA)

OUT.mkdir(parents=True, exist_ok=True)
res = {"what": "Aim 2 S1 setting (noise 5 uV, SNR 25.4, HP 300 Hz, variability none, k = 5, budget 20), "
               "F1 per TEST pulse, paired tests. SIMULATED data.",
       "alpha": ALPHA, "alpha_set_before_running": True,
       "multiple_comparisons": f"Bonferroni over {n_tests} comparisons of physics fixed vs each other arm",
       "test_pulses": T, "reproduces_committed_pooled_F1": True,
       "per_pulse_F1": {nm: v.tolist() for nm, v in f1.items()},
       "per_pulse_counts_tp_fp_ntrue": {nm: a.tolist() for nm, a in per.items()},
       "comparisons": comparisons}
(OUT / "summary.json").write_text(json.dumps(res, indent=2))
for c in comparisons:
    print(f"{c['A']} vs {c['B']}: mean F1 {c['mean_F1_A']:.3f} vs {c['mean_F1_B']:.3f}, diff {c['mean_difference']:+.3f} "
          f"(95% CI {c['t_CI95'][0]:+.3f} to {c['t_CI95'][1]:+.3f}), t({c['df']}) = {c['t']:.2f}, "
          f"p = {c['p_t_one_sided']:.2g}, Wilcoxon p = {c['p_wilcoxon_one_sided']}, wins {c['A_better_on']}/{c['n_pulses']}")
