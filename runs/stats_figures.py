"""Board figures for the judge-requested statistics (Dec 2026). Reads only
results/stats/* (run stats_mena.py, stats_aim2_paired.py and
stats_solver_aim3.py first). Color, white background, board purple.

    python runs/stats_figures.py
"""
import json
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "stats"
OUT = ROOT / "figures" / "board" / "stats"
PURPLE, LILAC, BLUE, RED, GREY, GREEN, ORANGE = "#4B0B83", "#8E5CC9", "#2563EB", "#DC2626", "#6B7280", "#059669", "#D97706"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.family": "DejaVu Sans"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def head(fig, title, sub):
    fig.suptitle(title, x=0.02, ha="left", fontsize=17, fontweight="bold", color=PURPLE, y=1.03)
    fig.text(0.02, 0.965, sub, ha="left", va="top", fontsize=10.5, color=GREY)


def mena_slope():
    S = json.loads((RES / "mena/summary.json").read_text())
    A = np.load(RES / "mena/arrays.npz")
    J = list(A["J"]); hj = J.index(S["5_loglog_slope"]["headline_amplitude_index"])
    r, y, model = A["r_um"], A["measured"][hj], A["model"]
    s = S["5_loglog_slope"]["per_amplitude"][hj]
    bci = S["5_loglog_slope"]["bootstrap_slope_CI95_per_amplitude"][hj]
    amp = S["amplitudes_uA"][hj]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ok = y > 0
    ax.loglog(r[ok], y[ok], "o", color=LILAC, ms=6, alpha=0.85, mec="white", mew=0.5, label="measured (public retina data)")
    rr = np.geomspace(r.min(), r.max(), 100)
    ax.loglog(rr, 10 ** s["intercept"] * rr ** s["slope"], color=RED, lw=2.6,
              label=f"best-fit line: slope {s['slope']:.2f}")
    o = np.argsort(r)
    ax.loglog(r[o], model[o], color=PURPLE, lw=2.6, ls="--", label=f"our model's prediction: slope {S['5_loglog_slope']['model_slope']:.2f}")
    ax.set_xlabel("distance from stimulating electrode (µm)")
    ax.set_xticks([60, 100, 200, 300, 600]); ax.set_xticklabels(["60", "100", "200", "300", "600"]); ax.minorticks_off()
    ax.set_ylabel("artifact size\n(relative to nearest ring)")
    ax.legend(frameon=False, fontsize=11, loc="lower left")
    txt = (f"t-test for slope, H₀: slope = {S['5_loglog_slope']['model_slope']:.2f}\n"
           f"slope {s['slope']:.2f}, 95% CI {s['t_CI95'][0]:.2f} to {s['t_CI95'][1]:.2f}\n"
           f"(trial bootstrap CI {bci[0]:.2f} to {bci[1]:.2f})\n"
           f"t({int(s['df'])}) = {s['t_vs_model_slope']:.1f},  p < 0.001,  r² = {s['r2']:.2f}")
    ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.5", fc="#F4F1FA", ec=LILAC))
    head(fig, "The real artifact fades faster than our model predicts",
         f"Public retina recordings (Mena et al. 2017), {S['n_scored_electrodes']} electrodes, stimulus {amp:.1f} µA, mean of 51 trials. "
         f"Analysis done AFTER the blind test.\nMedian slope over all 28 stimulus levels "
         f"{S['5_loglog_slope']['median_slope']:.2f} (bootstrap 95% CI {S['5_loglog_slope']['median_slope_bootstrap_CI95'][0]:.2f} "
         f"to {S['5_loglog_slope']['median_slope_bootstrap_CI95'][1]:.2f}).")
    save(fig, "S1_mena_loglog_slope.png")


def mena_rho():
    S = json.loads((RES / "mena/summary.json").read_text())
    A = np.load(RES / "mena/arrays.npz")
    amps = np.array(S["amplitudes_uA"])
    rho, ci, ceil = A["rho_model"], A["rho_ci"], A["ceiling"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.fill_between(amps, ci[0], ci[1], color=LILAC, alpha=0.3, lw=0, label="95% bootstrap CI")
    ax.plot(amps, rho, "o-", color=PURPLE, lw=2.2, ms=5,
            label="our model (distance and 1/r: same ρ)")
    ax.plot(amps, ceil, "s-", color=GREEN, lw=1.8, ms=4, label="noise ceiling (split-half)")
    ax.axhline(0.8, color=RED, ls="--", lw=1.6); ax.text(amps.min(), 0.81, "pre-set bar 0.8", color=RED, ha="left", va="bottom", fontsize=11)
    ax.axhline(S["4_randomization"]["null_median_rho_95th"], color=GREY, ls=":", lw=1.6)
    ax.text(amps.max(), S["4_randomization"]["null_median_rho_95th"] - 0.02, "chance (95th percentile of 10,000 shuffles)",
            color=GREY, ha="right", va="top", fontsize=10.5)
    ax.set_xscale("log"); ax.set_xlabel("stimulus current (µA)")
    ax.set_xticks([0.2, 0.3, 0.5, 1, 2, 3]); ax.set_xticklabels(["0.2", "0.3", "0.5", "1", "2", "3"]); ax.minorticks_off(); ax.set_ylabel("Spearman ρ (predicted vs measured)")
    ax.set_ylim(-0.05, 1.02)
    ax.legend(frameon=True, framealpha=0.95, edgecolor="none", fontsize=10.5, loc="center right", bbox_to_anchor=(1.03, 0.25))
    b = S["2_bootstrap"]
    head(fig, "Ranking: far above chance, below what the data allow",
         f"Median ρ {b['median_rho']:.2f} (95% CI {b['median_rho_CI95'][0]:.2f} to {b['median_rho_CI95'][1]:.2f}); "
         f"noise ceiling {S['3_noise_ceiling']['median_over_amplitudes']:.2f}; randomization test p < 0.001 "
         f"(10,000 shuffles).\nThe gap to the ceiling is real model error, not noise. Public data; analysis done AFTER the blind test.")
    save(fig, "S2_mena_rho_ceiling.png")


def mena_fits():
    S = json.loads((RES / "mena/summary.json").read_text())
    m = S["6_curve_fits_log_space"]["median_R2"]
    car = S["7_ablation"]["EXPLORATORY: model + common-average reference"]["median_R2_log_no_fit"]
    rows = [("point source A/r\n(1 fitted number)", m["point source A/r"], BLUE),
            ("exponential\n(2 fitted numbers)", m["exponential A exp(-r/L)"], ORANGE),
            ("power law A·r⁻ⁿ\n(2 fitted numbers)", m["power law A r^-n"], RED),
            ("our model as locked\n(0 fitted numbers)", m["frozen model (no fitting)"], PURPLE),
            ("model + average\nreferencing (exploratory)", car, LILAC)]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, c) in zip(y, rows):
        ax.barh(yi, v, color=c, height=0.62)
        ax.text(v + (0.02 if v >= 0 else -0.02), yi, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=12)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=11)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(min(-1.3, min(r[1] for r in rows) - 0.3), 1.0)
    ax.set_xlabel("median R² over 28 stimulus levels (log scale fit)")
    n_med = np.median([c["power law A r^-n"]["n"] for c in S["6_curve_fits_log_space"]["per_amplitude"]])
    head(fig, "Which known curve fits the real falloff?",
         f"Best: power law with n ≈ {n_med:.1f} (point source has n = 1); best by AIC at "
         f"{S['6_curve_fits_log_space']['best_by_AIC_count']['power law A r^-n']} of 28 levels. R² below 0 = worse than a flat line.\n"
         "Average referencing is a post-hoc idea, not a new blind test. Public data; analysis done AFTER the blind test.")
    save(fig, "S3_mena_curve_fits.png")


def aim2_paired():
    S = json.loads((RES / "aim2_paired/summary.json").read_text())
    f = S["per_pulse_F1"]
    c = {x["B"]: x for x in S["comparisons"]}
    arms = [("blanking 1 ms + interpolation", "blanking", ORANGE),
            ("low-rank per-pulse", "data-only\n(low-rank)", BLUE),
            ("physics fixed", "our physics\ntemplate", PURPLE)]
    fig, ax = plt.subplots(figsize=(7, 5))
    X = np.arange(len(arms))
    vals = [np.array(f[a]) for a, _, _ in arms]
    for k in range(len(vals[0])):
        ax.plot(X, [v[k] for v in vals], color="#CBD5E1", lw=1, zorder=1)
    for x, v, (_, lab, col) in zip(X, vals, arms):
        ax.scatter(np.full(len(v), x), v, color=col, s=36, zorder=3, edgecolor="white", lw=0.5)
        ax.plot([x - 0.18, x + 0.18], [v.mean()] * 2, color="k", lw=2.4, zorder=4)
        ax.text(x + 0.22, v.mean(), f"{v.mean():.2f}", va="center", fontsize=12)
    ax.set_xticks(X); ax.set_xticklabels([a[1] for a in arms])
    ax.set_ylabel("F1 score per test pulse\n(1 = every spike found, no false ones)")
    ax.set_xlim(-0.5, 2.8)
    b, l = c["blanking 1 ms + interpolation"], c["low-rank per-pulse"]
    txt = (f"Matched-pairs t-test (20 pulses, one-sided)\n"
           f"physics − blanking: +{b['mean_difference']:.3f} (95% CI {b['t_CI95'][0]:+.3f} to {b['t_CI95'][1]:+.3f})\n"
           f"   t(19) = {b['t']:.1f}, p < 0.001, wins {b['A_better_on']}/20\n"
           f"physics − low-rank: +{l['mean_difference']:.3f} (95% CI {l['t_CI95'][0]:+.3f} to {l['t_CI95'][1]:+.3f})\n"
           f"   t(19) = {l['t']:.1f}, p < 0.001, wins {l['A_better_on']}/20\n"
           f"Wilcoxon signed-rank agrees (p < 0.001); Bonferroni-corrected.")
    ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=9.8, va="bottom",
            bbox=dict(boxstyle="round,pad=0.5", fc="#F4F1FA", ec=LILAC))
    ax.set_ylim(0.3, 1.0)
    head(fig, "Physics template beats blanking on every test pulse",
         "SIMULATED recordings (our Aim 2 test bench): 629 electrodes, 20 held-out test pulses, noise 5 µV, same detector for every method.\n"
         "Each gray line is one pulse cleaned three ways.")
    save(fig, "S4_aim2_paired_test.png")


def solver_r2():
    S = json.loads((RES / "solver_aim3/summary.json").read_text())
    S7 = json.loads((ROOT / "results/step7_x2.json").read_text())
    with open(ROOT / "results/runs/space_constant/profiles.csv") as fh:
        rows = list(csv.DictReader(fh))
    G = np.array([float(r["G_ohm_top_plate"]) for r in rows]); X = np.array([float(r["layer_exact_top_plate_ohm"]) for r in rows])
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.loglog(X / 1e3, G / 1e3, "o", color=PURPLE, ms=4.5, alpha=0.8,
              label="MaxOne fluid layer, 220 distances (R² > 0.9999)")
    ax.loglog(S7["phi_exact_mV"], S7["phi_axis_mV"], "s", color=ORANGE, ms=8,
              label=f"point source in a box, 7 distances (R² = {S['point_source']['R2_log']:.4f})")
    lo, hi = 1e-2, 2e1
    ax.loglog([lo, hi], [lo, hi], color=GREY, lw=1.2, ls="--", label="perfect agreement (y = x)")
    ax.set_xlabel("exact formula (mV, or mV per µA for the layer)"); ax.set_ylabel("our solver (same units)")
    ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    t = S["two_h_over_pi"]
    head(fig, "Solver vs exact formulas: R² > 0.999",
         f"Max error {100 * S['layer_top_plate']['max_rel_error']:.1f}% (layer) and {100 * S['point_source']['max_rel_error']:.1f}% (point source). "
         f"2h/π decay: exponential fit R² = {t['R2_exponential_fit']:.4f},\nfitted length within "
         f"{100 * abs(t['fitted_length_over_2h_pi'] / t['exact_series_same_window_over_2h_pi'] - 1):.1f}% of the exact series. SIMULATED.")
    save(fig, "S5_solver_vs_exact_r2.png")


if __name__ == "__main__":
    aim2_paired()
    solver_r2()
    if (RES / "mena/summary.json").exists():
        mena_slope(); mena_rho(); mena_fits()
