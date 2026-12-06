"""Board figures T1, D1, C1-C4 from committed results (C2 reads the downloaded,
gitignored Mena Data.mat; Mena is unblinded after tag mena-prediction-v1.1).

Run: .venv/bin/python figures/board/make_board_extras.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Ellipse, Arc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_board_figures import BLUE, GREY, RED, LIGHT, RES, ROOT, title, save, load  # noqa: E402  (also sets rcParams)

DARK = "#1b3f80"


# C1 -------------------------------------------------------------------------
def c1():
    S = load("runs/aim2_budget/summary.json")["S1_precision_recall_f1"]["by_snr"]
    keys = sorted(S, key=float)
    snr = np.array([float(k) for k in keys])
    show = [("physics fixed", "physics template (ours)", BLUE, 3.0, "o"),
            ("low-rank fixed", "learned low-rank", DARK, 1.8, "s"),
            ("blanking 1 ms + interpolation", "blanking 1 ms", GREY, 1.8, "^"),
            ("per-channel average", "per-channel average", "#8a8a8a", 1.6, "v"),
            ("SALPA (original implementation)", "SALPA", RED, 1.8, "D"),
            ("no correction", "no correction", "#bbbbbb", 1.4, "x")]
    fig, a = plt.subplots(figsize=(6, 4.2))
    for k, lab, c, lw, mk in show:
        a.semilogx(snr, [S[s]["methods"][k]["f1"] for s in keys], marker=mk, color=c, lw=lw, ms=7, label=lab)
    a.axvline(25.4, color=GREY, lw=0.8, ls=":")
    a.annotate("SNR 25: physics 0.90\nSALPA 0.33", xy=(25.4, 0.90), xytext=(5.5, 0.93), fontsize=11,
               color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE))
    a.set_xlabel("signal-to-noise ratio of spikes")
    a.set_ylabel("spike detection F1")
    a.set_ylim(0, 1.05)
    from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
    a.xaxis.set_major_locator(FixedLocator([3, 5, 10, 25, 50]))
    a.xaxis.set_major_formatter(FixedFormatter(["3", "5", "10", "25", "50"]))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.legend(frameon=False, fontsize=11, loc="upper left", bbox_to_anchor=(1.01, 0.95))
    title(fig, "Physics template removes the artifact best",
          "SIMULATED recordings with planted spikes, same detection threshold for every method "
          "(F1 = balance of hits and false alarms; 1 = perfect).")
    save(fig, "C1_aim2_artifact_removal_F1.png")


# C2 -------------------------------------------------------------------------
def c2():
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from mena import prediction, neighbours, RULE
    from scipy.io import loadmat
    p = os.path.join(ROOT, "data", "mena_data", "Data.mat")
    d = loadmat(p, variable_names=["Art", "stimElecs"])
    art = np.asarray(d["Art"], float)
    P = prediction()
    xy, i = P["xy_m"], P["stim_index"]
    nb = neighbours(xy, i)
    j = art.shape[0] - 1
    A = np.abs(art[j])
    t = int(np.argmax(A[nb].mean(0)))
    m = A[:, t] / np.mean(A[nb, t])
    dist = P["distance_m"] * 1e6
    keep = (dist > 1e-3) & (dist <= RULE["P1_radius_um"]) & (P["nominal"] >= RULE["P1_min_predicted"])
    o = np.argsort(dist)
    o = o[keep[o]]
    C = load("mena_comparison/mena-prediction-v1.1/comparison.json")["P1"]["per_amplitude"][j]
    fig, a = plt.subplots(figsize=(6, 4.2))
    a.fill_between(dist[o], P["band_lo"][o], P["band_hi"][o], color=LIGHT, alpha=0.5, lw=0, label="predicted band")
    a.plot(dist[o], P["nominal"][o], color=BLUE, lw=2.2, label="our prediction (~1/r)")
    a.scatter(dist[keep], np.maximum(m[keep], 1e-3), s=22, color=RED, edgecolor="white", lw=0.4,
              label="measured (Mena et al.)", zorder=3)
    a.set_yscale("log")
    a.set_ylim(1e-3, 3)
    a.set_xlabel("distance from stimulating electrode (µm)")
    a.set_ylabel("artifact / nearest 6")
    a.legend(frameon=False, fontsize=11, loc="lower left")
    a.text(330, 1.0, f"this amplitude: {100 * C['in_band_fraction']:.0f}% in band\nrank corr.: {C['spearman']:.2f}",
           fontsize=12, color=GREY)
    title(fig, "Blind test on real recordings: falloff much steeper",
          f"Pre-registered (tag mena-prediction-v1.1), highest stimulus amplitude shown. FAIL: "
          f"3.9% in band overall; the order of electrodes is partly right.")
    save(fig, "C2_mena_predicted_vs_measured.png")


# C3 -------------------------------------------------------------------------
def c3():
    M = load("runs/magnetic_signature/magnetic_signature.json")
    row = [r for r in M["follow_up_time_and_feed"]["rows"] if r["rho_um"] == 20.0 and r["depth_um"] == 10.0][0]
    pk = row["during_pulse_peak"]
    labels = ["electrode\n(voltage)", "magnetic\n(vertical feed)", "magnetic\n(horizontal feed)"]
    vals = [pk["electric_ratio"], pk["magnetic_ratio_vertical feed"], pk["magnetic_ratio_horizontal feed"]]
    fig, a = plt.subplots(figsize=(6, 4.2))
    bars = a.bar(labels, vals, color=[BLUE, RED, "#e58a84"], width=0.62)
    for b, v in zip(bars, vals):
        a.text(b.get_x() + b.get_width() / 2, v + 80, f"{v:,.0f}×", ha="center", fontsize=14, fontweight="bold")
    a.set_ylabel("artifact ÷ axon signal")
    a.set_ylim(0, max(vals) * 1.18)
    a.text(1.55, 3800, "lower = better", fontsize=11, color=GREY)
    title(fig, "Magnetic artifact is NOT smaller (H4 not supported)",
          "SIMULATED at 20 µm from the pad, axon 10 µm deep. The feed wire's field (Ampère, 93 nT) "
          "dwarfs the axon's ~21 pT.")
    save(fig, "C3_magnetic_vs_electric_artifact.png")


# C4 -------------------------------------------------------------------------
def c4():
    N = load("runs/nv_feasibility/nv_feasibility.json")
    B = [b for b in N["B_baseline"] if b["sensor"] == "point" and b["axon"] == "tangential" and b["rho_um"] == 20.0][0]["channels"]
    r = [x for x in N["A_robustness"] if x["z0_um"] == 1.0 and x["d_um"] == 10.0 and x["sensor"] == "point"
         and x["axon"] == "tangential" and x["rho_um"] == 20.0 and x["feed"] == "horizontal"][0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 4.2), gridspec_kw=dict(wspace=0.55))
    lab = ["elec-\ntrode", "|B|", "NV\n1°", "NV\ncal."]
    val = [B["electric (monopolar)"]["ratio"], B["|B|"]["ratio"], B["direction 1 deg"]["ratio"], B["direction calibrated"]["ratio"]]
    bars = a.bar(lab, val, color=[BLUE, RED, "#6f95d6", DARK])
    a.set_yscale("log"); a.set_ylim(1, 8000)
    for bb, v in zip(bars, val):
        a.text(bb.get_x() + bb.get_width() / 2, v * 1.25, f"{v:,.0f}" if v > 10 else f"{v:.1f}", ha="center", fontsize=11)
    a.set_ylabel("artifact ÷ axon signal")
    a.set_title("artifact: NV direction wins", fontsize=13)
    a.tick_params(axis="x", labelsize=11)
    tl = ["elec-\ntrode", "NV\n15 pT", "NV\n1 pT", "NV\n0.3 pT"]
    tv = [r["electric_trials_snr5"], r["magnitude_trials_snr5"], r["magnitude_trials_snr5_better_eta"]["1.0"],
          r["magnitude_trials_snr5_better_eta"]["0.3"]]
    bars = b.bar(tl, tv, color=[BLUE, RED, "#e58a84", "#f2b8b4"])
    b.set_yscale("log"); b.set_ylim(1, 2e6)
    for bb, v in zip(bars, tv):
        b.text(bb.get_x() + bb.get_width() / 2, v * 1.3, f"{v:,.0f}", ha="center", fontsize=11)
    b.set_ylabel("stimuli to see 1 spike")
    b.set_title("noise: NV needs far more", fontsize=13)
    b.tick_params(axis="x", labelsize=11)
    title(fig, "Quantum (NV) sensing: cleaner, but far too noisy today",
          "SIMULATED, sensor 20 µm from the pad, 10 µm axon 1 µm away. 15 pT/√Hz is today's sensor "
          "(Barry 2016); 215,429 stimuli ≈ 6 h at 10 Hz.")
    save(fig, "C4_nv_feasibility.png")


# T1 -------------------------------------------------------------------------
def t1():
    rows = [("H1 voltage", "Point source within ~1% near the pad,\n33% off far away; 2h/π law confirmed", "Supported (sim.)"),
            ("H1 real data", "Blind test on Mena recordings:\n3.9% in band, falloff much steeper", "Not supported"),
            ("H2 artifact\nremoval", "Physics F1 0.90 vs SALPA 0.33;\nrecovers spikes from 0.25 ms", "Supported (sim.)"),
            ("H3 which\naxons fire", "Same axons (overlap 0.87–1.00);\ndose off ~4.1× over the pad", "Supported (sim.)"),
            ("H3 shortcut", "Activating function alone:\nonly 8 of 79 within ±20%", "Shortcut fails"),
            ("H4 magnetic", "Magnetic 4,521× vs electric 1,084×;\nNV ≈3.4× but ~215,000 stimuli", "Not supported")]
    fig, a = plt.subplots(figsize=(8.4, 4.8))
    a.axis("off")
    col_x = [0.0, 0.25, 0.71]
    col_w = [0.25, 0.46, 0.29]
    hh, rh = 0.11, 0.145
    y = 1.0
    for x, w, h in zip(col_x, col_w, ["Hypothesis", "Result", "Verdict"]):
        a.add_patch(Rectangle((x, y - hh), w, hh, color=GREY, transform=a.transAxes, clip_on=False))
        a.text(x + 0.015, y - hh / 2, h, color="white", fontsize=14, fontweight="bold", va="center", transform=a.transAxes)
    a.plot([0, 1], [y - hh, y - hh], color=BLUE, lw=3, transform=a.transAxes, clip_on=False)
    y -= hh
    for k, (h1, res, ver) in enumerate(rows):
        bg = "#f1f2f4" if k % 2 == 0 else "white"
        a.add_patch(Rectangle((0, y - rh), 1, rh, color=bg, transform=a.transAxes, clip_on=False))
        good = ver.startswith("Supported")
        vc = BLUE if good else RED
        a.text(col_x[0] + 0.015, y - rh / 2, h1, fontsize=11.5, fontweight="bold", va="center", transform=a.transAxes)
        a.text(col_x[1] + 0.015, y - rh / 2, res, fontsize=10.5, va="center", transform=a.transAxes)
        a.text(col_x[2] + 0.015, y - rh / 2, ("✓ " if good else "✗ ") + ver, fontsize=11.5, color=vc,
               fontweight="bold", va="center", transform=a.transAxes)
        y -= rh
    fig.text(0.125, 0.9, "Results at a glance", fontsize=20, fontweight="bold", va="bottom")
    save(fig, "T1_results_summary_table.png")


# D1 -------------------------------------------------------------------------
def d1():
    fig, a = plt.subplots(figsize=(6.6, 4.4))
    a.set_xlim(0, 10); a.set_ylim(0, 6.2); a.axis("off")
    a.add_patch(Rectangle((0.2, 0.4), 9.6, 0.7, color="#c9ccd1"))
    a.text(9.7, 0.75, "chip (insulator)", ha="right", va="center", fontsize=11, color="#333")
    a.add_patch(Rectangle((0.2, 1.1), 9.6, 3.9, color="#eaf2fb"))
    a.add_patch(Rectangle((0.2, 5.0), 9.6, 0.3, color=BLUE))
    a.text(5, 5.55, "return electrode (grounded plate)", ha="center", fontsize=11, color=BLUE)
    a.text(0.4, 4.6, "saline / culture medium", fontsize=11, color="#333")
    xs = np.arange(0.7, 9.7, 0.6)
    for x in xs:
        a.add_patch(Rectangle((x - 0.12, 1.02), 0.24, 0.1, color=GREY))
    sx = xs[7]
    a.add_patch(Rectangle((sx - 0.14, 1.0), 0.28, 0.14, color=RED, zorder=3))
    a.text(sx, 0.18, "stimulating electrode", ha="center", fontsize=11, color=RED)
    for ang in np.linspace(20, 160, 7):
        t = np.radians(ang)
        a.add_patch(FancyArrowPatch((sx + 0.15 * np.cos(t), 1.15 + 0.15 * np.sin(t)),
                                    (sx + 1.5 * np.cos(t), 1.15 + 1.5 * np.sin(t)),
                                    arrowstyle="-|>", mutation_scale=12, color=RED, lw=1.2))
    for r, al in ((1.0, 0.35), (2.0, 0.22), (3.2, 0.12)):
        a.add_patch(Arc((sx, 1.12), 2 * r, 2 * r, theta1=0, theta2=180, ec=RED, lw=1.2, alpha=al * 2, ls="--"))
    a.plot([1.0, 9.0], [1.6, 1.6], color="#7d3c98", lw=4, solid_capstyle="round")
    a.add_patch(Ellipse((1.0, 1.75), 0.7, 0.55, color="#7d3c98"))
    a.text(1.0, 2.25, "neuron + axon", fontsize=11, color="#7d3c98")
    for x in (2.5, 3.1, 7.6, 8.2):
        a.text(x, 1.22, "!", fontsize=13, fontweight="bold", color=RED, ha="center")
    a.text(6.0, 3.75, "the pulse spreads through the\nfluid and swamps the nearby\nrecording electrodes = artifact",
           fontsize=10.5, color=RED)
    a.text(0.4, 3.4, "26,400 electrodes,\n17.5 µm apart\n(MaxWell MaxOne)", fontsize=11, color=GREY)
    fig.text(0.02, 0.98, "The problem: the stimulus artifact", fontsize=20, fontweight="bold", va="bottom")
    fig.text(0.02, 0.93, "Schematic, not to scale.", fontsize=12.5, color=GREY, va="bottom")
    save(fig, "D1_array_and_artifact_schematic.png")


if __name__ == "__main__":
    for f in (t1, d1, c1, c2, c3, c4):
        f()
