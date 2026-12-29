"""Figures for the matched-filter add-on. Reads results only.
    python runs/matched_filter_figures.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "board" / "matched_filter"; OUT.mkdir(parents=True, exist_ok=True)
P, O, G, INK = "#7C3AED", "#D97706", "#9CA3AF", "#1F2937"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left"})
R = ROOT / "results/stats/mena_matched_filter"
d = json.loads((R / "summary.json").read_text()); ex = np.load(R / "example_level.npz"); W = np.load(R / "heldout_waves.npz")
L = d["levels"]; t = np.arange(55) * .05
f, a = plt.subplots(1, 4, figsize=(20, 4.8), layout="constrained")
spk = ex["spk"]
def traces(ax, Y):
    ax.plot(t, Y[spk].T, color=P, lw=.7, alpha=.5); ax.plot(t, Y[~spk].T, color=O, lw=1, alpha=.8)
    ax.plot([], [], color=P, lw=2, label=f"spike ({spk.sum()} repeats)"); ax.plot([], [], color=O, lw=2, label=f"no spike ({(~spk).sum()} repeats)")
    ax.set(xlabel="time in recording (ms)", ylabel="voltage (recording units)", xlim=(0, 2)); ax.legend(frameon=False, fontsize=10)
traces(a[0], ex["raw"]); a[0].set_title("1. Raw, 51 repeats of one pulse")
traces(a[1], ex["raw"] - ex["art"]); a[1].set_title("2. After subtracting the artifact")
df, tp = W["22_diff"], W["22_tpl"]
a[2].plot(t, tp, color=G, lw=5, label="cell's known spike shape"); a[2].plot(t, df, color=P, lw=2, label="recovered spike")
a[2].set(xlabel="time in recording (ms)", ylabel="voltage (recording units)", xlim=(0, 2)); a[2].legend(frameon=False, fontsize=10)
a[2].set_title(f"3. Check on an unused electrode (r = {L[22]['heldout_r']:.2f})")
I = [r["I"] for r in L]
a[3].plot(I, [100 * r["p_authors"] for r in L], color=G, lw=6, label="Mena et al.'s own algorithm")
a[3].plot(I, [100 * r["p_final"] for r in L], "o-", color=P, lw=1.5, ms=6, label="ours")
a[3].set(xlabel="stimulus current (µA)", ylabel="repeats with a spike (%)", ylim=(-4, 104)); a[3].legend(frameon=False, fontsize=10, loc="upper left")
a[3].set_title("4. Firing vs current, one cell")
f.suptitle("Real retina recordings (Mena et al. 2017, public): one cell, exploratory", x=.005, ha="left", fontsize=15, fontweight="bold")
f.savefig(OUT / "F1_real_retina_spike_recovery.png", dpi=200, facecolor="white"); plt.close(f)

c = json.loads((ROOT / "results/runs/aim2_matched_filter/summary.json").read_text())["conditions"]
N = [5, 10, 20, 40]; f, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
for k, col, nm in (("C", P, "matched filter"), ("A", O, "threshold (used until now)")):
    y = [c[f"{n} uV"]["arms"][f"physics template | {k}"]["f1"] for n in N]
    ax.plot(range(4), y, "o-", color=col, lw=2, ms=8, label=nm)
    for i, v in enumerate(y): ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 9 if k == "C" else -18), textcoords="offset points", ha="center")
ax.set_xticks(range(4), [f"{n}" for n in N]); ax.set(ylim=(0, 1.1), xlabel="recording noise (µV)", ylabel="spike detection score (F1)")
ax.legend(frameon=False, loc="lower left"); ax.set_title("Simulated data: same artifact removal, two detectors")
f.savefig(OUT / "F2_simulated_detector_comparison.png", dpi=200, facecolor="white")
