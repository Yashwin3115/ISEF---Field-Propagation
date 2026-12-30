"""Figure for runs/mena_falloff_causes.py.   python runs/mena_falloff_figure.py OUTDIR"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mena_falloff_causes import layer

o = Path(sys.argv[1]); z = np.load(o / "arrays.npz"); s = json.loads((o / "summary.json").read_text())
INK, SUB, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#c3c2b7", "xtick.color": SUB, "ytick.color": SUB, "axes.labelcolor": INK, "text.color": INK})
fig, ax = plt.subplots(1, 2, figsize=(14, 5.8), facecolor="white")
r, y = z["r"], z["low"]; n = y[r < 75].mean(); x = np.geomspace(60, 600, 200)
a = ax[0]; good = y > 4 * z["low_se"]
a.scatter(r[good], y[good] / n, s=34, color="#8a897f", edgecolor="white", lw=.8, zorder=3, label="Measured, one dot per pad")
a.scatter(r[~good], np.maximum(y[~good] / n, .0045), s=30, facecolor="none", edgecolor="#b5b4aa", lw=1, zorder=2, label="Measured, too close to noise to score")
a.plot(x, (1 / x) / np.mean(1 / r[r < 75]), color=ORANGE, lw=2.5, label="Our model (saline only)")
k = (1 / 17 - 1.5) / (1 / 17 + 1.5)
a.plot(x, layer(x, k, 200.) / layer(r[r < 75], k, 200.).mean(), color=BLUE, lw=2.5, label="With a 0.2 mm tissue layer, published resistivity")
a.set(xscale="log", yscale="log", xlabel="Distance from the stimulating pad (µm)", ylabel="Artifact size (nearest six pads = 1)", ylim=(.0012, 2))
a.set_xticks([60, 100, 200, 300, 600], ["60", "100", "200", "300", "600"]); a.minorticks_off(); a.set_yticks([.01, .03, .1, .3, 1], ["0.01", "0.03", "0.1", "0.3", "1"])
a.legend(frameon=False, loc="lower left", fontsize=11); a.set_title("The real artifact fades faster than saline alone predicts", loc="left", fontsize=13, weight="bold")
b = ax[1]; L = s["ring_ratio_by_level"]; I = np.array([float(v) for v in L]); R = np.array(list(L.values())); ok = I >= .4
for c, d, exp in ((0, "114 µm", 64.7 / 114), (1, "161 µm", 64.7 / 161), (2, "225 µm", 64.7 / 225)):
    b.plot(I[ok], R[ok, c], "-o", color=BLUE, ms=6, lw=2, mec="white"); b.plot([.4, 2.91], [exp, exp], color=ORANGE, lw=2, ls=(0, (5, 3)))
    b.text(2.98, R[-1, c], d, va="center", color=INK); b.text(2.98, exp, d, va="center", color=INK)
b.plot([], [], "-o", color=BLUE, label="Measured"); b.plot([], [], color=ORANGE, ls=(0, (5, 3)), label="Our model")
b.set(xlabel="Stimulus current (µA)", ylabel="Artifact size (nearest six pads = 1)", ylim=(0, .72), xlim=(.35, 3.4)); b.legend(frameon=False, loc="upper left", ncol=2, fontsize=11)
b.set_title("The falloff barely changes with current", loc="left", fontsize=13, weight="bold")
for q in ax: q.spines[["top", "right"]].set_visible(False); q.grid(color="#e1e0d9", lw=.7); q.set_axisbelow(True)
fig.text(.01, .012, "Real recordings, Mena et al. 2017 (public). Exploratory: this explanation was found after seeing the data. Left: 0.28 to 1.01 µA. Right: 0.4 µA and up.", fontsize=9.5, color=SUB)
fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(o / "falloff_causes.png", dpi=170)
