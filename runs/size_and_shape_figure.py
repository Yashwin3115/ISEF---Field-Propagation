"""python runs/size_and_shape_figure.py ARRAYS_DIR   (after mena_slopes.py and tissue_vs_power_tests.py low/high)"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mena_falloff_causes import layer
o = Path(sys.argv[1]); z = np.load(o / "slopes.npz"); A = json.loads((o / "sep_high.json").read_text())["A"]
D, y, se = z["D"], z["low"], z["low_se"]; u = (D > 1) & (D <= 600); far = D > 900; r, v = D[u], y[u] - y[far].mean(); g = v > 4 * se[u]; x = np.geomspace(60, 600, 200)
INK, SUB, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"; plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#c3c2b7", "xtick.color": SUB, "ytick.color": SUB, "text.color": INK})
fig, ax = plt.subplots(1, 2, figsize=(14, 5.8)); a = ax[0]; k = (1 / 17 - 1.5) / (1 / 17 + 1.5)
a.plot(x, 1e6 * 17 / (2 * np.pi) * layer(x, k, 200.), color=BLUE, lw=2.5, label="Formula with 0.2 mm tissue"); a.plot(x, 1e6 / (2 * np.pi * 1.5 * x), color=ORANGE, lw=2.5, label="Our formula (saline only)")
a.scatter(r[g], v[g], s=32, color="#8a897f", edgecolor="white", lw=.8, label="Measured, pads clearly above noise"); a.set(xscale="log", yscale="log", ylim=(1, 1e5), xlabel="Distance from the stimulating pad (µm)", ylabel="Artifact size (µV per µA)")
a.set_xticks([60, 100, 200, 300, 600], ["60", "100", "200", "300", "600"]); a.minorticks_off(); a.set_yticks([1, 10, 100, 1e3, 1e4, 1e5], ["1", "10", "100", "1,000", "10,000", "100,000"]); a.legend(frameon=False, loc="lower left", fontsize=11); a.set_title("Size: both formulas are far too big", loc="left", fontsize=13, weight="bold")
b = ax[1]; R = np.array(A["ring_um"]); m = np.sqrt(R[1:] * R[:-1]); p = np.array(A["measured"]); c = np.array(A["ci"])
b.errorbar(m, p, [p - c[:, 0], c[:, 1] - p], fmt="o", color="#6f6e66", ms=8, capsize=4, lw=1.8, label="Measured, 95% interval", zorder=3); b.plot(m, A["tissue fitted"]["power"], color=BLUE, lw=2.5, label="Fitted layer"); b.plot(m, A["tissue published"]["power"], color=BLUE, lw=2, ls=(0, (5, 3)), label="Tissue, published value, 0.2 mm"); b.plot(m, A["1/r^2"]["power"], color=ORANGE, lw=2.5, label="1/r²")
b.set(xlabel="Distance from the stimulating pad (µm)", ylabel="How steeply it fades (local power)", ylim=(0, 10.5)); b.legend(frameon=False, loc="upper left", fontsize=11); b.set_title("Shape: the real falloff gets steeper farther out", loc="left", fontsize=13, weight="bold")
for q in ax: q.spines[["top", "right"]].set_visible(False); q.grid(color="#e1e0d9", lw=.7); q.set_axisbelow(True)
fig.text(.01, .012, "Real recordings, Mena et al. 2017 (public), already seen. The average of pads beyond 900 µm is subtracted from the data and, on the right, from every curve. Left: 0.28 to 1.01 µA. Right: 1.1 to 2.9 µA.", fontsize=9.5, color=SUB)
fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(o / "size_and_shape.png", dpi=170)
