"""Figure for the sensory neuron prediction, from results/runs/drg_threshold/summary.json only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results/runs/drg_threshold/summary.json").read_text())
OUT = ROOT / "figures" / "runs" / "drg_threshold"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID, A, B = "#0b0b0b", "#52514e", "#e1e0d9", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4), facecolor="white")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)

S = np.array(R["settings_mV"])
for s in S:
    a.axhline(s, color=GRID, lw=1.2, zorder=0)
for key, c in (("nominal", A), ("cortical channels (old model), same axon", B)):
    n = R["nominal"][key]
    x, y = np.array(n["offsets_um"], float), np.array([np.nan if v is None else v for v in n["threshold_mV"][1]], float)
    a.plot(x, y, "-o", color=c, lw=2, ms=8, mec="white", mew=1.5)
a.axvspan(0, 25, color="#f0efec", zorder=-1)
a.text(12.5, 1040, "above the pad", ha="center", color=MUTED, fontsize=11)
a.text(0, 500, "Sensory neuron channels", fontsize=12); a.text(31.5, 150, "Cortical channels\n(old model)", fontsize=12, va="center")
a.set(xlim=(-1, 45), ylim=(0, 1120), yticks=[0, *S], xlabel="Sideways distance of the axon from the pad center (µm)",
      ylabel="Voltage setting needed to fire (mV)")
a.set_title("Sensory axons need about 3x more voltage", loc="left", fontsize=14, fontweight="bold")

F = R["first_setting_with_10pct"]
v = [100 * F[str(s)] / R["n_kept"] for s in S] + [100 * F["None"] / R["n_kept"]]
b.bar(range(6), v, width=0.62, color=[A] * 5 + ["#b5b3ab"])
for i, q in enumerate(v):
    b.text(i, q + 1, f"{q:.0f}%" if q >= 1 else "<1%", ha="center", fontsize=12)
b.set_xticks(range(6), [*map(str, S), "none"])
b.set(ylim=(0, 58), xlabel="Lowest lab setting that fires the axons (mV)", ylabel="Share of simulated cultures (%)")
b.yaxis.grid(True, color=GRID, lw=1)
b.set_title("Prediction: firing starts at 400 to 600 mV", loc="left", fontsize=14, fontweight="bold")
fig.text(0.01, 0.012, f"Simulation only, made before any stimulation recordings from the lab. Left: 0.5 µm axon, 3 µm above the plate.\nRight: {R['n_kept']} simulated "
         "cultures; \"fires\" = at least 10% of axons within 50 µm of the pad center.", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "drg_prediction.png", dpi=200)
