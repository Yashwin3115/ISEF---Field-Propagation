"""Charts of the whole-neuron run, board v5 style, drawn at board size (96 px/in,
labels 16 pt or larger). Reads results/runs/aim3_neuron3d only.
    python figures/board/make_neuron3d_charts.py OUTDIR
C3_parts_vs_published.png   voltage needed under each part, next to published measurements
C4_electrode_map.png        voltage needed from every electrode around the cell
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent.parent
RUN = ROOT / "results" / "runs" / "aim3_neuron3d"
OUT = Path(sys.argv[1])
P, O, G, INK, MUT = "#6D3FC4", "#D9661F", "#7A808C", "#111111", "#4B5563"
PT = 0.75
plt.rcParams.update({"font.family": "Inter", "font.size": 22 * PT, "axes.titlesize": 25 * PT, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 22 * PT, "xtick.labelsize": 22 * PT, "ytick.labelsize": 22 * PT,
    "legend.fontsize": 22 * PT, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9CA3AF", "axes.labelcolor": INK, "text.color": INK, "axes.titlepad": 12})
S = {r["name"]: r for r in json.loads((RUN / "sites.json").read_text())}


def parts():
    f, a = plt.subplots(figsize=(820 / 96, 540 / 96), layout="constrained")
    ax_t = [v["threshold_mV"] for k, v in S.items() if k.startswith("axon, ")]
    rows = [("start of axon", S["axon initial segment"]["threshold_mV"]), ("rest of axon", float(np.mean(ax_t))),
            ("cell body", S["soma"]["threshold_mV"]), ("dendrites", None)]
    # spread when soma and dendrites get 10 to 40 times more sodium channels (checks.json)
    C = json.loads((RUN / "checks.json").read_text()) + json.loads((RUN / "checks_sodium.json").read_text())
    for i, key in enumerate(("axon initial segment", "axon, 200", "soma", "dendrite, 60")):
        t = [r["threshold_mV"] for r in C if "dendrite sodium" in r["name"] and r["name"].split("| ")[1].startswith(key)]
        t = [3000 if not np.isfinite(q) else q for q in t] + [rows[i][1] or 3000]
        print(key, min(t), max(t))
        if max(t) / min(t) > 1.2:
            a.plot([min(t), max(t)], [-i + .13] * 2, color="#D9CCF3", lw=11, solid_capstyle="butt", zorder=1)
    for i, (n, v) in enumerate(rows):
        y = -i
        if v:
            a.plot(v, y + .13, "o", ms=14, color=P, zorder=3)
            a.text(v * 1.16 if v < 1000 else 4300, y + (.13 if v < 1000 else .45), f"{v:,.0f}" if v < 1000 else "about 1.9 V", va="center", ha="left" if v < 1000 else "right", weight="bold", color=P)
        else:
            a.annotate("", (4300, y + .13), (3000, y + .13), arrowprops=dict(arrowstyle="-|>", color=P, lw=2.6))
            a.text(4300, y + .42, "none up to 3 V", va="center", ha="right", weight="bold", color=P)
    a.plot([40, 90], [-.2, -.2], color=O, lw=11, solid_capstyle="butt")
    a.annotate("", (1000, -2.2), (400, -2.2), arrowprops=dict(arrowstyle="-|>,head_width=.45,head_length=.7", color=O, lw=8, shrinkA=0))
    a.plot([], [], "o", ms=12, color=P, label="our simulation")
    a.plot([], [], color="#D9CCF3", lw=9, label="more sodium in body, dendrites")
    a.plot([], [], color=O, lw=9, label="measured in real neurons*")
    a.legend(loc="lower left", bbox_to_anchor=(-.01, -.01))
    a.set_xscale("log"); a.set_xlim(30, 4800); a.set_ylim(-5.0, .6)
    a.set_xticks([40, 100, 400, 1000, 3000], ["40", "100", "400", "1,000", "3,000"]); a.xaxis.set_minor_locator(plt.NullLocator())
    a.set_yticks([0, -1, -2, -3], [r[0] for r in rows]); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
    a.set_xlabel("pulse needed to fire the cell (mV)")
    a.set_title("The start of the axon fires most easily")
    f.savefig(OUT / "C3_parts_vs_published.png", dpi=192, facecolor="white"); plt.close(f)


def emap():
    M = json.loads((RUN / "map.json").read_text())
    D = np.load(RUN / "movie_ais.npz")
    pos, r, kind, E = D["pos"], D["r"], D["kind"], D["edges"]
    f = plt.figure(figsize=(860 / 96, 600 / 96))
    a = f.add_axes([.012, .015, .60, .90])
    cm = LinearSegmentedColormap.from_list("p", ["#4B0B83", "#7C4BD0", "#B79BE8", "#EDE6FA"])
    nm = LogNorm(80, 3000)
    xy = np.array([m["pad_um"] for m in M]); th = np.array([m["threshold_mV"] for m in M])
    for (x, y), t in zip(xy, th):
        a.add_patch(Rectangle((x - 7.6, y - 7.6), 15.2, 15.2, facecolor=cm(nm(t)) if np.isfinite(t) else "white",
                              edgecolor="#D5D8DE", linewidth=.6, zorder=1))
    e = E[~np.isin(E, np.flatnonzero(kind == 1)).any(1)]
    k = np.where(np.isin(kind[e], (3,)).any(1), 3, np.where((kind[e] == 5).any(1), 5, 2))
    for q, c, w in ((3, "#2A9D8F", 1.7), (2, "#111111", 1.5), (5, "#FF5A3C", 5)):
        a.add_collection(LineCollection(pos[e[k == q]][:, :, :2], colors="white", linewidths=w + 1.6, zorder=2, capstyle="round"))
    for q, c, w in ((3, "#2A9D8F", 1.7), (2, "#111111", 1.5), (5, "#FF5A3C", 5)):
        a.add_collection(LineCollection(pos[e[k == q]][:, :, :2], colors=c, linewidths=w, zorder=3, capstyle="round"))
    a.add_patch(plt.Circle((0, 0), 8, color="#2A9D8F", zorder=4))
    a.set_xlim(xy[:, 0].min() - 9, xy[:, 0].max() + 9); a.set_ylim(xy[:, 1].min() - 9, xy[:, 1].max() + 9)
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.plot([], [], color="#FF5A3C", lw=5, label="start of axon"); a.plot([], [], color="#111111", lw=2, label="axon")
    a.plot([], [], color="#2A9D8F", lw=3, label="cell body, dendrites")
    a.add_patch(Rectangle((9e3, 9e3), 1, 1, facecolor="white", edgecolor="#9CA3AF", label="no spike up to 3 V"))
    h, l = a.get_legend_handles_labels()
    f.legend(h, l, loc="lower left", bbox_to_anchor=(.625, .02), handlelength=1.2)
    cx = f.add_axes([.65, .45, .03, .465])
    cb = f.colorbar(plt.cm.ScalarMappable(norm=nm, cmap=cm), cax=cx, ticks=[100, 300, 1000, 3000])
    cx.set_yticklabels(["100 mV", "300 mV", "1,000 mV", "3,000 mV"]); cx.minorticks_off(); cb.outline.set_visible(False)
    a.set_anchor("SW")
    a.set_title("Voltage needed from each electrode")
    f.savefig(OUT / "C4_electrode_map.png", dpi=192, facecolor="white"); plt.close(f)


parts()
if (RUN / "map.json").exists():
    emap()
