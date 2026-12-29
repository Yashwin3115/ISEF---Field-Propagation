"""Board pictures of the whole-neuron run (reads results/runs/aim3_neuron3d only).

N2_whole_neuron.png          one moment, 3D: the real cell on the electrode grid
N3_whole_neuron_moments.png  four moments of the same pulse
Every node colour is the simulated membrane voltage. Drawn wider than life so
the thin parts can be seen (the cell is 750 um across, its axon under 1 um).
    python figures/board/make_neuron3d.py OUTDIR
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = Path(sys.argv[1])
D = np.load(ROOT / "results" / "runs" / "aim3_neuron3d" / "movie_ais.npz")
BG, INK, MUTE, GOLD = "#04060d", "#ffffff", "#aab3c5", "#ffcf5c"
VC = LinearSegmentedColormap.from_list("v", [(0, "#3b4fd8"), (0.5, "#2bb3a3"), (0.72, "#ffcf5c"), (1, "#ff3b30")])
VN = TwoSlopeNorm(vmin=-110, vcenter=-76, vmax=50)
plt.rcParams.update({"font.family": "Inter", "text.color": INK})
V, T, POS, R, KIND, E, PAD = (D[k] for k in ("V", "t_ms", "pos", "r", "kind", "edges", "pad"))
SOMA, AXON, DEND, AIS, JUNC = 1, 2, 3, 5, 0
PITCH = 17.5
T_ON = 0.1                     # the pulse begins 0.1 ms into the run; labels count from the pulse


def colours(t):
    v = V[int(np.argmin(np.abs(T - t)))].copy()
    # branch points carry no membrane: take the mean of their neighbours
    s, n = np.zeros(len(v)), np.zeros(len(v))
    for a, b in ((0, 1), (1, 0)):
        ok = KIND[E[:, b]] != JUNC
        np.add.at(s, E[ok, a], v[E[ok, b]]); np.add.at(n, E[ok, a], 1)
    j = (KIND == JUNC) & (n > 0)
    v[j] = s[j] / n[j]
    return v


def draw(ax, t, lw, win, only_active=False):
    """only_active: just the depolarised parts, for the glow layer."""
    v = colours(t)
    x0, x1, y0, y1 = win
    # electrode grid: outlines at the real pitch, stimulating pad in gold
    gx = PAD[0] + PITCH * np.arange(np.ceil((x0 - PAD[0]) / PITCH), (x1 - PAD[0]) / PITCH)
    gy = PAD[1] + PITCH * np.arange(np.ceil((y0 - PAD[1]) / PITCH), (y1 - PAD[1]) / PITCH)
    h = np.array([[-4.4, -6], [4.4, -6], [4.4, 6], [-4.4, 6]])
    quads = [np.column_stack([h + [a, b], np.zeros(4)]) for a in gx for b in gy]
    if not only_active:
        ax.add_collection3d(Poly3DCollection(quads, facecolor=(.45, .55, .85, .10), edgecolor=(.55, .65, .95, .28), linewidth=.35 * lw, zorder=1))
    # stimulus glow on the chip: solved voltage falls about as 1/r away from the pad
    for rad, al in () if only_active else ((95, .05), (65, .07), (42, .10), (25, .16), (14, .30)):
        th = np.linspace(0, 2 * np.pi, 60)
        ax.add_collection3d(Poly3DCollection([np.column_stack([PAD[0] + rad * np.cos(th), PAD[1] + rad * np.sin(th), 0 * th])],
                                             facecolor=(*matplotlib.colors.to_rgb("#ff9d3c"), al), edgecolor="none", zorder=2))
    ax.add_collection3d(Poly3DCollection([np.column_stack([h * 1.25 + PAD, np.full(4, .1)])], facecolor=GOLD, edgecolor="white", linewidth=1.2 * lw, zorder=3))
    hub = np.flatnonzero((KIND == JUNC) & (np.hypot(*POS[:, :2].T) < 1e-9))[0]
    keep = ~np.isin(E, np.flatnonzero(KIND == SOMA)).any(1)
    e = E[keep]
    inside = ((POS[e][:, :, 0] > x0) & (POS[e][:, :, 0] < x1) & (POS[e][:, :, 1] > y0) & (POS[e][:, :, 1] < y1)).all(1)
    e = e[inside]
    P3 = POS.copy(); P3[:, 2] = np.minimum(P3[:, 2], 8) * 1.0
    seg = P3[e]
    ve = v[e].mean(1)
    order = np.argsort(ve); e, seg, ve = e[order], seg[order], ve[order]      # hottest drawn last
    rad = R[e].min(1)
    c = VC(VN(ve))
    act = np.clip((ve + 60) / 90, 0, 1)
    if only_active:
        c = np.column_stack([c[:, :3], act])
    base = lw * (.55 + 1.9 * rad)
    ax.add_collection3d(Line3DCollection(seg, colors=c, linewidths=base, capstyle="round", zorder=5))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(0, 120)
    ax.set_box_aspect((x1 - x0, y1 - y0, 120), zoom=1.0)
    ax.set_axis_off(); ax.set_facecolor(BG)
    if only_active:
        return
    # soma: sphere of the real radius, coloured by its mean voltage
    vs = v[KIND == SOMA].mean()
    u, w = np.mgrid[0:2 * np.pi:40j, 0:np.pi:24j]
    rs = R[hub]
    n = np.stack([np.cos(u) * np.sin(w), np.sin(u) * np.sin(w), np.cos(w)])
    shade = .60 + .40 * np.clip((n * np.array([-.4, -.5, .77])[:, None, None]).sum(0), 0, 1)
    fc = np.empty(u.shape + (4,)); fc[..., :3] = np.array(VC(VN(vs))[:3]) * shade[..., None]; fc[..., 3] = 1
    ax.plot_surface(rs * n[0] * 1.25, rs * n[1] * 1.25, POS[hub, 2] + rs * n[2] * 1.25, facecolors=fc, linewidth=0, antialiased=False, shade=False, zorder=6)


def bar(fig, rect, fs):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=VN, cmap=VC), cax=cax, orientation="horizontal", ticks=[-110, -76, 0, 50])
    cb.ax.set_xticklabels(["−110", "rest", "0", "+50"], fontsize=fs, color=INK)
    cb.ax.set_title("membrane voltage (mV)", fontsize=fs, color=INK, pad=6)
    cb.outline.set_edgecolor(MUTE); cb.ax.tick_params(color=MUTE)


def put(ax, fig, p, txt, dxy, color, fs, ha="center"):
    from mpl_toolkits.mplot3d import proj3d
    x, y, _ = proj3d.proj_transform(*p, ax.get_proj())
    ax.annotate(txt, (x, y), xytext=dxy, textcoords="offset points", color=color, fontsize=fs, weight="bold", ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color=color, lw=1.4, shrinkB=3, alpha=.8), zorder=30)


VIEW = dict(elev=50, azim=-28)
WIN = (-330, 120, -330, 190)


def pixels(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def with_glow(fig, size, rect, t, lw):
    """Add a soft glow around the depolarised parts (blurred copy, screen blend)."""
    g = plt.figure(figsize=size, facecolor="black")
    ax = g.add_axes(rect, projection="3d", computed_zorder=False)
    draw(ax, t, lw * 1.8, WIN, only_active=True); ax.set_facecolor("black"); ax.view_init(**VIEW)
    a = Image.fromarray(pixels(g)); plt.close(g)
    top = pixels(fig).astype(np.uint16)
    small = a.resize((a.width // 4, a.height // 4), Image.BOX)
    for rad, gain in ((2, .5), (6, .9)):
        b = np.asarray(small.filter(ImageFilter.GaussianBlur(rad)).resize(a.size, Image.BICUBIC)).astype(np.uint16)
        b = np.minimum(b * gain, 255).astype(np.uint16)
        top = 255 - (255 - top) * (255 - b) // 255
    return Image.fromarray(top.astype(np.uint8))


def pick(kind, want):
    k = np.flatnonzero(KIND == kind)
    return POS[k[np.argmin(np.hypot(*(POS[k, :2] - want).T))]]


def hero():
    fig = plt.figure(figsize=(9.4, 5.71), facecolor=BG)
    rect = [-.27, -.345, 1.54, 1.90]
    ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
    draw(ax, .46, 1.7, WIN); ax.view_init(**VIEW); fig.canvas.draw()
    fig.text(.028, .928, "Which part of a neuron fires first?", fontsize=21, weight="bold")
    put(ax, fig, (*PAD, 1), "stimulating electrode", (98, -84), GOLD, 15)
    put(ax, fig, (*POS[KIND == AIS][12, :2], 1), "start of the axon\nfires first", (-62, 118), "#ff7a5c", 15)
    put(ax, fig, (0, 0, 16), "cell body", (20, 100), INK, 15)
    put(ax, fig, pick(DEND, (45, 120)), "dendrites", (6, -78), INK, 15)
    put(ax, fig, pick(AXON, (-190, -175)), "axon", (44, 84), INK, 15)
    bar(fig, [.70, .10, .26, .022], 13)
    with_glow(fig, (9.4, 5.71), rect, .46, 1.7).save(OUT / "N2_whole_neuron.png"); plt.close(fig)


def moments():
    tiles = []
    for t, a in ((.28, "1  Pulse on"), (.39, "2  Axon start fires"), (.70, "3  Spike spreads"), (1.40, "4  Reaches the axon tips")):
        fig = plt.figure(figsize=(6.2, 4.0), facecolor=BG)
        rect = [-.27, -.40, 1.54, 1.90]
        ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
        draw(ax, t, 1.15, WIN); ax.view_init(**VIEW)
        fig.text(.035, .90, f"{a}, {t - T_ON:.2f} ms", fontsize=17, weight="bold")
        tiles.append(with_glow(fig, (6.2, 4.0), rect, t, 1.15)); plt.close(fig)
    return tiles


if __name__ == "__main__":
    plt.rcParams["figure.dpi"] = 192
    hero()
    if "--quick" not in sys.argv:
        tl = moments(); w, h = tl[0].size; g = 10
        im = Image.new("RGB", (2 * w + g, 2 * h + g), "#1b2030")
        for i, t in enumerate(tl):
            im.paste(t, ((i % 2) * (w + g), (i // 2) * (h + g)))
        im.save(OUT / "N3_whole_neuron_moments.png")
