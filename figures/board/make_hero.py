"""'From pulse to spike' board visual from runs/hero_pulse_to_spike.py output.

P1a_hero_3d.png       3D chip patch, stimulus voltage on the chip and a slice
                      of fluid, axon coloured by membrane voltage
P1b_filmstrip.png     five moments of the same run, full 2 mm axon
P1_hero_pulse_to_spike.png   both stacked (portrait, 5 x 12 in)
P1_pulse_to_spike.gif animation, 1000 px wide
Run: .venv/bin/python figures/board/make_hero.py [--no-gif]
"""
import io
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D = np.load(os.path.join(ROOT, "results", "runs", "hero_pulse_to_spike", "hero.npz"))
S = json.load(open(os.path.join(ROOT, "results", "runs", "hero_pulse_to_spike", "summary.json")))

BG, INK, MUTE, RED = "#0b1020", "white", "#aab3c5", "#ff5a4e"
PITCH, PADX, PADY, HALF = 17.5, 8.75, 12.0, 180.0
FIELD_CMAP = plt.get_cmap("inferno")
FNORM = LogNorm(vmin=3, vmax=300)
VCMAP = plt.get_cmap("RdBu_r")
VNORM = TwoSlopeNorm(vmin=-110, vcenter=-81, vmax=50)
plt.rcParams.update({"font.size": 14, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTE,
                     "ytick.color": MUTE, "axes.edgecolor": MUTE, "font.family": "DejaVu Sans"})

V, T, X = D["V"], D["t_ms"], D["x_um"]
GX, GY, GZ = D["gx_um"], D["gy_um"], D["gz_um"]
SURF, SLAB = D["surf_mV"], D["slab_mV"]
IU, TIU = D["iu"], D["t_iu"]
I_PEAK = float(np.max(np.abs(IU)))


def v_at(t):
    return V[int(np.argmin(np.abs(T - t)))]


def i_at(t):
    return float(np.interp(t, TIU, IU)) / I_PEAK


def draw_3d(ax, t, field_scale=1.0, show_labels=True):
    """Chip patch with the stimulus voltage (|phi| x field_scale), fluid slice, axon at time t."""
    ax.set_facecolor(BG)
    ax.computed_zorder = False
    st = 2
    gx, gy = GX[::st], GY[::st]
    XX, YY = np.meshgrid(gx, gy, indexing="ij")
    s = np.clip(np.abs(SURF[::st, ::st]) * max(field_scale, 1e-6), 1e-3, None)
    fc = FIELD_CMAP(FNORM(s))
    fc[s < FNORM.vmin] = FIELD_CMAP(0.0)
    ax.plot_surface(XX, YY, np.zeros_like(XX), facecolors=fc, rstride=1, cstride=1, linewidth=0,
                    antialiased=False, shade=False, zorder=1)
    # electrode pads (outlines), stimulating pad in red
    pads = []
    k = int(HALF // PITCH)
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            cx, cy = i * PITCH, j * PITCH
            pads.append([(cx - PADX / 2, cy - PADY / 2, 0.3), (cx + PADX / 2, cy - PADY / 2, 0.3),
                         (cx + PADX / 2, cy + PADY / 2, 0.3), (cx - PADX / 2, cy + PADY / 2, 0.3)])
    ax.add_collection3d(Poly3DCollection(pads, facecolor=(0.75, 0.78, 0.85, 0.10), edgecolor=(0.8, 0.85, 0.95, 0.35),
                                         linewidth=0.4, zorder=2))
    ax.add_collection3d(Poly3DCollection([[(-PADX / 2, -PADY / 2, 0.5), (PADX / 2, -PADY / 2, 0.5),
                                           (PADX / 2, PADY / 2, 0.5), (-PADX / 2, PADY / 2, 0.5)]],
                                         facecolor=RED, edgecolor="white", linewidth=1.2, zorder=3))
    # fluid slice through the pad (y = 0, behind the axon), translucent
    sz = 2
    XZ, ZZ = np.meshgrid(GX[::st], GZ[::sz], indexing="ij")
    sl = np.clip(np.abs(SLAB[::st, ::sz]) * max(field_scale, 1e-6), 1e-3, None)
    fcs = FIELD_CMAP(FNORM(sl))
    fcs[..., 3] = np.where(sl < FNORM.vmin, 0.0, 0.85)
    ax.plot_surface(XZ, np.full_like(XZ, 0.0), ZZ, facecolors=fcs, rstride=1, cstride=1, linewidth=0,
                    antialiased=False, shade=False, zorder=4)
    # axon: 1 um above the chip, drawn as a thick tube (height and width exaggerated for visibility)
    v = v_at(t)
    m = np.abs(X) <= HALF
    xs, vs = X[m], v[m]
    zax = 4.0
    pts = np.column_stack([xs, np.full_like(xs, -2.0), np.full_like(xs, zax)])
    for w, a in [(9, 0.25), (5, 1.0)]:
        for p0, p1, vv in zip(pts[:-1], pts[1:], vs[:-1]):
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=VCMAP(VNORM(vv)), lw=w, alpha=a,
                    solid_capstyle="round", zorder=6)
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_zlim(0, 70)
    ax.set_box_aspect((1, 1, 0.42), zoom=1.3)
    ax.view_init(elev=24, azim=-58)
    ax.set_axis_off()
    if show_labels:
        ax.text(0, -HALF * 0.62, 0, "stimulating electrode", color=RED, fontsize=14, ha="center", va="top",
                zorder=10, weight="bold")
        ax.text(HALF * 1.02, -HALF * 0.15, 12, "axon", color=INK, fontsize=15, zorder=10, weight="bold")
        ax.text(HALF * 1.0, -HALF * 0.55, 0, "electrode grid,\n17.5 µm apart", color=MUTE, fontsize=12,
                zorder=10, ha="left", va="top")
        ax.text(-HALF * 0.95, 0, 72, "fluid slice", color=MUTE, fontsize=12, zorder=10)


def draw_strip(ax, t, label=None, note=None):
    """Full 2 mm axon as a coloured bar above a chip band with the pads."""
    ax.set_facecolor(BG)
    v = v_at(t)
    seg = np.stack([np.column_stack([X[:-1], np.full(len(X) - 1, 1.0)]),
                    np.column_stack([X[1:], np.full(len(X) - 1, 1.0)])], axis=1)
    lc = LineCollection(seg, colors=VCMAP(VNORM(v[:-1])), linewidths=13, capstyle="butt")
    ax.add_collection(lc)
    ax.add_patch(plt.Rectangle((-1000, 0.05), 2000, 0.4, color="#2a3040", lw=0))
    ax.add_patch(plt.Rectangle((-12, 0.0), 24, 0.5, color=RED, lw=0))
    ax.set_xlim(-1000, 1000)
    ax.set_ylim(-0.05, 1.95)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    if label:
        ax.text(-990, 1.62, label, fontsize=14, weight="bold", va="center")
    if note:
        ax.text(990, 1.62, note, fontsize=12, color=MUTE, va="center", ha="right")


FRAMES = [(0.15, "pulse: centre pushed down"), (0.33, "pulse flips: centre pushed up"),
          (0.38, "SPIKE over the electrode"), (0.75, "travels both ways"),
          (1.20, "≈0.9 m/s")]


def vbar(fig, rect, label="membrane voltage (mV)"):
    cax = fig.add_axes(rect)
    sm = plt.cm.ScalarMappable(norm=VNORM, cmap=VCMAP)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-110, -81, -40, 0, 50])
    cb.ax.set_xticklabels(["−110", "rest", "−40", "0", "+50"])
    cb.set_label(label, color=INK, fontsize=13)
    cb.outline.set_edgecolor(MUTE)
    cb.ax.tick_params(labelsize=12, colors=INK)


def fbar(fig, rect):
    cax = fig.add_axes(rect)
    sm = plt.cm.ScalarMappable(norm=FNORM, cmap=FIELD_CMAP)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[3, 10, 30, 100, 300])
    cb.ax.set_xticklabels(["3", "10", "30", "100", "300"])
    cb.set_label("stimulus voltage in the fluid (mV, at the pulse peak)", color=INK, fontsize=13)
    cb.outline.set_edgecolor(MUTE)
    cb.ax.tick_params(labelsize=12, colors=INK)


HERO_T = 0.40


def hero_block(fig, y0, y1):
    """3D view + two colorbars between figure heights y0 (bottom) and y1 (top)."""
    h = y1 - y0
    ax = fig.add_axes([-0.10, y0 + 0.27 * h, 1.20, 0.82 * h], projection="3d")
    draw_3d(ax, HERO_T)
    fbar(fig, [0.10, y0 + 0.235 * h, 0.80, 0.022 * h])
    vbar(fig, [0.10, y0 + 0.095 * h, 0.80, 0.022 * h], f"axon membrane voltage (mV) at t = {HERO_T:.2f} ms")


def film_block(fig, y0, y1):
    """Pulse trace, five strips and a colorbar between y0 and y1."""
    h = y1 - y0
    axp = fig.add_axes([0.10, y1 - 0.14 * h, 0.82, 0.08 * h])
    axp.set_facecolor(BG)
    tt = np.linspace(0, 1.4, 600)
    axp.plot(tt, [i_at(x) for x in tt], color="#ffd166", lw=2.2)
    for k, (t, _) in enumerate(FRAMES):
        axp.axvline(t, color=MUTE, lw=1, ls=":")
        axp.text(t + 0.012, -1.25, str(k + 1), ha="left", fontsize=12, color=INK)
    axp.set_xlim(0, 1.4)
    axp.set_ylim(-1.3, 1.3)
    axp.set_yticks([])
    axp.set_xlabel("time (ms)", fontsize=13, labelpad=2)
    axp.tick_params(labelsize=12)
    for sp in ["top", "right", "left"]:
        axp.spines[sp].set_visible(False)
    axp.text(0.0, 1.02, "stimulus pulse (current)", color="#ffd166", fontsize=13, transform=axp.transAxes, va="bottom")
    top = y1 - 0.215 * h
    bot = y0 + 0.15 * h
    sh = (top - bot) / len(FRAMES)
    for k, (t, note) in enumerate(FRAMES):
        ax = fig.add_axes([0.06, top - (k + 1) * sh, 0.88, sh * 0.95])
        draw_strip(ax, t, f"{k + 1}  {t:.2f} ms", note)
        ax.set_xticks([])
    ax.set_xticks([-1000, 0, 1000])
    ax.set_xticklabels(["−1 mm", "electrode", "+1 mm"], fontsize=12)
    lab = ax.get_xticklabels()
    lab[0].set_ha("left")
    lab[2].set_ha("right")
    vbar(fig, [0.10, y0 + 0.075 * h, 0.80, 0.016 * h])


CAPTION = "Simulated: our 3D field model drives a mammalian axon model at 37 °C."


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), dpi=300, facecolor=BG)
    plt.close(fig)
    print("wrote", name)


def head(fig, y, sub=True):
    fig.text(0.5, y, "From pulse to spike", ha="center", va="top", fontsize=26, weight="bold")
    if sub:
        fig.text(0.5, y - 0.032 * (12 / fig.get_figheight()), "one electrode pulse makes an axon fire",
                 ha="center", va="top", fontsize=15, color=MUTE)


def make_static():
    fig = plt.figure(figsize=(5, 12), facecolor=BG)
    head(fig, 0.99)
    hero_block(fig, 0.50, 0.935)
    film_block(fig, 0.03, 0.495)
    fig.text(0.5, 0.004, CAPTION, ha="center", va="bottom", fontsize=9, color=MUTE)
    save(fig, "P1_hero_pulse_to_spike.png")

    fig = plt.figure(figsize=(5, 5.6), facecolor=BG)
    head(fig, 0.985)
    hero_block(fig, 0.04, 0.87)
    fig.text(0.5, 0.004, CAPTION, ha="center", va="bottom", fontsize=9, color=MUTE)
    save(fig, "P1a_hero_3d.png")

    fig = plt.figure(figsize=(5, 6.4), facecolor=BG)
    fig.text(0.5, 0.99, "Five moments of one pulse", ha="center", va="top", fontsize=19, weight="bold")
    film_block(fig, 0.04, 0.93)
    fig.text(0.5, 0.004, CAPTION, ha="center", va="bottom", fontsize=9, color=MUTE)
    save(fig, "P1b_filmstrip.png")


def make_gif():
    times = np.unique(np.round(np.concatenate([np.linspace(0.0, 0.08, 3), [0.1005, 0.3005, 0.5005],
                                               np.linspace(0.11, 0.55, 27), np.linspace(0.6, 1.6, 17)]), 4))
    peaks = {0.1005, 0.3005, 0.5005}
    frames = []
    for t in times:
        fig = plt.figure(figsize=(5, 6.2), dpi=200, facecolor=BG)
        fig.text(0.5, 0.985, "From pulse to spike", ha="center", va="top", fontsize=20, weight="bold")
        fig.text(0.5, 0.935, f"t = {t:.2f} ms", ha="center", va="top", fontsize=16, color="#ffd166")
        ax = fig.add_axes([-0.06, 0.36, 1.12, 0.60], projection="3d")
        draw_3d(ax, t, field_scale=abs(i_at(t)), show_labels=True)
        axp = fig.add_axes([0.10, 0.325, 0.82, 0.07])
        axp.patch.set_alpha(0.0)
        tt = np.linspace(0, 1.6, 400)
        axp.plot(tt, [i_at(x) for x in tt], color="#ffd166", lw=1.8)
        axp.axvline(t, color=INK, lw=1.5)
        axp.set_xlim(0, 1.6)
        axp.set_ylim(-1.3, 1.3)
        axp.set_yticks([])
        axp.set_xticks([])
        for s in axp.spines.values():
            s.set_visible(False)
        axp.text(0.0, 1.05, "pulse", color="#ffd166", fontsize=12, transform=axp.transAxes)
        axs = fig.add_axes([0.06, 0.175, 0.88, 0.12])
        draw_strip(axs, t, "whole axon (2 mm)")
        axs.set_xticks([-1000, 0, 1000])
        axs.set_xticklabels(["−1 mm", "electrode", "+1 mm"], fontsize=11)
        tl = axs.get_xticklabels()
        tl[0].set_ha("left")
        tl[2].set_ha("right")
        vbar(fig, [0.12, 0.105, 0.76, 0.02])
        fig.text(0.5, 0.005, CAPTION, ha="center", va="bottom", fontsize=9, color=MUTE)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, facecolor=BG)
        plt.close(fig)
        im = Image.open(buf).convert("RGB")
        frames.append(im.quantize(colors=192, method=Image.Quantize.MEDIANCUT))
    dur = [350 if t in peaks else 120 for t in times]
    dur[-1] = 1500
    out = os.path.join(HERE, "P1_pulse_to_spike.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True)
    print("wrote P1_pulse_to_spike.gif", frames[0].size, f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    make_static()
    if "--no-gif" not in sys.argv:
        make_gif()
