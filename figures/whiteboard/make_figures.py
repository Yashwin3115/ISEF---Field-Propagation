"""Whiteboard derivation pictures (notes/WHITEBOARD_DERIVATIONS.md).

Each figure: the drawing on the left, the steps on the right, plus a small
plot showing the result. Run: .venv/bin/python figures/whiteboard/make_figures.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle, Ellipse
from scipy.special import k0

OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, RED, GREEN, GREY, ORANGE = "#1f5fbf", "#c0392b", "#1e8449", "#7f8c8d", "#d68910"


def arrow(ax, p, q, c="k", lw=1.6, ms=14, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms,
                                 color=c, lw=lw, linestyle=ls))


def steps(ax, title, lines, box, note=None):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0, 0.97, title, fontsize=15, weight="bold", va="top")
    y = 0.86
    for i, ln in enumerate(lines, 1):
        ax.text(0.0, y, f"{i}.", fontsize=12.5, va="top", color=GREY, weight="bold")
        ax.text(0.06, y, ln, fontsize=12.5, va="top")
        y -= 0.13
    ax.text(0.5, y - 0.04, box, fontsize=17, ha="center", va="top", color=RED,
            bbox=dict(boxstyle="round,pad=0.5", fc="#fdecea", ec=RED, lw=1.5))
    if note:
        import textwrap
        ax.text(0.0, 0.0, "\n".join(textwrap.wrap(note, 95)), fontsize=12, va="bottom",
                color=GREEN, style="italic")


def new():
    fig = plt.figure(figsize=(16, 10.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 0.8], hspace=0.28)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.0, 1.7], wspace=0.08)
    bot = outer[1].subgridspec(1, 2, wspace=0.3)
    return (fig, fig.add_subplot(top[0]), fig.add_subplot(top[1]),
            fig.add_subplot(bot[0]), fig.add_subplot(bot[1]))


def chip(ax, x0=-1.2, x1=1.2, y=0.0):
    ax.add_patch(Rectangle((x0, y - 0.18), x1 - x0, 0.18, fc="#d5d8dc", ec="k", lw=1))
    ax.text(x1 - 0.02, y - 0.09, "chip (insulator)", fontsize=10, ha="right", va="center")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. point source ---------------------------------------------------------
def fig1():
    fig, d, s, p1, p2 = new()
    d.set_aspect("equal"); d.axis("off"); d.set_xlim(-1.3, 1.3); d.set_ylim(-0.3, 1.3)
    chip(d)
    d.add_patch(Rectangle((-1.2, 0), 2.4, 1.25, fc="#eaf2fb", ec="none", zorder=0))
    d.text(-1.15, 1.18, "saline (σ)", fontsize=11, color=BLUE)
    for r in (0.35, 0.7, 1.0):
        d.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=0, theta2=180, color=BLUE, lw=1.4, ls="--"))
    for th in np.linspace(15, 165, 7):
        t = np.radians(th)
        arrow(d, (0.08 * np.cos(t), 0.08 * np.sin(t)), (0.55 * np.cos(t), 0.55 * np.sin(t)), c=RED, lw=1.3)
    d.add_patch(Circle((0, 0), 0.05, color="k", zorder=5))
    d.text(0, -0.28, "electrode: current I in", ha="center", fontsize=11)
    d.annotate("", (0.7 * np.cos(np.radians(35)), 0.7 * np.sin(np.radians(35))), (0, 0),
               arrowprops=dict(arrowstyle="<->", color="k"))
    d.text(0.3, 0.13, "r", fontsize=14, style="italic")
    d.text(0.72, 0.85, "half-sphere area\n$2\\pi r^2$", fontsize=11, color=BLUE)
    steps(s, "1. Point source on the chip",
          ["Chip blocks current → it spreads over a HALF-sphere, area $2\\pi r^2$",
           "Current density: $J = \\dfrac{I}{2\\pi r^2}$",
           "Ohm's law $J=\\sigma E$  →  $E = \\dfrac{I}{2\\pi\\sigma r^2}$",
           "Add up the field out to ∞:  $\\varphi = \\int_r^{\\infty} E\\,dr'$"],
          "$\\varphi(r) = \\dfrac{I}{2\\pi\\sigma r}$",
          "Our model: within ~1% out to ~90 µm; off by 10s of % far away (return path).")
    r = np.linspace(0.05, 3, 200)
    p1.plot(r, 1 / r, color=RED); p1.set_ylim(0, 12); p1.set_title("φ vs r  (∝ 1/r)", fontsize=11)
    p1.set_xlabel("r"); p1.text(1.2, 6, "blows up at r→0\n(real pad is finite)", fontsize=9)
    p2.plot([1.5, 3.5, 7.5, 15, 35, 75, 175], [-0.5, 1.2, 2.9, 5.9, 15.1, 32.7, 55.4], "o-", color=ORANGE, label="top plate")
    p2.plot([1.5, 3.5, 7.5, 15, 35, 75, 175], [-1.2, -0.5, -0.9, -1.9, -4.7, -8.1, -10.7], "s-", color=GREEN, label="well wall")
    p2.plot([1.5, 3.5, 7.5, 15, 35, 75, 175], [-0.9, 0.2, 0.5, 1.1, 3.4, 12.4, 34.4], "^-", color=BLUE, label="periphery")
    p2.set_xscale("log"); p2.axhline(0, color="k", lw=0.6)
    p2.set_xlabel("distance (pitches, 17.5 µm)"); p2.set_ylabel("point-source error %")
    p2.legend(fontsize=8); p2.set_title("our result", fontsize=11)
    save(fig, "1_point_source.png")


# 2. disk -----------------------------------------------------------------
def fig2():
    fig, d, s, p1, p2 = new()
    d.set_aspect("equal"); d.axis("off"); d.set_xlim(-1.3, 1.3); d.set_ylim(-0.6, 1.3)
    chip(d)
    d.add_patch(Ellipse((0, 0.0), 1.4, 0.35, fc="#f9e79f", ec="k", lw=1.2))
    d.add_patch(Ellipse((0, 0.0), 0.8, 0.2, fc="none", ec=RED, lw=2))
    d.text(0.42, -0.02, "ring  s, ds", color=RED, fontsize=10)
    d.plot([0, 0], [0, 1.0], color="k", lw=1, ls=":")
    d.add_patch(Circle((0, 1.0), 0.04, color=BLUE, zorder=5))
    d.text(0.07, 1.03, "point at height z", fontsize=11, color=BLUE)
    d.plot([0.4, 0], [0, 1.0], color=RED, lw=1.2)
    d.text(0.25, 0.55, "$\\sqrt{s^2+z^2}$", fontsize=12, color=RED)
    d.annotate("", (0.7, -0.3), (0, -0.3), arrowprops=dict(arrowstyle="<->"))
    d.text(0.3, -0.45, "a (pad radius)", fontsize=11, ha="center")
    steps(s, "2. Real pad = disk, not a point",
          ["Cut the disk into rings: $dI = \\dfrac{I}{\\pi a^2}\\,2\\pi s\\,ds$",
           "Each ring is $\\sqrt{s^2+z^2}$ away → use result 1 for each ring",
           "Add the rings:  $\\varphi = \\int_0^a \\dfrac{dI}{2\\pi\\sigma\\sqrt{s^2+z^2}}$",
           "Check: far away ($z\\gg a$) → $I/2\\pi\\sigma z$ (point source again)"],
          "$\\varphi(z) = \\dfrac{I}{\\pi\\sigma a^2}\\left(\\sqrt{a^2+z^2}-z\\right)$",
          "On the pad (z=0): I/(πσa) — finite! At z = 1 µm the point source is ~3.4× too big.")
    a = 5.78
    z = np.linspace(0.01, 30, 400)
    disk = (np.sqrt(a * a + z * z) - z) / (np.pi * a * a)
    pt = 1 / (2 * np.pi * z)
    p1.plot(z, pt, color=GREY, ls="--", label="point source")
    p1.plot(z, disk, color=RED, label="disk (a = 5.8 µm)")
    p1.set_ylim(0, 0.2); p1.set_xlabel("height z (µm)"); p1.legend(fontsize=8)
    p1.set_title("φ above the pad (σ=1)", fontsize=11)
    p2.plot(z, pt / disk, color=BLUE); p2.axhline(1, color="k", lw=0.6)
    p2.plot([1], [a * a / (2 * (np.sqrt(a * a + 1) - 1))], "o", color=RED)
    p2.text(2, 3.3, "3.4× at z = 1 µm", color=RED, fontsize=9)
    p2.set_xlabel("z (µm)"); p2.set_ylabel("point / disk"); p2.set_ylim(0, 5)
    save(fig, "2_disk.png")


# 3. activating function ----------------------------------------------------
def fig3():
    fig, d, s, p1, p2 = new()
    d.axis("off"); d.set_xlim(-1.3, 1.3); d.set_ylim(-0.6, 1.3)
    chip(d)
    d.add_patch(Rectangle((-0.12, -0.02), 0.24, 0.04, fc="#f9e79f", ec="k"))
    d.add_patch(Rectangle((-1.2, 0.55), 2.4, 0.12, fc="#fadbd8", ec=RED))
    d.text(-1.15, 0.75, "axon", fontsize=12, color=RED)
    d.annotate("", (0.0, 0.55), (0.0, 0.03), arrowprops=dict(arrowstyle="<->"))
    d.text(0.04, 0.27, "h", fontsize=14, style="italic")
    d.annotate("", (0.8, 0.45), (0.0, 0.45), arrowprops=dict(arrowstyle="<->", color=GREY))
    d.text(0.4, 0.36, "x", fontsize=13, style="italic", color=GREY)
    for x in (-0.15, 0.0, 0.15):
        arrow(d, (x, 0.95), (x, 0.7), c=GREEN)
    for x in (-0.9, 0.9):
        arrow(d, (x, 0.7), (x, 0.95), c=BLUE)
    d.text(0, 1.05, "depolarize (fire)", ha="center", color=GREEN, fontsize=11)
    d.text(0.9, 1.05, "hyperpolarize", ha="center", color=BLUE, fontsize=10)
    d.text(-0.9, 1.05, "hyperpolarize", ha="center", color=BLUE, fontsize=10)
    steps(s, "3. Activating function: drive ∝ 1/h³",
          ["Axon is driven by the CURVATURE of outside voltage: $f \\propto \\dfrac{\\partial^2\\varphi}{\\partial x^2}$",
           "Along the axon: $\\varphi(x) = \\dfrac{I}{2\\pi\\sigma\\sqrt{x^2+h^2}}$",
           "Differentiate twice: $\\dfrac{\\partial^2\\varphi}{\\partial x^2} = \\dfrac{I}{2\\pi\\sigma}\\,\\dfrac{2x^2-h^2}{(x^2+h^2)^{5/2}}$",
           "Sign flips at $|x| = h/\\sqrt{2}$ (sides push the other way)"],
          "at $x=0$:  $\\dfrac{\\partial^2\\varphi}{\\partial x^2} = -\\dfrac{I}{2\\pi\\sigma h^3}$",
          "Peak AF ratio point/real ≈ 40×, but threshold ratio only ≈ 4.1× (membrane charging + averaging). Shortcut works at 8/79 points.")
    x = np.linspace(-4, 4, 400)
    f = -(2 * x ** 2 - 1) / (x ** 2 + 1) ** 2.5
    p1.plot(x, f, color=GREEN); p1.axhline(0, color="k", lw=0.6)
    p1.fill_between(x, f, 0, where=f > 0, color=GREEN, alpha=0.25)
    p1.fill_between(x, f, 0, where=f < 0, color=BLUE, alpha=0.25)
    p1.set_xlabel("x / h"); p1.set_title("drive along axon (cathodic)", fontsize=11)
    h = np.linspace(1, 10, 100)
    p2.loglog(h, 1 / h ** 3, color=RED); p2.set_xlabel("h (µm)"); p2.set_ylabel("peak drive")
    p2.set_title("∝ 1/h³ : very sensitive near the chip", fontsize=10)
    save(fig, "3_activating_function.png")


# 4. 2h/pi -----------------------------------------------------------------
def fig4():
    fig, d, s, p1, p2 = new()
    d.axis("off"); d.set_xlim(-0.2, 2.6); d.set_ylim(-0.5, 1.4)
    d.add_patch(Rectangle((0, -0.15), 2.5, 0.15, fc="#d5d8dc", ec="k"))
    d.text(2.45, -0.3, "floor: insulating chip  →  ∂φ/∂z = 0", ha="right", fontsize=10.5)
    d.add_patch(Rectangle((0, 1.0), 2.5, 0.08, fc="#aab7b8", ec="k"))
    d.text(2.45, 1.2, "top: grounded plate (return)  →  φ = 0", ha="right", fontsize=10.5)
    d.add_patch(Rectangle((0, 0), 2.5, 1.0, fc="#eaf2fb", ec="none", zorder=0))
    d.add_patch(Circle((0.1, 0.0), 0.05, color="k", zorder=5))
    z = np.linspace(0, 1, 50)
    for x0 in (0.9, 1.5, 2.1):
        amp = 0.35 * np.exp(-(x0 - 0.9) * 1.5)
        d.plot(x0 + amp * np.cos(np.pi * z / 2), z, color=RED, lw=2)
        d.plot([x0, x0], [0, 1], color=GREY, lw=0.6, ls=":")
    d.text(1.0, 0.45, "cos(πz/2h)", color=RED, fontsize=11)
    d.annotate("", (-0.1, 1.0), (-0.1, 0.0), arrowprops=dict(arrowstyle="<->"))
    d.text(-0.18, 0.5, "h", fontsize=14, style="italic")
    for x in (0.3, 0.5):
        arrow(d, (0.12, 0.05), (x, 0.95), c=BLUE, lw=1)
    steps(s, "4. Decay length 2h/π (top-plate return)",
          ["Far from the electrode: $\\nabla^2\\varphi = 0$ (Laplace)",
           "Floor: $\\partial\\varphi/\\partial z = 0$.   Top: $\\varphi = 0$",
           "Separate: $Z = \\cos(kz)$, need $\\cos(kh)=0$ → $k = \\dfrac{\\pi}{2h}, \\dfrac{3\\pi}{2h}, \\ldots$",
           "Radial part $K_0(kr) \\sim e^{-kr}/\\sqrt{r}$; slowest mode (smallest $k$) wins"],
          "$\\varphi \\sim e^{-r/\\lambda},\\quad \\lambda = \\dfrac{2h}{\\pi}$",
          "Our model: fit 0.88×2h/π (expected from the 1/√r factor); all heights collapse, spread 0.28%.")
    r = np.linspace(0.05, 3, 300)
    for h, c in ((1, BLUE), (2, GREEN), (3.5, ORANGE)):
        ser = sum(k0((m + 0.5) * np.pi * r * h / h) for m in range(40))  # r already r/h
        p1.semilogy(r, ser, color=c, lw=3 if h == 1 else 1.5, ls="-" if h == 1 else "--", label=f"h = {h} mm")
    p1.semilogy(r, 1.2 * np.exp(-np.pi * r / 2) / np.sqrt(r), color="k", lw=0.8, ls=":", label="e^(-r/λ)/√r")
    p1.set_xlabel("r / h"); p1.set_ylabel("φ σ h (scaled)"); p1.legend(fontsize=7)
    p1.set_title("collapse: one curve for all h", fontsize=10)
    hh = np.linspace(0.5, 5, 50)
    p2.plot(hh, 2 * hh / np.pi, color=RED); p2.set_xlabel("fluid height h (mm)"); p2.set_ylabel("λ (mm)")
    p2.plot([3.5], [2 * 3.5 / np.pi], "o", color=RED); p2.text(2.2, 2.5, "3.5 mm → 2.23 mm", fontsize=9)
    save(fig, "4_two_h_over_pi.png")


# 5. Ampere ---------------------------------------------------------------
def fig5():
    fig, d, s, p1, p2 = new()
    d.axis("off"); d.set_xlim(-1.3, 1.3); d.set_ylim(-1.3, 1.1)
    d.add_patch(Rectangle((-1.2, 0), 2.4, 0.9, fc="#eaf2fb", ec="none"))
    d.text(-1.15, 0.8, "saline: currents spread", color=BLUE, fontsize=10)
    d.add_patch(Rectangle((-1.2, -0.15), 2.4, 0.15, fc="#d5d8dc", ec="k"))
    d.text(1.18, -0.075, "chip", ha="right", va="center", fontsize=10)
    d.plot([0, 0], [-1.25, 0], color=ORANGE, lw=4)
    arrow(d, (0, -1.0), (0, -0.55), c=ORANGE, lw=3)
    d.text(0.06, -1.2, "feed wire, current I", color=ORANGE, fontsize=11)
    for th in np.linspace(20, 160, 6):
        t = np.radians(th)
        arrow(d, (0.05 * np.cos(t), 0.05 * np.sin(t)), (0.6 * np.cos(t), 0.6 * np.sin(t)), c=BLUE, lw=1)
    d.add_patch(Ellipse((0, -0.6), 1.4, 0.35, fc="none", ec=GREEN, lw=2, ls="--"))
    arrow(d, (0.3, -0.76), (0.45, -0.73), c=GREEN, lw=2)
    d.text(0.72, -0.6, "Ampère loop\nradius ρ\n(NV sensor here)", color=GREEN, fontsize=10)
    d.text(-1.15, -0.4, "only the WIRE\ncrosses the loop", fontsize=10)
    steps(s, "5. Magnetic field below the chip",
          ["Ampère: $\\oint \\mathbf{B}\\cdot d\\mathbf{l} = \\mu_0 \\times$ (current through loop)",
           "Fluid currents stay ABOVE the insulating chip → only the wire's $I$ crosses",
           "Symmetry: $B$ same all round → $B\\cdot 2\\pi\\rho = \\mu_0 I$",
           "= field of an infinite wire; fluid & return position don't change it (we checked: <0.5%)"],
          "$B = \\dfrac{\\mu_0 I}{2\\pi\\rho}$",
          "9.33 µA at 20 µm → 93 nT (solver 93.5) vs axon ~20 pT. Magnetic ratio ~4500 vs electric ~1100 → H4 NOT supported.")
    rho = np.linspace(5, 200, 200)
    p1.loglog(rho, 2e-7 * 9.33e-6 / (rho * 1e-6) * 1e9, color=ORANGE, label="stimulus B")
    p1.axhline(0.0207, color=GREEN, ls="--", label="axon ~20 pT")
    p1.plot([20], [93.3], "o", color=RED)
    p1.set_xlabel("ρ (µm)"); p1.set_ylabel("B (nT)"); p1.legend(fontsize=8)
    p1.set_title("stimulus vs axon field", fontsize=11)
    p2.bar(["electric", "magnetic"], [1084, 4521], color=[BLUE, ORANGE])
    p2.set_ylabel("stimulus / axon ratio"); p2.set_title("lower = better", fontsize=10)
    save(fig, "5_ampere.png")


# 6. NV null -----------------------------------------------------------------
def fig6():
    fig, d, s, p1, p2 = new()
    d.set_aspect("equal"); d.axis("off"); d.set_xlim(-1.3, 1.3); d.set_ylim(-1.0, 1.3)
    arrow(d, (0, 0), (1.1, 0), c=ORANGE, lw=3, ms=20); d.text(1.0, -0.15, "$B_{stim}$ (big)", color=ORANGE, fontsize=13)
    arrow(d, (0, 0), (0.25, 0.45), c=GREEN, lw=2.5); d.text(0.3, 0.45, "$B_{axon}$ (tiny)", color=GREEN, fontsize=12)
    t = np.radians(100)
    arrow(d, (-np.cos(t) * 1.1, -np.sin(t) * 1.1), (np.cos(t) * 1.1, np.sin(t) * 1.1), c=BLUE, lw=1.5, ls="--")
    d.text(-0.55, 1.12, "NV sensor axis $\\hat n$", color=BLUE, fontsize=12)
    d.add_patch(Arc((0, 0), 0.6, 0.6, theta1=90, theta2=100, color=RED, lw=2))
    d.text(-0.12, 0.62, "δ (exaggerated)", color=RED, fontsize=11, ha="right")
    d.text(-1.3, -0.95, "sensor reads only the part of B\nalong its axis: $S = \\mathbf{B}\\cdot\\hat n$", fontsize=11)
    steps(s, "6. NV direction null",
          ["Point the axis perpendicular to the stimulus field → stimulus reads ~0",
           "Off by angle δ: stimulus leaks in as $|B_{stim}|\\sin\\delta$",
           "Ratio $= |B_{stim}|\\sin\\delta / B_{axon\\perp}$;  gain vs electrode $\\approx 0.256/\\sin\\delta$",
           "Best δ you can find is set by noise: $\\delta_{cal} \\approx \\eta / (|B_{stim}|\\sqrt{TN})$"],
          "ratio $\\approx \\dfrac{\\eta}{B_{axon\\perp}\\sqrt{TN}} \\approx 3.4$   (electrode ≈ 1100)",
          "Stimulus size cancels out of the calibrated ratio — same 3.4 at 20 and 100 µm.")
    dg = np.array([0.01, 0.1, 1, 5]); val = [0.74, 7.4, 74, 371]
    p1.loglog(dg, val, "o-", color=BLUE); p1.axhline(1121, color=GREY, ls="--"); p1.text(0.012, 1300, "electric 1121", fontsize=8)
    p1.set_xlabel("misalignment δ (°)"); p1.set_ylabel("stim/axon ratio"); p1.set_title("angle sweep (vertical feed, 20 µm)", fontsize=10)
    p2.bar(["electric", "|B|", "NV 1°", "NV calib."], [1121, 1754, 30.6, 3.42], color=[BLUE, ORANGE, GREEN, RED])
    p2.set_yscale("log"); p2.set_title("ratio at 20 µm, horizontal feed (lower = better)", fontsize=10)
    save(fig, "6_nv_null.png")


# 7. averaging ---------------------------------------------------------------
def fig7():
    fig, d, s, p1, p2 = new()
    d.axis("off")
    rng = np.random.default_rng(1)
    t = np.linspace(0, 1, 300)
    sig = np.exp(-((t - 0.5) / 0.05) ** 2)
    ins = d.inset_axes([0.0, 0.55, 1, 0.4]); ins.plot(t, sig + rng.normal(0, 1.5, t.size), color=GREY, lw=0.7)
    ins.plot(t, sig, color=RED); ins.set_title("1 trial: signal buried in noise", fontsize=11); ins.set_xticks([]); ins.set_yticks([])
    ins2 = d.inset_axes([0.0, 0.05, 1, 0.4])
    avg = sig + rng.normal(0, 1.5 / np.sqrt(400), t.size)
    ins2.plot(t, avg, color=GREY, lw=0.7); ins2.plot(t, sig, color=RED)
    ins2.set_title("average of 400 trials: noise ÷ √400 = ÷20", fontsize=11); ins2.set_xticks([]); ins2.set_yticks([])
    steps(s, "7. Averaging: how many trials?",
          ["Average N trials: signal stays, random noise shrinks as $1/\\sqrt{N}$",
           "So $\\mathrm{SNR}_N = \\mathrm{SNR}_1\\sqrt{N}$",
           "Want SNR = 5:  solve for N",
           "NV: $\\mathrm{SNR}_1 = 0.011$ → $N \\approx 2\\times10^5$ (~6 h at 10 Hz).  Electrode: 4.85 → N ≈ 1"],
          "$N = \\left(\\dfrac{5}{\\mathrm{SNR}_1}\\right)^2$",
          "So the NV idea is a design prediction, not something you can record today.")
    eta = [15, 1, 0.3]; n = [215000, 958, 87]
    p1.bar([f"{e} pT/√Hz" for e in eta], n, color=[RED, ORANGE, GREEN]); p1.set_yscale("log")
    p1.set_ylabel("trials for SNR 5"); p1.set_title("better sensors → fewer trials", fontsize=10)
    N = np.logspace(0, 6, 100)
    p2.loglog(N, 0.011 * np.sqrt(N), color=BLUE); p2.axhline(5, color=RED, ls="--")
    p2.set_xlabel("trials N"); p2.set_ylabel("SNR (NV, 15 pT)"); p2.text(2, 6.5, "SNR 5", color=RED, fontsize=9)
    save(fig, "7_averaging.png")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        f()
    print("written to", OUT)
