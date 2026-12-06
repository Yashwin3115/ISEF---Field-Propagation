"""Science-fair board figures B1-B7, made ONLY from committed result files
(no solver or axon reruns). B7 builds the solver's grid (no solve).

Run: .venv/bin/python figures/board/make_board_figures.py
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.special import k0

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
BLUE, GREY, RED = "#2a6fdb", "#555555", "#d6453d"
LIGHT = "#9fb7e0"
PITCH = 17.5  # um

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 18, "axes.labelsize": 16,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 12,
    "axes.edgecolor": GREY, "axes.labelcolor": "#222", "xtick.color": GREY,
    "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
})


def load(p):
    with open(os.path.join(RES, p)) as f:
        return json.load(f)


def title(fig, text, sub=None):
    """Title and subtitle ABOVE the axes area (bbox_inches='tight' keeps them)."""
    import textwrap
    top = max(ax.get_position().y1 for ax in fig.axes)
    y = top + (0.09 if any(ax.get_title() for ax in fig.axes) else 0.03)
    if sub:
        lines = []
        for part in sub.split("\n"):
            lines += textwrap.wrap(part, 78)
        fig.text(0.02, y, "\n".join(lines), fontsize=12.5, color=GREY, ha="left", va="bottom")
        y += 0.045 * len(lines) + 0.02
    fig.text(0.02, y, text, fontsize=20, fontweight="bold", ha="left", va="bottom")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def profiles():
    with open(os.path.join(RES, "runs/space_constant/profiles.csv")) as f:
        rows = list(csv.DictReader(f))
    cols = rows[0].keys()
    out = {}
    for c in cols:
        v = []
        for r in rows:
            try:
                v.append(float(r[c]))
            except (ValueError, TypeError):
                v.append(np.nan)
        out[c] = np.array(v)
    return out


def layer_series(r, h, sigma=1.5, M=4000):
    """Exact point source in a layer (insulating floor, grounded top), phi/I in ohm."""
    m = np.arange(M)[:, None]
    return (1 / (np.pi * sigma * h)) * k0((m + 0.5) * np.pi * np.asarray(r)[None, :] / h).sum(0)


# B1 -------------------------------------------------------------------------
def b1():
    P = profiles()
    d = P["distance_pitches"]
    fig = plt.figure(figsize=(6, 4.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1], hspace=0.12)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=None)
    a.loglog(d, P["point_ohm"] / 1e3, color=RED, lw=2.2, ls="--", label="point source I/(2πσr)")
    a.loglog(d, P["G_ohm_top_plate"] / 1e3, color=BLUE, lw=2.4, label="our model (top-plate return)")
    a.loglog(d, P["G_ohm_well_wall"] / 1e3, color=GREY, lw=1.6, label="our model (well-wall return)")
    a.set_ylabel("voltage per µA\n(mV/µA)")
    a.set_xticklabels([])
    a.legend(loc="upper right", frameon=False, fontsize=11)
    for x, lab in ((2.75, "1/e: 2.75"), (9.8, "10%: 9.8")):
        a.axvline(x, color=GREY, lw=0.9, ls=":")
        a.text(x * 1.08, 0.012, lab, fontsize=11, color=GREY, rotation=90, va="bottom")
    for key, c, lw in (("G_ohm_top_plate", BLUE, 2.4), ("G_ohm_well_wall", GREY, 1.6)):
        b.semilogx(d, 100 * (P[key] - P["point_ohm"]) / P["point_ohm"], color=c, lw=lw)
    b.axhline(0, color="k", lw=0.7)
    b.axvspan(1, 5, color=LIGHT, alpha=0.35, lw=0)
    b.text(1.15, -30, "agree within ~1%\n(1–5 pitches)", fontsize=11, color=BLUE)
    b.annotate("off by 33%\nat 100 pitches", xy=(100, -33.3), xytext=(12, -42),
               fontsize=11, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    b.set_ylim(-50, 20)
    b.set_xlabel("distance from pad (pitches; 1 = 17.5 µm)")
    b.set_ylabel("model vs\npoint (%)")
    for ax in (a, b):
        ax.set_xlim(1, 220)
    title(fig, "Point source works near the pad, fails far away",
          "SIMULATED, MaxOne chip, 3.5 mm saline. Far error depends on where the current returns.")
    save(fig, "B1_voltage_vs_distance.png")


# B2 -------------------------------------------------------------------------
def b2():
    P = profiles()
    S = load("runs/space_constant/summary.json")
    r_um = P["distance_um"]
    cases = [(1.0, "G_ohm_medium_height_1.0_mm_top_plate", "#9fb7e0"),
             (2.0, "G_ohm_medium_height_2.0_mm_top_plate", "#6f95d6"),
             (3.5, "G_ohm_top_plate", BLUE),
             (5.0, "G_ohm_medium_height_5.0_mm_top_plate", "#1b3f80")]
    # check the exact series against the committed column (h = 3.5 mm)
    ex = layer_series(r_um * 1e-6, 3.5e-3)
    dev = np.nanmax(np.abs(ex / P["layer_exact_top_plate_ohm"] - 1))
    assert dev < 1e-3, dev
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 4.2), gridspec_kw=dict(wspace=0.42))
    sigma = 1.5
    for h, key, c in cases:
        a.semilogy(r_um / 1e3, P[key] / 1e3, color=c, lw=2, label=f"h = {h:g} mm")
        x = r_um * 1e-3 / h
        b.semilogy(x, P[key] * sigma * r_um * 1e-6, color=c, lw=2.2)
    xs = np.linspace(0.02, 3.9, 300)
    yex = layer_series(xs * 1e-3, 1e-3) * sigma * xs * 1e-3
    b.semilogy(xs, yex, color=RED, lw=1.4, ls="--", label="exact layer series")
    x0 = 2.0
    y0 = np.interp(x0, xs, yex)
    xx = np.linspace(1.2, 3.6, 10)
    b.semilogy(xx, y0 * 2.2 * np.exp(-(xx - x0) * np.pi / 2), color=GREY, lw=1.2, ls=":")
    b.text(1.3, y0 * 4.5, "slope: decay\nlength 2h/π", fontsize=11, color=GREY)
    a.set_xlabel("distance r (mm)")
    a.set_ylabel("voltage per µA (mV/µA)")
    a.set_title("raw: 4 fluid heights", fontsize=14)
    a.legend(frameon=False, fontsize=10)
    b.set_xlabel("r / h")
    b.set_ylabel("φσr (scaled)")
    b.set_title("divided by h: one curve", fontsize=14)
    b.legend(frameon=False, fontsize=10, loc="lower left")
    b.set_xlim(0, 3.9)
    spread = np.nanmedian(S["collapse_phi_sigma_r_vs_r_over_h"]["relative_spread_across_heights"])
    title(fig, "Every fluid height collapses onto one curve",
          f"SIMULATED, top-plate return. Solver matches the exact layer series within 0.6% (h ≤ 3.5 mm; "
          f"2.3% at 5 mm).\nCollapse median spread {100 * spread:.2f}%. Fitted tail 0.88×2h/π, "
          f"the same as the exact theory gives in that window.")
    save(fig, "B2_two_h_over_pi_collapse.png")


# B3 -------------------------------------------------------------------------
def b3():
    A = load("runs/aim3/summary.json")
    N = load("runs/aim3_numerics/summary.json")
    sel = lambda m: sorted((t["y0_um"], t["threshold_mV"]) for t in A["thresholds"]
                          if t["membrane"] == "Na 8000 37C" and t["impedance"] == "|Z| 300 kOhm"
                          and t["model"] == m and t["z0_um"] == 1.0 and t["angle_deg"] == 0
                          and t["threshold_mV"] is not None)
    full, pt = np.array(sel("full")), np.array(sel("point"))
    fx = N["convergence"]["full | dx | 0 um"]["values_mV"]
    px = N["convergence"]["point | dx | 0 um"]["values_mV"]
    ratios = [f / p for f, p in zip(fx, px)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.45))
    a.semilogy(full[:, 0], full[:, 1], "o-", color=BLUE, lw=2.4, ms=7, label="our model (real pad)")
    a.semilogy(pt[:, 0], pt[:, 1], "s--", color=RED, lw=2, ms=6, label="point source")
    a.annotate("", xy=(0, pt[0, 1]), xytext=(0, full[0, 1]),
               arrowprops=dict(arrowstyle="<->", color="k", lw=1.4))
    a.text(1.5, 52, "3.7× here\n(4.1× converged)", fontsize=11.5, fontweight="bold")
    a.set_xlabel("axon offset from pad (µm)")
    a.set_ylabel("firing threshold (mV pulse)")
    a.legend(frameon=False, fontsize=11, loc="upper left")
    a.text(13, 140, "agree within ~20%\nfrom 5 µm out", fontsize=11, color=GREY)
    labels = ["2", "1", "0.5"]
    b.bar(labels, ratios, color=[LIGHT, BLUE, BLUE])
    for i, r in enumerate(ratios):
        b.text(i, r + 0.08, f"{r:.2f}", ha="center", fontsize=12)
    b.set_ylim(0, 5)
    b.set_xlabel("compartment (µm)")
    b.set_ylabel("dose ratio over pad")
    b.set_title("converges to ~4.1×", fontsize=13)
    title(fig, "Point source gets the firing dose wrong by ~4.1× over the pad",
          "SIMULATED, 1 µm axon 1 µm above the chip, 37 °C. About 4.1× (3.7× at coarser compartments; "
          "4.1× converged).\nBoth models pick the same axons; only the dose differs.")
    save(fig, "B3_threshold_4x.png")


# B4 -------------------------------------------------------------------------
def b4():
    D = load("runs/af_map/af_map.json")
    rows = [r for r in D["rows"] if not r["calibration_point_a"]]
    assert len(rows) == D["summary"]["a"]["n_points"] == 79
    full = np.array([r["full_threshold_V"] for r in rows]) * 1e3
    af = np.array([r["af_threshold_a_V"] for r in rows]) * 1e3
    h = np.array([r["height_um"] for r in rows])
    inside = np.abs(af / full - 1) <= 0.2
    assert inside.sum() == D["summary"]["a"]["within_20pct"] == 8
    fig, a = plt.subplots(figsize=(6, 4.4))
    lo, hi = 80, 3e4
    xx = np.logspace(np.log10(lo), np.log10(hi), 50)
    a.fill_between(xx, xx * 0.8, xx * 1.2, color=LIGHT, alpha=0.5, lw=0, label="±20% band")
    a.loglog(xx, xx, color=GREY, lw=1)
    a.scatter(full[~inside], af[~inside], s=38, color=RED, edgecolor="white", lw=0.6, label="outside band (71)", zorder=3)
    a.scatter(full[inside], af[inside], s=46, color=BLUE, edgecolor="white", lw=0.6, label="inside band (8)", zorder=4)
    a.set_xlim(lo, 3000); a.set_ylim(lo, 2e4)
    a.set_xlabel("full cable-model threshold (mV)")
    a.set_ylabel("shortcut prediction (mV)")
    a.legend(frameon=False, fontsize=11, loc="upper left")
    a.text(700, 130, "points above the line:\nshortcut overestimates\n(ratio up to 8.9×)", fontsize=11, color=GREY)
    title(fig, "Activating-function shortcut: only 8 of 79 within ±20%",
          "SIMULATED, heights 1–15 µm, offsets 0–20 µm, pulse widths 50–400 µs; one calibration point.")
    save(fig, "B4_shortcut_failure.png")


# B5 -------------------------------------------------------------------------
def b5():
    V = load("v5_grid_convergence.json")
    S7 = load("step7_x2.json")
    P = profiles()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 4.2), gridspec_kw=dict(wspace=0.45))
    # (a) solver vs exact solutions
    d7 = np.array(S7["distances_mm"])
    a.loglog(d7, S7["phi_exact_mV"], color=RED, lw=1.6, ls="--")
    a.loglog(d7, S7["phi_axis_mV"], "o", color=BLUE, ms=7, label="point source (≤0.9%)")
    r = P["distance_um"] * 1e-3
    a.loglog(r, P["layer_exact_top_plate_ohm"] / 1e3 * 0.1, color=RED, lw=1.6, ls="--", label="exact formula")
    k = slice(None, None, 12)
    a.loglog(r[k], P["G_ohm_top_plate"][k] / 1e3 * 0.1, "^", color=GREY, ms=6,
             label="MaxOne layer ×0.1 (≤0.6%)")
    a.set_xlabel("distance (mm)")
    a.set_ylabel("voltage (mV)")
    a.set_title("solver vs exact", fontsize=14)
    a.legend(frameon=False, fontsize=9.5, loc="upper left", handlelength=1.4)
    a.set_ylim(5e-4, 60)
    # (b) grid convergence of the pad problem
    ext = np.array(V["extrapolated"])
    vals = np.array(V["values_coarse_to_fine"])
    hpad = np.array([0.72, 0.36, 0.18])
    names = ["delivered current", "φ over pad", "φ at 1 pitch", "φ at 2 pitches"]
    cols = [BLUE, "#1b3f80", GREY, "#8a8a8a"]
    for j in range(4):
        b.loglog(hpad, 100 * np.abs(vals[:, j] / ext[j] - 1), "o-", color=cols[j], lw=1.8, ms=6, label=names[j])
    b.loglog(hpad, 0.75 * hpad / 0.18, color=RED, ls=":", lw=1.4)
    b.text(0.37, 0.95, "slope 1\n(1st order)", color=RED, fontsize=11)
    b.set_xticks(hpad); b.set_xticklabels(["0.72", "0.36", "0.18"]); b.minorticks_off()
    b.set_yticks([0.5, 1, 2, 5]); b.set_yticklabels(["0.5", "1", "2", "5"]); b.set_ylim(0.5, 12)
    b.set_xlabel("grid spacing at pad (µm)")
    b.set_ylabel("error vs extrapolated (%)")
    b.set_title("grid convergence", fontsize=14)
    b.legend(frameon=False, fontsize=9, loc="upper left")
    title(fig, "The solver reproduces exact answers",
          "Checks: point source, layer series, disk (0.2%), spreading resistance (0.17%), reciprocity "
          "(1.5e-8).\nGrid uncertainty (GCI) 1.3–1.8% on the finest grid.")
    save(fig, "B5_solver_verification.png")


# B6 -------------------------------------------------------------------------
def b6():
    D = load("runs/strength_duration/strength_duration.json")
    pw = np.array([r["pw_us"] for r in D["rows"]])
    th = np.array([r["threshold_uA"] for r in D["rows"]])
    fig, a = plt.subplots(figsize=(6, 4.2))
    xx = np.logspace(np.log10(15), np.log10(1200), 200)
    for i, (off, c, mk) in enumerate(((0.0, BLUE, "o"), (10.0, GREY, "s"), (20.0, "#8a8a8a", "^"))):
        f = D["fits"][str(off)]
        a.loglog(pw, th[:, i], mk, color=c, ms=7, label=f"{off:g} µm offset", zorder=3)
        a.loglog(xx, f["weiss_rheobase_uA"] * (1 + f["weiss_chronaxie_us"] / xx), color=c, lw=1.6)
    f0 = D["fits"]["0.0"]
    a.axvspan(50, 100, color=LIGHT, alpha=0.35, lw=0)
    a.text(52, 30, "Ranck 1975\nmyelinated\n50–100 µs", fontsize=10, color=BLUE)
    a.axhline(f0["weiss_rheobase_uA"], color=BLUE, lw=0.8, ls=":")
    a.axvline(f0["weiss_chronaxie_us"], color=BLUE, lw=0.8, ls=":")
    a.text(105, 0.55, f"dotted lines: chronaxie {f0['weiss_chronaxie_us']:.1f} µs,\nrheobase {f0['weiss_rheobase_uA']:.2f} µA (0 µm)", fontsize=11, color=BLUE)
    a.set_xlabel("pulse width (µs)")
    a.set_ylabel("threshold current (µA)")
    a.set_ylim(0.5, 60)
    a.legend(frameon=False, fontsize=11, loc="upper right")
    title(fig, "Strength–duration curve over the pad",
          "SIMULATED, Weiss fit (lines), R² 0.99. Unmyelinated model; Ranck range is myelinated, "
          "plausibility only.")
    save(fig, "B6_strength_duration.png")


# B7 -------------------------------------------------------------------------
def b7():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import maxone
    p = maxone.PROVISIONAL
    sxy = maxone.electrode_xy(*p["stim_col_row"])
    x, y, z = maxone.build_grid(p["chip"], sxy, p["depth_m"], p["well_half_width_m"])
    n = len(x) * len(y) * len(z)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 4.2), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.3))
    um, mm = 1e6, 1e3
    W, H = p["well_half_width_m"], p["depth_m"]
    ax_, _ = maxone.array_extent(p["chip"])
    # (a) whole well cross-section (x-z through the pad), every grid line
    for xi in x:
        a.plot([xi * mm, xi * mm], [0, H * mm], color=LIGHT, lw=0.25)
    for zi in z:
        a.plot([-W * mm, W * mm], [zi * mm, zi * mm], color=LIGHT, lw=0.25)
    a.add_patch(Rectangle((-W * mm, -0.35), 2 * W * mm, 0.35, color="#c9ccd1"))
    a.add_patch(Rectangle((-ax_ * mm, -0.06), 2 * ax_ * mm, 0.06, color=GREY))
    a.add_patch(Rectangle((-W * mm, H * mm), 2 * W * mm, 0.25, color=BLUE))
    a.text(0, H * mm + 0.45, "return: grounded top plate", ha="center", fontsize=11, color=BLUE)
    a.text(0, -0.75, "chip (insulating) + electrode array", ha="center", fontsize=11, color=GREY)
    a.text(-W * mm + 0.3, H * mm / 2, "saline\nσ = 1.5 S/m", fontsize=11, color="#222")
    a.set_xlim(-W * mm - 0.2, W * mm + 0.2); a.set_ylim(-1.1, H * mm + 0.9)
    a.set_xlabel("x (mm)"); a.set_ylabel("height (mm)")
    a.set_title("19 mm well, 3.5 mm fluid", fontsize=13)
    # (b) zoom on the stimulating pad
    px, py = maxone.CHIPS[p["chip"]]["pad_x"], maxone.CHIPS[p["chip"]]["pad_y"]
    Z = 25e-6
    xs = x[np.abs(x - sxy[0]) < 2.2 * PITCH * 1e-6]
    zs = z[z < Z]
    for xi in xs:
        b.plot([(xi - sxy[0]) * um] * 2, [0, Z * um], color=LIGHT, lw=0.5)
    for zi in zs:
        b.plot([xs[0] - sxy[0], xs[-1] - sxy[0]], [zi * um, zi * um], color=LIGHT, lw=0.5) if False else \
            b.plot([(xs[0] - sxy[0]) * um, (xs[-1] - sxy[0]) * um], [zi * um, zi * um], color=LIGHT, lw=0.5)
    b.add_patch(Rectangle((-2.2 * PITCH, -2.5), 4.4 * PITCH, 2.5, color="#c9ccd1"))
    for k in (-2, -1, 0, 1, 2):
        b.add_patch(Rectangle((k * PITCH - px * um / 2, -0.8), px * um, 0.8,
                              color=RED if k == 0 else GREY))
    b.text(0, -5.5, "stimulating pad", ha="center", fontsize=11, color=RED)
    b.set_xlim(-2.2 * PITCH, 2.2 * PITCH); b.set_ylim(-7, Z * um)
    b.set_xlabel("x (µm)"); b.set_ylabel("height (µm)")
    b.set_title("zoom: cells < 1 µm at the pad", fontsize=13)
    title(fig, "The model: a MaxOne well, meshed",
          f"Solver grid ({len(x)}×{len(y)}×{len(z)} = {n / 1e6:.1f} M cells), graded from "
          f"{min(np.diff(x)) * um:.2f} µm at the pad to 0.5 mm far away. Section through the pad.")
    save(fig, "B7_model_geometry_mesh.png")


if __name__ == "__main__":
    for f in (b1, b2, b3, b4, b5, b6, b7):
        f()
