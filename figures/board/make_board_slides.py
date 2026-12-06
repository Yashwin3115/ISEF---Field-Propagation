"""Render the digital board (main 4-column slide + extra slide) as PNGs.

Mirrors the school template: black title bar, grey project-number bar,
4 columns of grey headers with a blue underline over light-grey boxes.
All figures are the PNGs in this folder; all text is from committed results.
Run: .venv/bin/python figures/board/make_board_slides.py
"""
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, DPI = 20.0, 11.25, 200
BLACK, TAN, BAR, HEAD, BOX, BLUE = "#000000", "#e0a96d", "#7f7f7f", "#595959", "#ececec", "#2a6fdb"

TITLE = ("Analytically Verified Finite-Volume Modeling of Stimulation Fields and Axonal Activation "
         "in High-Density Microelectrode Arrays, with Implications for Quantum Sensing")

TEXT = {
    "Problem / Question": [
        "When a chip electrode stimulates neurons, a huge stimulus artifact hides the neurons' responses. "
        "Textbooks predict it with a point-source formula, φ = I/(2πσr).",
        "How accurate is that formula on a 26,400-electrode chip? Can a full 3D model do better at predicting "
        "the artifact, which axons fire, and the magnetic field a quantum sensor would see?"],
    "Hypothesis": [
        "• H1: Our 3D model beats the point source, most over the pad and far away; with a top-plate return the "
        "voltage decays with length 2h/π.",
        "• H2: Subtracting the physics-predicted artifact recovers spikes sooner, with fewer calibration pulses.",
        "• H3: Both models pick the same axons, but the point source gets the firing dose wrong.",
        "• H4: The magnetic artifact is relatively smaller than the electric one (favouring quantum NV sensors)."],
    "Materials & Methods": [
        "• Python 3D finite-volume solver (multigrid, up to 5.6 million cells)",
        "• MaxOne chip: 26,400 electrodes, 17.5 µm pitch, real pad size, 3 return paths",
        "• Hodgkin–Huxley-type mammalian axon at 37 °C (Mainen–Sejnowski)",
        "• Checked against exact solutions; 67 automated tests",
        "• Predictions git-tagged before any data was seen",
        "• Tested on published recordings (Mena et al.)",
        "• Biot–Savart magnetic model for NV-diamond sensors"],
    "Background Research": [
        'High-density microelectrode arrays (HD-MEAs) put thousands of tiny electrodes on one chip, so scientists can both stimulate neurons and record their responses. This is the basis of retinal implants, brain–computer interfaces and closed-loop brain stimulators.',
        "The problem is the stimulus artifact: each pulse creates a voltage on nearby electrodes that is far larger than a neuron's signal, hiding the response in the first few milliseconds. Today labs either throw that time away (blanking) or learn the artifact from many repeated pulses.",
        'To predict the voltage, most studies use a textbook point-source formula, and they predict which neurons fire with a shortcut called the activating function. Both ignore the real electrode size, the chip surface and where the current returns, so their accuracy on modern chips is unknown.',
        'Quantum sensors (NV centres in diamond) can now measure the tiny magnetic fields of firing neurons. That raises a new question: does a stimulus disturb a magnetic sensor less than it disturbs an electrode?'],
    "Observations": [
        "• The point source is within ~1% of our model near the pad, then off by up to 33% far away.",
        "• Over the pad, the point source says an axon fires at about ¼ of the real dose (~4.1×).",
        "• Every fluid height collapses onto one curve (spread 0.28%).",
        "• The stimulus magnetic field (93 nT) is ~4,500× an axon's field (21 pT).",
        "• On real recordings, the artifact fell off much faster than predicted."],
    "Data Analysis / Statistics": [
        "• Solver vs exact solutions: errors 0.2–0.9%; grid uncertainty 1.3–1.8%",
        "• Point-source error: <1% at 1–5 pitches, 33% at 100 pitches",
        "• Dose ratio over the pad converged: 3.71 → 4.11 → 4.09",
        "• Spike detection F1 at SNR 25: physics 0.90 vs SALPA 0.33",
        "• Activating-function shortcut: only 8 of 79 within ±20%",
        "• Real data (pre-registered): failed on magnitude (3.9% in band) but rank order partly right "
        "(correlation up to 0.88)"],
    "Conclusion": [
        "• The point-source formula works near the electrode but fails far away and over the pad.",
        "• H1–H3 are supported in simulation. H4 is not: magnetic fields don't cancel (Ampère's law).",
        "• Our pre-registered test on real recordings failed: real artifacts fall off faster than conduction "
        "alone predicts, and we report that honestly."],
    "Applications": [
        "• Better stimulation settings for retinal implants and closed-loop brain stimulators",
        "• Fewer calibration pulses needed to remove artifacts",
        "• Avoiding dose mistakes when choosing stimulation strength",
        "• Design rules for future quantum (NV) neural sensors"],
    "Future Research": [
        "• Saline tank (phantom) experiments to test the model directly",
        "• Find why real artifacts fall off faster (referencing, amplifier recovery)",
        "• NV sensing: the direction trick cuts the artifact ratio from ~1,100 to ~3.4, but needs ~215,000 "
        "stimuli with today's sensors"],
}

# column -> list of (header, kind, payload, relative height)
COLUMNS = [
    [("Problem / Question", "text", None, 0.9), ("Hypothesis", "text", None, 1.15),
     ("Materials & Methods", "text", None, 1.15), ("Background Research", "text", None, 0.95)],
    [("Data", "img", "T1_results_summary_table.png", 1.15), ("Photos", "img", "D1_array_and_artifact_schematic.png", 1.15),
     ("Observations", "text", None, 1.0)],
    [("Photos", "img", "B7_model_geometry_mesh.png", 1.0), ("Charts", "img", "C1_aim2_artifact_removal_F1.png", 1.0),
     ("Graphs", "img", "B3_threshold_4x.png", 1.0)],
    [("Data Analysis / Statistics", "text", None, 1.2), ("Conclusion", "text", None, 1.0),
     ("Applications", "text", None, 0.8), ("Future Research", "text", None, 0.85)],
]


def fit_text(fig, x, y, w, h, paras, start=11.0, minsize=6.0):
    """Wrap paragraphs into the box (figure fractions) and shrink until it fits."""
    r = fig.canvas.get_renderer()
    wpx, hpx = w * W * DPI, h * H * DPI
    size = start
    while True:
        cw = size * 0.5 * DPI / 72  # mean char width in px (approx)
        ncol = max(10, int(wpx / cw))
        lines = []
        for p in paras:
            ind = "   " if p.startswith("•") else ""
            lines += textwrap.wrap(p, ncol, subsequent_indent=ind) + [""]
        t = fig.text(x, y, "\n".join(lines[:-1]), fontsize=size, va="top", ha="left", linespacing=1.25)
        bb = t.get_window_extent(r)
        if (bb.height <= hpx and bb.width <= wpx) or size <= minsize:
            return t
        t.remove()
        size -= 0.25


def place_img(fig, x, y, w, h, path):
    img = plt.imread(os.path.join(HERE, path))
    ih, iw = img.shape[:2]
    box_ar = (w * W) / (h * H)
    if iw / ih > box_ar:
        ww, hh = w, w * W / (iw / ih) / H
    else:
        hh, ww = h, h * H * (iw / ih) / W
    a = fig.add_axes([x + (w - ww) / 2, y + (h - hh) / 2, ww, hh])
    a.set_zorder(5)
    a.imshow(img, interpolation="lanczos")
    a.axis("off")


def frame(fig, title_text, sub):
    fig.add_artist(Rectangle((0, 0.9), 1, 0.1, color=BLACK, transform=fig.transFigure))
    fig.text(0.5, 0.95, title_text, color=TAN, fontsize=19, weight="bold", ha="center", va="center",
             wrap=False)
    fig.add_artist(Rectangle((0, 0.87), 1, 0.03, color=BAR, transform=fig.transFigure))
    fig.text(0.5, 0.885, sub, color="white", fontsize=12, ha="center", va="center")


def header(fig, x, y, w, label, hh=0.032):
    fig.add_artist(Rectangle((x, y - hh), w, hh, color=HEAD, transform=fig.transFigure))
    fig.add_artist(Rectangle((x, y - hh - 0.004), w, 0.004, color=BLUE, transform=fig.transFigure))
    fig.text(x + w / 2, y - hh / 2, label, color="white", fontsize=13, weight="bold", ha="center", va="center")
    return y - hh - 0.004


def main_slide():
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor="white")
    fig.canvas.draw()
    t = textwrap.fill(TITLE, 120)
    frame(fig, t, "Scienteer Project #  ______")
    m, gap, top, bottom, vgap = 0.012, 0.012, 0.855, 0.012, 0.010
    cw = (1 - 2 * m - 3 * gap) / 4
    for ci, col in enumerate(COLUMNS):
        x = m + ci * (cw + gap)
        hdr = 0.036
        avail = top - bottom - len(col) * hdr - (len(col) - 1) * vgap
        tot = sum(s[3] for s in col)
        y = top
        for head, kind, payload, rel in col:
            y = header(fig, x, y, cw, head)
            bh = avail * rel / tot
            fig.add_artist(Rectangle((x, y - bh), cw, bh, color=BOX, transform=fig.transFigure))
            pad = 0.006
            if kind == "text":
                fit_text(fig, x + pad, y - pad * 1.6, cw - 2 * pad, bh - 2.6 * pad, TEXT[head])
            else:
                place_img(fig, x + pad, y - bh + pad * 1.6, cw - 2 * pad, bh - 3.2 * pad, payload)
            y -= bh + vgap
    out = os.path.join(HERE, "BOARD_main.png")
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("wrote BOARD_main.png")


def extra_slide():
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor="white")
    fig.canvas.draw()
    frame(fig, "Extra Slide: More results", "Scienteer Project #  ______")
    cells = [("B1_voltage_vs_distance.png", None), ("C2_mena_predicted_vs_measured.png", None),
             ("S1_github_tags.png", "Pre-registered: each prediction was tagged on GitHub BEFORE we compared it "
              "with data (provisional-prediction-v1 Nov 10; aim3-criteria-v1 Dec 2; mena-prediction-v1 and "
              "v1.1 Dec 5)."),
             ("C3_magnetic_vs_electric_artifact.png", None), ("C4_nv_feasibility.png", None),
             ("S2_code_nv_uses.png", "Our code (Python): the NV-sensor math in src/nv_uses.py, one module of "
              "the solver we wrote and tested.")]
    m, gap, top, bottom = 0.012, 0.010, 0.857, 0.075
    cw = (1 - 2 * m - 2 * gap) / 3
    ch = (top - bottom - gap) / 2
    for k, (f, cap) in enumerate(cells):
        r, c = divmod(k, 3)
        x = m + c * (cw + gap)
        y = top - (r + 1) * ch - r * gap
        fig.add_artist(Rectangle((x, y), cw, ch, color=BOX, transform=fig.transFigure))
        if cap:
            fit_text(fig, x + 0.008, y + 0.085, cw - 0.016, 0.075, [cap], start=13)
            place_img(fig, x + 0.008, y + 0.095, cw - 0.016, ch - 0.105, f)
        else:
            place_img(fig, x + 0.005, y + 0.006, cw - 0.01, ch - 0.012, f)
    fig.add_artist(Rectangle((m, 0.012), 1 - 2 * m, 0.05, color=BOX, transform=fig.transFigure))
    fig.text(0.5, 0.037, "Sources: all simulations are ours. Recordings: Mena et al., gomena/spike_separation_artifacts "
             "(MIT licence). Magnetic benchmark: Barry et al. 2016, PNAS.\nAI assistance (Claude) was used for "
             "coding under our direction.", fontsize=12, ha="center", va="center", linespacing=1.3)
    fig.savefig(os.path.join(HERE, "BOARD_extra_slide.png"), dpi=DPI, facecolor="white")
    plt.close(fig)
    print("wrote BOARD_extra_slide.png")


if __name__ == "__main__":
    main_slide()
    extra_slide()
