"""Row of electrodes under a grounded plate: closed formula vs our solver.

    python runs/row_formula.py            (seconds; no new field solve)

Uses the solver profiles already saved by runs/space_constant.py (one pad,
top-plate return, 1-220 pitches). By superposition, a row's total is twice the
sum of that profile; beyond 220 pitches the exact layer series fills in, and the
share it supplies is reported. This is a check of theory against simulation,
made after the profiles existed -- not a blind prediction and not a measurement.

OUTPUT  results/runs/row_formula/summary.json, figures/runs/row_formula/row_formula.png
"""
import sys
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from layer_theory import (layer_images, layer_series, decay_length, row_voltage, row_voltage_alternating, row_direct)

PITCH, SIGMA = 17.5e-6, 1.5          # as in the saved space_constant run
PROFILES = ROOT / "results" / "runs" / "space_constant" / "profiles.csv"
COLUMNS = {1.0: "G_ohm_medium_height_1.0_mm_top_plate", 2.0: "G_ohm_medium_height_2.0_mm_top_plate",
           3.5: "G_ohm_top_plate", 5.0: "G_ohm_medium_height_5.0_mm_top_plate"}


def solver_profiles():
    rows = list(csv.DictReader(open(PROFILES)))
    if [int(r["distance_pitches"]) for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("profiles.csv must list every pitch from 1 upward")
    return {h: np.array([float(r[c]) for r in rows]) for h, c in COLUMNS.items()}


def solver_rows():
    out = []
    for hmm, g in solver_profiles().items():
        h = hmm * 1e-3
        n = np.arange(len(g) + 1, int(25 * h / PITCH) + 1)
        tail = layer_series(n * PITCH, h, SIGMA).sum()
        total, formula = 2 * (g.sum() + tail), row_voltage(PITCH, h, SIGMA)
        out.append({"h_mm": hmm, "formula_ohm": float(formula), "solver_ohm": float(total),
                    "solver_over_formula_minus_1": float(total / formula - 1),
                    "share_from_theory_beyond_profile": float(tail / (g.sum() + tail))})
    return out


def main():
    res, fig_dir = (ROOT / d / "runs" / "row_formula" for d in ("results", "figures"))
    res.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    rows, h = solver_rows(), 3.5e-3
    same, alt = row_voltage(PITCH, h, SIGMA), row_voltage_alternating(PITCH, h, SIGMA)
    summary = {
        "status": "theory vs simulation; not a measurement, not a blind prediction",
        "settings": {"pitch_um": PITCH * 1e6, "sigma_S_per_m": SIGMA},
        "solver_vs_formula": rows,
        "h_3.5_mm": {"decay_length_um": decay_length(h) * 1e6,
                     "one_neighbour_ohm": float(layer_series(PITCH, h, SIGMA)[0]),
                     "same_sign_row_ohm": float(same), "alternating_row_ohm": float(alt),
                     "share_of_endless_row_by_neighbours_each_side":
                         {str(n): row_direct(PITCH, h, SIGMA, n) / same for n in (16, 50, 110, 220, 1000)}}}
    (res / "summary.json").write_text(json.dumps(summary, indent=2))
    for v in rows:
        print(f"h {v['h_mm']} mm: solver vs formula {v['solver_over_formula_minus_1']:+.2%} "
              f"({v['share_from_theory_beyond_profile']:.2%} from theory beyond the profile)")
    print(f"h 3.5 mm: same-sign row {same:.0f} ohm, alternating {alt:.0f} ohm")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A, B, INK = "#6d3fc4", "#d9661f", "#2b2340"
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    exact = layer_series(2.0, 1.0, 1.0)[0]
    n = np.unique(np.geomspace(1, 1000, 40).astype(int))
    a1.loglog(n, [abs(layer_images(2.0, 1.0, 1.0, k)[0] / exact - 1) * 100 for k in n], color=B, lw=2,
              label="adding mirror images")
    a1.loglog([1, 2, 3], [abs(layer_series(2.0, 1.0, 1.0, terms=k)[0] / exact - 1) * 100 for k in (1, 2, 3)], "o-",
              color=A, lw=2, ms=8, label="after the flip (K₀ terms)")
    a1.set_xlabel("terms added (image pairs, or K₀ terms)"); a1.set_ylabel("error in the voltage (%)")
    a1.set_title("One electrode, at distance r = 2h", loc="left", fontsize=13, weight="bold")
    h1, g = 1e-3, solver_profiles()[1.0]
    m = np.arange(1, 1001)
    a2.semilogx(m, 2 * np.cumsum(1 / (2 * np.pi * SIGMA * m * PITCH)) / 1e3, color=B, lw=2, label="no plate (1/r)")
    a2.semilogx(m, 2 * np.cumsum(layer_series(m * PITCH, h1, SIGMA)) / 1e3, color=A, lw=2, label="with plate, exact series")
    k = np.unique(np.geomspace(1, len(g), 16).astype(int))
    a2.semilogx(k, 2 * np.cumsum(g)[k - 1] / 1e3, "o", color=A, mec="white", ms=9, label="our 3D solver")
    a2.axhline(row_voltage(PITCH, h1, SIGMA) / 1e3, color=INK, lw=1.3, ls="--", label="row formula")
    a2.set_ylim(0, 100)
    a2.set_xlabel("electrodes switched on, each side"); a2.set_ylabel("total voltage per current (kΩ)")
    a2.set_title("Row of electrodes 17.5 µm apart, h = 1 mm", loc="left", fontsize=13, weight="bold")
    for a in (a1, a2):
        a.grid(color="#eeeaf5", lw=.8); a.legend(frameon=False, fontsize=11)
    fig.savefig(fig_dir / "row_formula.png", dpi=170)


if __name__ == "__main__":
    main()
