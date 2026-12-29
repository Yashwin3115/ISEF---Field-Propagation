"""Judge feedback (Dec 14, 2026): R^2 of the solver against known exact
curves, and the Aim 3 disk-vs-point threshold ratio at every axon offset.
Uses committed results only (no new simulation). SIMULATED data.

  1. Point source in a cube (results/step7_x2.json): solver vs I/(4 pi sigma r).
  2. MaxOne layer, top-plate return (results/runs/space_constant/profiles.csv):
     solver vs the exact layer series (method of images, Bessel K0 sum).
  3. Universal decay 2h/pi: exponential fit to the solver's far tail
     (r/h 1.2-3.6, h = 1 mm): R^2 of the fit, fitted length / (2h/pi).
     The exact series itself gives the same ratio in that window (shown).
  4. Aim 3 (results/runs/aim3_ais_main/summary.json): threshold with the
     solved disk field vs with the point-source shortcut, per sideways
     offset of the axon (0-30 um), and the grid-refined ratio over the pad.

    python runs/stats_solver_aim3.py
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import k0

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "stats" / "solver_aim3"


def r2(obs, pred):
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    return float(1 - ((obs - pred) ** 2).sum() / ((obs - obs.mean()) ** 2).sum())


def profiles():
    with open(RES / "runs/space_constant/profiles.csv") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for c in rows[0]:
        v = []
        for r in rows:
            try:
                v.append(float(r[c]))
            except (ValueError, TypeError):
                v.append(np.nan)
        out[c] = np.array(v)
    return out


def layer_series(r, h, sigma=1.5, M=4000):
    m = np.arange(M)[:, None]
    return (1 / (np.pi * sigma * h)) * k0((m + 0.5) * np.pi * np.asarray(r)[None, :] / h).sum(0)


def main():
    out = {"label": "SIMULATED; committed results only; analysis added Dec 2026 on judge request"}
    S7 = json.loads((RES / "step7_x2.json").read_text())
    a, e = np.array(S7["phi_axis_mV"]), np.array(S7["phi_exact_mV"])
    out["point_source"] = {"n_points": int(len(a)), "R2_linear": r2(a, e), "R2_log": r2(np.log10(a), np.log10(e)),
                           "max_rel_error": float(np.max(np.abs(a / e - 1)))}

    P = profiles()
    G, X = P["G_ohm_top_plate"], P["layer_exact_top_plate_ohm"]
    ok = np.isfinite(G) & np.isfinite(X)
    out["layer_top_plate"] = {"n_points": int(ok.sum()), "R2_linear": r2(G[ok], X[ok]),
                              "R2_log": r2(np.log10(G[ok]), np.log10(X[ok])),
                              "max_rel_error": float(np.max(np.abs(G[ok] / X[ok] - 1)))}

    h, sigma = 1.0e-3, 1.5                      # the 1 mm fluid height reaches r/h = 3.8 on the profile
    r = P["distance_um"] * 1e-6
    G1 = P["G_ohm_medium_height_1.0_mm_top_plate"]
    X = layer_series(r, h, sigma)
    x = r / h
    w = np.isfinite(G1) & (x >= 1.2) & (x <= 3.6)
    y = np.log(G1[w] * sigma * r[w])
    A = np.vstack([np.ones(w.sum()), x[w]]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    lam_fit = -h / coef[1]
    ye = np.log(X[w] * sigma * r[w]); ce, *_ = np.linalg.lstsq(A, ye, rcond=None)
    out["two_h_over_pi"] = {"fluid_height_mm": 1.0, "window_r_over_h": [1.2, 3.6], "n_points": int(w.sum()),
                            "R2_exponential_fit": r2(y, A @ coef),
                            "fitted_length_over_2h_pi": float(lam_fit / (2 * h / np.pi)),
                            "exact_series_same_window_over_2h_pi": float((-h / ce[1]) / (2 * h / np.pi)),
                            "note": "the pure 2h/pi law is the far limit; in this finite window the exact series itself gives a length ~1.17 x 2h/pi, and the solver matches the exact series to 0.1%"}

    S = json.loads((RES / "runs/aim3_ais_main/summary.json").read_text())
    offs = S["settings"]["offsets_um"]
    full = np.array(S["headline"]["AIS | full"]["threshold_mV"]); point = np.array(S["headline"]["AIS | point"]["threshold_mV"])
    out["aim3_by_offset"] = [{"offset_um": o, "threshold_solved_mV": float(f), "threshold_point_mV": float(p),
                              "ratio_solved_over_point": float(f / p)} for o, f, p in zip(offs, full, point)]
    out["aim3_over_pad_refined_ratio"] = S["refinement_over_pad"]["AIS | dx | ratio full/point"]
    out["aim3_note"] = ("The ~5x gap is directly over the pad (offset 0), where the point formula blows up; "
                        "5-30 um to the side the shortcut is within ~5-20% and slightly ABOVE the solved threshold. "
                        "Six offsets are too few for a meaningful test, so they are reported as a table.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
