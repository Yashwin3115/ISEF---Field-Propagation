"""Predicted spatial decay ("space constant") of the stimulus-evoked potential
across the MaxOne array -- numbers and figures for the report to Dr. Muller
(Hub, Nov 29-30, Deliverable 1). The students write the prose; this script
writes the numbers, the figures and a factual outline.

    python runs/space_constant.py            (~30-45 min, ~4.5 GB)
    python runs/space_constant.py --quick    (coarse grids, testing only)

WHAT IS COMPUTED
  One stimulating pad, current mode (the field per ampere, phi/I, in ohms),
  potential relative to the return, sampled on the chip surface along the
  electrode row through the pad, 1 to 220 electrode pitches (17.5 um).
    centre pad (110, 60): electrodes out to 109 pitches; beyond the array edge
        the field is sampled on the bare substrate (no electrodes there).
    end pad (5, 60): real electrodes out to 214 pitches.
  Every distance also gets the point source on an insulating plane,
  I / (2 pi sigma r), plain and referenced (minus its mean over the return
  surface, which is what a measurement relative to the return sees).

DECAY, THREE WAYS
  (a) local log-slope d ln phi / d ln r (a point source gives exactly -1);
  (b) best-fit exponential space constant lambda in fixed windows
      (1-10, 10-50, 50-100, 100-200 pitches), with R^2 and the largest log
      residual. In a homogeneous conductor the decay is a POWER LAW, so the
      fitted lambda grows with the window (for 1/r it is about the mean
      distance of the window) -- it is not a property of the medium.
      The one exception is the top-plate return: a fluid layer of height h
      with an insulating floor and a grounded top has a true exponential tail,
      phi ~ K0(pi r / 2h), lambda = 2h/pi (exact series below).
  (c) distances where phi falls to 1/e and to 10% of its value at the
      nearest neighbour (1 pitch). Point source: e and 10 pitches.

HEIGHT SWEEP AND COLLAPSE (Dec 5, item 11, P3)
  Top-plate return at h = 1, 2, 3.5, 5 mm. The exact layer solution makes
  phi sigma r a function of r/h only, so every height collapses onto one
  curve when plotted against r/h, with the exponential tail
  exp(-pi r / 2h) (decay length 2h/pi) far out. Reported: the collapse
  figure, the solver's deviation from the exact layer series at EVERY
  height (the layer-series test, now at more than one height), and the tail
  decay length fitted over r/h = 1.5-3 (where the lowest mode dominates)
  against 2h/pi, for the heights whose tail lies on the sampled row.

SENSITIVITY
  return (top_plate, well_wall, periphery: the plausible set, all ASSUMED);
  medium height 2.0 / 3.5 / 5.0 mm; conductivity (phi ~ 1/sigma exactly,
  lambda unchanged -- one run shows it); pad 5 x 9 um (default) vs
  8.75 x 12 um; interface on / off (the interface is a lumped series
  capacitor, so it changes the current, not the spatial shape -- the
  normalized decay is identical by construction; only the amplitude changes).

GRID UNCERTAINTY
  Base cases (small pad, three returns, centre pad) on three grids
  (uncertainty.LEVELS); GCI (Celik 2008) where the grids converge steadily,
  otherwise the spread across the grids.

OUTPUT  results/runs/space_constant/{summary.json, profiles.csv, table.csv, outline.md}
        figures/runs/space_constant/{decay.png, local_slope.png}
"""
import sys
import json
import time
from pathlib import Path
import numpy as np
from scipy.special import k0

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from maxone import (transfer_run, CHIPS, PITCH, PROVISIONAL, electrode_xy, return_mask, array_extent,
                    RING_GAP, um, mm)
from electrodes import interpolate_at
from interface import capacitance_from_impedance, pulse_summary
from uncertainty import LEVELS, grid_settings, uncertainty_of

QUICK = "--quick" in sys.argv
NAME = "space_constant_quick" if QUICK else "space_constant"
OUT = ROOT / "results" / "runs" / NAME
FIG = ROOT / "figures" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SMALL, LARGE = "MaxOne (5x9, Ronchi 2019)", "MaxOne"
RETURNS = ["top_plate", "well_wall", "periphery"]
LEV = [4.0, 2.0 * 2 ** 0.5, 2.0] if QUICK else LEVELS
F1 = LEV[-1]                                         # finest level, used for the sensitivity runs
K = np.arange(1, 221)                                # distances, in pitches
WINDOWS = [(1, 10), (10, 50), (50, 100), (100, 200)]
AMP_V, PHASE_S, Z1K = 0.5, 200e-6, 450e3             # provisional pulse and electrode impedance
SIGMA = PROVISIONAL["sigma_S_per_m"]
t_start = time.time()


def run(chip=SMALL, ret="top_plate", depth=PROVISIONAL["depth_m"], sigma=SIGMA, stim=(110, 60), f=F1):
    sx, sy = electrode_xy(*stim)
    reach = K[-1] * PITCH + 0.1 * mm
    p = {"chip": chip, "return": ret, "depth_m": depth, "sigma_S_per_m": sigma, "stim_col_row": stim,
         "extra_x_zone_m": (sx, sx + reach)}
    r = transfer_run(p, verbose=False, **grid_settings(f))
    x, y, z = r["x_grid"], r["y_grid"], r["z_grid"]
    pts = np.column_stack([sx + K * PITCH, np.full(len(K), sy), np.zeros(len(K))])
    G = interpolate_at(r["phi_per_A"], x, y, z, pts)          # ohms (phi / I, relative to the return)
    # plain and referenced point source: mean of 1/(2 pi sigma |r - r_ret|) over the return surface
    m = return_mask(ret, x, y, z)
    wx, wy, wz = (np.gradient(a) for a in (x, y, z))
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    if ret == "top_plate":
        w = (wx[:, None, None] * wy[None, :, None] * np.ones_like(Z))[m]
    elif ret == "well_wall":
        W = np.zeros(m.shape)
        W[[0, -1], :, :] = (wy[None, :, None] * wz[None, None, :] * np.ones((2, 1, 1)))
        W[:, [0, -1], :] = (wx[:, None, None] * wz[None, None, :] * np.ones((1, 2, 1)))
        w = W[m]
    else:
        w = (wx[:, None, None] * wy[None, :, None] * np.ones_like(Z))[m]
    dist_ret = np.sqrt((X[m] - sx) ** 2 + (Y[m] - sy) ** 2 + Z[m] ** 2)
    ps_ret = float(np.sum(w / (2 * np.pi * sigma * dist_ret)) / np.sum(w))
    d = K * PITCH
    ps = 1 / (2 * np.pi * sigma * d)
    if ret == "periphery":                # beyond the ring the potential is that of the return itself: stop there
        d_ring = array_extent()[0] + RING_GAP - sx
        G = np.where(d < d_ring - 0.5 * PITCH, G, np.nan)
    out = {"G_ohm": G, "R_solution_ohm": r["R_solution_ohm"], "unknowns": r["grid"]["unknowns"],
           "point_ohm": ps, "point_referenced_ohm": ps - ps_ret, "point_at_return_ohm": ps_ret,
           "current_check": r["current_check"], "on_array": (stim[0] + K) <= 219}
    del r
    return out


def layer_exact(d, h, sigma, n_terms=4000):
    """Point source I = 1 on an insulating floor under a grounded top at height
    h (laterally unbounded): phi = (1 / (pi sigma h)) sum_m K0((m + 1/2) pi r / h)."""
    km = (np.arange(n_terms) + 0.5) * np.pi / h
    return np.array([np.sum(k0(km * r)) for r in d]) / (np.pi * sigma * h)


def describe(G, on_array=None):
    """Decay measures for one profile G(K)."""
    G = np.where(np.isfinite(G) & (G > 0), G, np.nan)
    lnG, lnr = np.log(G), np.log(K * 1.0)
    # local log-slope over a +-20% distance window (differencing one pitch at a time
    # against a 50 um grid would show the interpolation, not the physics)
    q, ok = 1.2, np.isfinite(lnG)
    lo_r, hi_r = np.maximum(K / q, K[0]), np.minimum(K * q, K[ok][-1] if ok.any() else K[-1])
    f_ = lambda rr: np.interp(np.log(rr), lnr[ok], lnG[ok])
    slope = np.where(ok & (hi_r > lo_r), (f_(hi_r) - f_(lo_r)) / (np.log(hi_r) - np.log(lo_r) + 1e-300), np.nan)
    n = G / G[0]
    def first_below(level):
        i = np.flatnonzero(np.nan_to_num(n, nan=np.inf) <= level)
        if not len(i):
            return None
        j = i[0]
        if j == 0:
            return 1.0
        # log-linear interpolation between the bracketing pitches
        a, b = np.log(n[j - 1]), np.log(n[j])
        return float(K[j - 1] + (np.log(level) - a) / (b - a))
    fits = {}
    for a, b in WINDOWS:
        s = (K >= a) & (K <= b) & np.isfinite(lnG)
        if s.sum() < 3:
            fits[f"{a}-{b}"] = None
            continue
        A = np.column_stack([np.ones(s.sum()), K[s] * PITCH])
        c, *_ = np.linalg.lstsq(A, lnG[s], rcond=None)
        res = lnG[s] - A @ c
        r2 = 1 - np.sum(res ** 2) / np.sum((lnG[s] - lnG[s].mean()) ** 2)
        lam = -1 / c[1] if c[1] < 0 else np.inf
        fits[f"{a}-{b}"] = {"lambda_um": float(lam / um), "lambda_pitches": float(lam / PITCH),
                            "R2": float(r2), "max_abs_log_residual": float(np.max(np.abs(res)))}
    return {"local_slope": slope, "normalized": n, "d_1_over_e_pitches": first_below(np.exp(-1)),
            "d_10pct_pitches": first_below(0.1), "exp_fits": fits,
            "slope_at": {str(k): float(slope[k - 1]) for k in (2, 5, 10, 20, 50, 100, 150, 200)}}


# ---------------------------------------------------------------- base cases, three grids
print(f"{'QUICK -- ' if QUICK else ''}grid levels {[round(f, 3) for f in LEV]}; distances 1-{K[-1]} pitches")
base = {}
for ret in RETURNS:
    rr = []
    for f in LEV:
        t0 = time.time()
        rr.append(run(ret=ret, f=f))
        print(f"  small pad, {ret:9s}, level {f:.3g}: {rr[-1]['unknowns']:,} unknowns, {time.time()-t0:.0f} s", flush=True)
    U = np.array([uncertainty_of([q["G_ohm"][i] for q in rr], [q["unknowns"] for q in rr])[0] for i in range(len(K))])
    base[ret] = {"fine": rr[-1], "by_level": [q["G_ohm"] for q in rr], "U_rel": U}

# ---------------------------------------------------------------- sensitivity, finest grid
sens = {}
def add(label, **kw):
    t0 = time.time()
    sens[label] = run(**kw)
    print(f"  {label:42s} {time.time()-t0:.0f} s", flush=True)

for ret in RETURNS:
    add(f"large pad 8.75x12 um | {ret}", chip=LARGE, ret=ret)
heights = [2.0 * mm, 5.0 * mm] if not QUICK else [5.0 * mm]
for h in heights:
    for ret in RETURNS:
        add(f"medium height {h/mm:.1f} mm | {ret}", ret=ret, depth=h)
add("medium height 1.0 mm | top_plate", ret="top_plate", depth=1.0 * mm)
add("sigma 1.2 S/m | top_plate", ret="top_plate", sigma=1.2)
for ret in RETURNS:
    add(f"end pad (5, 60) | {ret}", ret=ret, stim=(5, 60))

# ---------------------------------------------------------------- analysis
cases = {f"small pad 5x9 um | {ret}": base[ret]["fine"] for ret in RETURNS}
cases.update(sens)
desc = {k: describe(v["G_ohm"]) for k, v in cases.items()}
ps_desc = describe(base["top_plate"]["fine"]["point_ohm"])
h0 = PROVISIONAL["depth_m"]
lam_layer = 2 * h0 / np.pi
d_m = K * PITCH
exact = layer_exact(d_m, h0, SIGMA)
tp = base["top_plate"]["fine"]["G_ohm"]
far = (K >= 50) & (K <= 200)
exact_dev = float(np.max(np.abs(tp[far] / exact[far] - 1)))
near = K <= 20
exact_dev_near = float(np.max(np.abs(tp[near] / exact[near] - 1)))
# how much of the top-plate potential is the single exponential (lowest-mode) term
m0 = k0(np.pi * d_m / (2 * h0)) / (np.pi * SIGMA * h0)
m0_frac = {str(kk): float(m0[kk - 1] / exact[kk - 1]) for kk in (10, 25, 50, 100, 150, 200)}

# height sweep, collapse and the layer-series test at every height (item 11)
H_PROFILES = {1.0: sens["medium height 1.0 mm | top_plate"]["G_ohm"], 3.5: tp}
for h_ in heights:
    H_PROFILES[h_ / mm] = sens[f"medium height {h_/mm:.1f} mm | top_plate"]["G_ohm"]
H_PROFILES = dict(sorted(H_PROFILES.items()))
height_sweep = {}
for hmm, G in H_PROFILES.items():
    hh = hmm * mm
    ex = layer_exact(d_m, hh, SIGMA)
    useful = ex > 1e-3 * ex[0]                     # below that the solver's absolute error dominates
    dev = np.abs(G / ex - 1)
    rh = d_m / hh
    tail = (rh >= 1.5) & (rh <= 3.0) & np.isfinite(G) & (G > 0)
    lam_fit = None
    if tail.sum() >= 5:
        c, *_ = np.linalg.lstsq(np.column_stack([np.ones(tail.sum()), d_m[tail]]), np.log(G[tail]), rcond=None)
        lam_fit = float(-1 / c[1]) if c[1] < 0 else None
        ce, *_ = np.linalg.lstsq(np.column_stack([np.ones(tail.sum()), d_m[tail]]), np.log(ex[tail]), rcond=None)
        lam_exact_fit = float(-1 / ce[1])
    else:
        lam_exact_fit = None
    height_sweep[f"{hmm:.1f}"] = {
        "h_mm": hmm, "lambda_2h_over_pi_um": 2 * hh / np.pi / um,
        "lambda_fit_tail_um": None if lam_fit is None else lam_fit / um,
        "lambda_fit_over_2h_over_pi": None if lam_fit is None else lam_fit / (2 * hh / np.pi),
        "lambda_exact_series_same_window_over_2h_over_pi": None if lam_exact_fit is None
        else lam_exact_fit / (2 * hh / np.pi),
        "lambda_fit_over_exact_series_same_window": None if lam_fit is None else lam_fit / lam_exact_fit,
        "lambda_note": "an exponential fitted over r/h 1.5-3 is shorter than 2h/pi even for the exact layer: "
                       "K0's algebraic r^-1/2 factor adds 1/(2r) to the log-slope (about 0.88 x 2h/pi there)",
        "tail_window_r_over_h": [1.5, 3.0], "tail_points": int(tail.sum()),
        "solver_vs_layer_series_max_dev_1_20_pitches": float(np.nanmax(dev[:20])),
        "solver_vs_layer_series_max_dev_useful_range": float(np.nanmax(dev[useful])),
        "useful_range_pitches": [1, int(K[useful][-1])],
        "max_r_over_h_sampled": float(rh[-1])}
# collapse: phi sigma r vs r/h; spread across heights at common r/h (interpolated in log r/h)
grid_rh = np.geomspace(0.05, 3.0, 60)
coll = []
for hmm, G in H_PROFILES.items():
    rh = d_m / (hmm * mm); y = G * SIGMA * d_m
    ok = np.isfinite(y) & (y > 0)
    yi = np.exp(np.interp(np.log(grid_rh), np.log(rh[ok]), np.log(y[ok]), left=np.nan, right=np.nan))
    coll.append(np.where((grid_rh >= rh[ok][0]) & (grid_rh <= rh[ok][-1]), yi, np.nan))
coll = np.array(coll)
n_cov = np.sum(np.isfinite(coll), 0)
spread = np.where(n_cov >= 2, (np.nanmax(coll, 0) - np.nanmin(coll, 0)) / np.nanmean(coll, 0), np.nan)
exact_c = np.array([layer_exact(np.array([q]), 1.0, 1.0)[0] * q for q in grid_rh])   # h = 1, sigma = 1
collapse = {"r_over_h": grid_rh.tolist(), "relative_spread_across_heights": spread.tolist(),
            "max_relative_spread": float(np.nanmax(spread)), "median_relative_spread": float(np.nanmedian(spread)),
            "heights_mm": list(H_PROFILES), "exact_phi_sigma_r": exact_c.tolist(),
            "note": "spread includes the finite pad (matters at small r/h for the larger heights' near field "
                    "only through r) and the side walls 9.5 mm away (matter for the tallest layer)"}
print("height sweep (top plate): " + "; ".join(
    f"h {v['h_mm']:.1f} mm: vs layer series {v['solver_vs_layer_series_max_dev_useful_range']*100:.1f}% "
    f"(1-{v['useful_range_pitches'][1]} pitches)" + (f", tail lambda {v['lambda_fit_over_2h_over_pi']:.3f} x 2h/pi "
                                                        f"(exact series, same window: {v['lambda_exact_series_same_window_over_2h_over_pi']:.3f})"
                                                     if v["lambda_fit_over_2h_over_pi"] else "")
    for v in height_sweep.values()) + f"; collapse spread median {collapse['median_relative_spread']*100:.1f}%")

# sigma check: phi * sigma identical, lambda identical
sg = sens["sigma 1.2 S/m | top_plate"]["G_ohm"]
sigma_scaling_dev = float(np.max(np.abs(sg * 1.2 / (tp * SIGMA) - 1)))

# interface on / off (voltage-mode amplitude; the shape is unchanged)
amp = {}
for chip in (SMALL, LARGE):
    Rs = base["top_plate"]["fine"]["R_solution_ohm"] if chip == SMALL else sens["large pad 8.75x12 um | top_plate"]["R_solution_ohm"]
    C = capacitance_from_impedance(Z1K)
    on = pulse_summary(AMP_V, PHASE_S, Rs, C)["peak_current_A"]
    off = AMP_V / Rs                                   # a resistive load: the current follows the voltage, flat
    amp[chip] = {"R_solution_kOhm": Rs / 1e3, "I_peak_interface_on_uA": on * 1e6,
                 "I_plateau_interface_off_uA": off * 1e6,
                 "note": "interface on: the current is a spike at each voltage edge (largest at the "
                         "phase reversal); off: a flat current V/R during each phase"}

# ---------------------------------------------------------------- write numbers
rows = []
for k, v in cases.items():
    D = desc[k]
    row = {"case": k, "phi_1pitch_kOhm": float(v["G_ohm"][0] / 1e3), "d_1/e_pitches": D["d_1_over_e_pitches"],
           "d_10%_pitches": D["d_10pct_pitches"]}
    for w, fit in D["exp_fits"].items():
        row[f"lambda_{w}_pitches"] = None if fit is None else fit["lambda_pitches"]
        row[f"R2_{w}"] = None if fit is None else fit["R2"]
    for kk in ("2", "10", "50", "100", "200"):
        row[f"slope_at_{kk}"] = D["slope_at"][kk]
    rows.append(row)
row = {"case": "point source I/(2 pi sigma r)", "phi_1pitch_kOhm": float(base["top_plate"]["fine"]["point_ohm"][0] / 1e3),
       "d_1/e_pitches": ps_desc["d_1_over_e_pitches"], "d_10%_pitches": ps_desc["d_10pct_pitches"]}
for w, fit in ps_desc["exp_fits"].items():
    row[f"lambda_{w}_pitches"] = fit["lambda_pitches"]; row[f"R2_{w}"] = fit["R2"]
for kk in ("2", "10", "50", "100", "200"):
    row[f"slope_at_{kk}"] = ps_desc["slope_at"][kk]
rows.append(row)
keys = list(rows[0])
with open(OUT / "table.csv", "w") as fh:
    fh.write(",".join(keys) + "\n")
    for r_ in rows:
        fh.write(",".join("" if r_.get(c) is None else (f"{r_[c]:.6g}" if isinstance(r_[c], float) else str(r_[c]))
                          for c in keys) + "\n")
with open(OUT / "profiles.csv", "w") as fh:
    cols = ["distance_pitches", "distance_um", "on_array_centre_pad"]
    for ret in RETURNS:
        cols += [f"G_ohm_{ret}", f"grid_U_rel_{ret}"]
    cols += ["point_ohm", "layer_exact_top_plate_ohm"] + [f"G_ohm_{k.replace(' ', '_').replace('|', '').replace('__', '_')}" for k in sens]
    fh.write(",".join(cols) + "\n")
    for i, kk in enumerate(K):
        vals = [kk, kk * PITCH / um, int(base["top_plate"]["fine"]["on_array"][i])]
        for ret in RETURNS:
            vals += [base[ret]["fine"]["G_ohm"][i], base[ret]["U_rel"][i]]
        vals += [base["top_plate"]["fine"]["point_ohm"][i], exact[i]] + [sens[k]["G_ohm"][i] for k in sens]
        fh.write(",".join(f"{v:.6g}" for v in vals) + "\n")

agree = {}
for r in RETURNS:
    q = base[r]["fine"]
    dev = q["G_ohm"] / q["point_ohm"] - 1
    def beyond(level):
        i = np.flatnonzero(np.nan_to_num(np.abs(dev), nan=np.inf) > level)
        return int(K[i[0]]) if len(i) else None
    agree[r] = {"max_abs_dev_1_5_pitches": float(np.nanmax(np.abs(dev[:5]))),
                "first_pitch_dev_over_5pct": beyond(0.05), "first_pitch_dev_over_20pct": beyond(0.20),
                "dev_at": {str(kk): (None if not np.isfinite(dev[kk - 1]) else float(dev[kk - 1])) for kk in (1, 2, 5, 10, 50, 100)}}
summary = {
    "settings": {"pitch_um": PITCH / um, "distances_pitches": [int(K[0]), int(K[-1])], "levels": LEV,
                 "sigma_S_per_m": SIGMA, "medium_height_mm": h0 / mm, "default_pad": SMALL,
                 "pulse": {"amplitude_V": AMP_V, "phase_us": PHASE_S * 1e6, "Z_1kHz_ohm": Z1K},
                 "status": "PROVISIONAL settings (no lab confirmation); synthetic, not measured"},
    "cases": {k: {"phi_1pitch_ohm": float(v["G_ohm"][0]), "R_solution_ohm": float(v["R_solution_ohm"]),
                  "d_1_over_e_pitches": desc[k]["d_1_over_e_pitches"], "d_10pct_pitches": desc[k]["d_10pct_pitches"],
                  "exp_fits": desc[k]["exp_fits"], "local_slope_at": desc[k]["slope_at"],
                  "current_check": float(v["current_check"])} for k, v in cases.items()},
    "point_source": {"d_1_over_e_pitches": ps_desc["d_1_over_e_pitches"], "d_10pct_pitches": ps_desc["d_10pct_pitches"],
                     "exp_fits": ps_desc["exp_fits"]},
    "grid_uncertainty_rel": {ret: {"median": float(np.nanmedian(base[ret]["U_rel"])),
                                   "max": float(np.nanmax(base[ret]["U_rel"])),
                                   "at_1_10_100_200": [float(base[ret]["U_rel"][i - 1]) for i in (1, 10, 100, 200)]}
                             for ret in RETURNS},
    "top_plate_layer_check": {"lambda_2h_over_pi_um": lam_layer / um, "lambda_2h_over_pi_pitches": lam_layer / PITCH,
                              "single_exponential_term_fraction_of_phi": m0_frac,
                              "solver_vs_exact_series_max_dev_50_200_pitches": exact_dev,
                              "solver_vs_exact_series_max_dev_1_20_pitches": exact_dev_near,
                              "note": "exact series is laterally unbounded; the model's well has insulating "
                                      "side walls 9.5 mm away, and a finite pad instead of a point"},
    "sigma_scaling_max_dev": sigma_scaling_dev,
    "height_sweep_top_plate": height_sweep,
    "collapse_phi_sigma_r_vs_r_over_h": collapse,
    "model_vs_point_source": agree,
    "return_spread_rel": {str(kk): float((np.nanmax([base[r]["fine"]["G_ohm"][kk - 1] for r in RETURNS]) -
                                          np.nanmin([base[r]["fine"]["G_ohm"][kk - 1] for r in RETURNS])) /
                                         np.nanmean([base[r]["fine"]["G_ohm"][kk - 1] for r in RETURNS]))
                          for kk in (1, 2, 5, 10, 20, 50, 100, 150, 200)},
    "return_spread_note": "beyond about 115 pitches the periphery ring is behind the sampling line, so the "
                          "spread there is between the top-plate and well-wall returns only",
    "interface_amplitude": amp,
    "phi_at_500mV_mV": {ret: {"1_pitch_peak": float(base[ret]["fine"]["G_ohm"][0] * amp[SMALL]["I_peak_interface_on_uA"] * 1e-3),
                              "10_pitch_peak": float(base[ret]["fine"]["G_ohm"][9] * amp[SMALL]["I_peak_interface_on_uA"] * 1e-3),
                              "100_pitch_peak": float(base[ret]["fine"]["G_ohm"][99] * amp[SMALL]["I_peak_interface_on_uA"] * 1e-3)}
                        for ret in RETURNS},
    "saturation_comparison": "Shadmani et al. 2019: saturation within ~5 electrodes (67.5 um) without "
                             "suppression, on the 2048-channel dual-mode chip (13.5 um pitch), with its own "
                             "stimulation buffer and amplifier gain. Not the MaxOne; not a test of this "
                             "prediction (plan Part 3B models that chip). See results/runs/saturation/ for the "
                             "MaxOne saturation map under the assumed amplifier range.",
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))

# ---------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"top_plate": "#2a78d6", "well_wall": "#d6602a", "periphery": "#2a9d5c"}
fig, ax = plt.subplots(figsize=(7.4, 5.2), layout="constrained")
G3 = np.array([base[r]["fine"]["G_ohm"] for r in RETURNS])
ax.fill_between(K, G3.min(0) / 1e3, G3.max(0) / 1e3, color="0.85", lw=0, label="spread over the three returns")
for r in RETURNS:
    g = base[r]["fine"]["G_ohm"] / 1e3
    u = base[r]["U_rel"]
    ax.plot(K, g, color=COL[r], lw=1.8, label=f"model, {r.replace('_', ' ')} return")
    ax.fill_between(K, g * (1 - u), g * (1 + u), color=COL[r], alpha=0.25, lw=0)
ax.plot(K, base["top_plate"]["fine"]["point_ohm"] / 1e3, "k--", lw=1.2, label="point source on a plane, I/(2πσr)")
ax.plot(K, exact / 1e3, ":", color="k", lw=1.6, zorder=5,
        label="exact point source in a 3.5 mm layer (lies on the top-plate curve)")
ax.axvline(109, color="0.5", lw=0.8, ls="-.")
ax.text(112, np.nanmax(G3) / 1e3 * 0.5, "array edge\n(centre pad)", fontsize=7, color="0.4")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("distance from the stimulating pad (electrode pitches, 17.5 µm)")
ax.set_ylabel("potential per current, φ/I (kΩ)")
ax.set_title("Predicted decay across the MaxOne (5×9 µm pad, 3.5 mm medium, σ 1.5 S/m) -- PROVISIONAL", fontsize=9)
ax.grid(True, which="both", color="0.93", lw=0.5); ax.legend(frameon=False, fontsize=7.5)
fig.savefig(FIG / "decay.png", dpi=170)

fig, ax = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
for j, (hmm, G) in enumerate(H_PROFILES.items()):
    ax.plot(d_m / (hmm * mm), G * SIGMA * d_m, "o", ms=2.5, color=f"C{j}", label=f"solver, h = {hmm:.1f} mm")
ax.plot(grid_rh, exact_c, "k-", lw=1.2, label="exact layer series (any h)")
ax.plot(grid_rh, k0(np.pi * grid_rh / 2) * grid_rh / np.pi, "k--", lw=0.9,
        label="lowest mode only: tail ~ exp(−πr/2h), decay length 2h/π")
ax.plot(grid_rh, np.full_like(grid_rh, 1 / (2 * np.pi)), ":", color="0.5", lw=0.9, label="point source: φσr = 1/2π")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-4, 0.3)
ax.set_xlabel("r / h"); ax.set_ylabel("φ σ r / I  (dimensionless)")
ax.set_title("Top-plate return: every fluid height collapses onto one curve -- PROVISIONAL", fontsize=9)
ax.grid(True, which="both", color="0.93", lw=0.5); ax.legend(frameon=False, fontsize=7)
fig.savefig(FIG / "collapse.png", dpi=170)

fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
for r in RETURNS:
    ax.plot(K, desc[f"small pad 5x9 um | {r}"]["local_slope"], color=COL[r], lw=1.8, label=f"{r.replace('_', ' ')} return")
ax.plot(K, describe(exact)["local_slope"], ":", color="k", lw=1.6, zorder=5, label="exact layer series (top return)")
ax.axhline(-1, color="k", ls="--", lw=1.0, label="point source: -1 everywhere")
ax.plot(K, -np.pi * K * PITCH / (2 * h0), color="0.6", lw=0.8, ls="-.", label="pure exponential, λ = 2h/π (slope = −r/λ)")
ax.set_xscale("log"); ax.set_ylim(-6, 0.5)
ax.set_xlabel("distance (pitches)"); ax.set_ylabel("local log-slope  d ln φ / d ln r")
ax.set_title("How the decay departs from 1/r -- PROVISIONAL", fontsize=9)
ax.grid(True, which="both", color="0.93", lw=0.5); ax.legend(frameon=False, fontsize=7.5)
fig.savefig(FIG / "local_slope.png", dpi=170)

# ---------------------------------------------------------------- outline (facts only; students write the prose)
S = summary
def f2(v, n=1):
    return "n/a" if v is None else f"{v:.{n}f}"
L = []
L.append("# Space-constant report: factual outline (numbers from this run)\n")
L.append(f"Run: {NAME}, {time.strftime('%Y-%m-%d')}. Settings PROVISIONAL (no lab confirmation). Synthetic, not measured.\n")
L.append("## 1. Setup")
L.append(f"- MaxOne layout, 17.5 µm pitch; stimulating pad {SMALL} (default), 8.75 × 12 µm as sensitivity.")
L.append(f"- Medium height {h0/mm:.1f} mm, σ = {SIGMA} S/m, insulating chip surface; three plausible returns (top plate, well wall, periphery ring), all assumed.")
L.append("- Output: potential per unit current, φ/I, relative to the return, on the chip surface along the row through the pad.")
L.append("## 2. Main result: the decay is not one exponential")
for r in RETURNS:
    D = S["cases"][f"small pad 5x9 um | {r}"]
    fits = "; ".join(f"{w}: λ {f2(v['lambda_pitches'] if v else None)} pitches (R² {f2(v['R2'] if v else None, 3)})"
                     for w, v in D["exp_fits"].items())
    L.append(f"- {r}: φ/I at 1 pitch {D['phi_1pitch_ohm']/1e3:.2f} kΩ (= mV per µA); "
             f"falls to 1/e at {f2(D['d_1_over_e_pitches'], 2)} pitches and to 10% at {f2(D['d_10pct_pitches'], 1)} pitches; "
             f"local slope at 2/10/50/100 pitches: {D['local_slope_at']['2']:.2f} / {D['local_slope_at']['10']:.2f} / "
             f"{D['local_slope_at']['50']:.2f} / {D['local_slope_at']['100']:.2f}. Exponential fits: {fits}.")
P = S["point_source"]
L.append(f"- Point source for comparison: 1/e at {f2(P['d_1_over_e_pitches'], 2)} pitches, 10% at {f2(P['d_10pct_pitches'], 1)}; "
         "its fitted λ grows with the window (" + ", ".join(f"{w}: {v['lambda_pitches']:.1f}" for w, v in P["exp_fits"].items()) + " pitches).")
L.append("- So a single space constant is not defined for a homogeneous medium: near the pad the decay is close to 1/r (a power law).")
T = S["top_plate_layer_check"]
L.append(f"- Exception, top-plate return: a {h0/mm:.1f} mm layer with an insulating floor and grounded top has a true exponential tail, "
         f"λ = 2h/π = {T['lambda_2h_over_pi_um']:.0f} µm ({T['lambda_2h_over_pi_pitches']:.0f} pitches). It is reached only far out: the single "
         "exponential term is " + ", ".join(f"{v*100:.0f}% of φ at {k}" for k, v in T["single_exponential_term_fraction_of_phi"].items()) +
         " pitches, so an exponential fitted over a nearer window gives a shorter λ. Solver vs exact layer series: max deviation "
         f"{T['solver_vs_exact_series_max_dev_1_20_pitches']*100:.1f}% at 1-20 pitches, {T['solver_vs_exact_series_max_dev_50_200_pitches']*100:.1f}% "
         "at 50-200 pitches (the series has no side walls and a point instead of the pad).")
L.append("- Periphery return: the profile stops at the ring (about 115 pitches from the centre pad); beyond it the potential is that of the return.")
L.append("- Height sweep with the top-plate return (item 11): " + "; ".join(
    f"h {v['h_mm']:.1f} mm: solver vs exact layer series within {v['solver_vs_layer_series_max_dev_useful_range']*100:.1f}% "
    f"over 1-{v['useful_range_pitches'][1]} pitches" + (f", tail decay length {v['lambda_fit_tail_um']:.0f} µm = "
    f"{v['lambda_fit_over_2h_over_pi']:.3f} × 2h/π (exact layer series fitted the same way: "
    f"{v['lambda_exact_series_same_window_over_2h_over_pi']:.3f} × 2h/π)" if v["lambda_fit_tail_um"] else ", tail beyond the sampled row")
    for v in S["height_sweep_top_plate"].values()) + f". φσr against r/h collapses across heights (median spread "
    f"{S['collapse_phi_sigma_r_vs_r_over_h']['median_relative_spread']*100:.1f}%); figure collapse.png.")
L.append("## 3. Sensitivity")
sp = S["return_spread_rel"]
L.append("- Return arrangement, spread across the three: " + ", ".join(f"{k} pitches {v*100:.0f}%" for k, v in sp.items()) +
         " (" + S["return_spread_note"] + ").")
for k, v in S["cases"].items():
    if k.startswith("medium height") or k.startswith("large pad") or k.startswith("end pad") or k.startswith("sigma"):
        L.append(f"- {k}: 1/e at {f2(v['d_1_over_e_pitches'], 2)}, 10% at {f2(v['d_10pct_pitches'], 1)} pitches; "
                 f"φ/I at 1 pitch {v['phi_1pitch_ohm']*1e-3:.2f} mV/µA.")
L.append(f"- Conductivity: φ·σ identical within {S['sigma_scaling_max_dev']*100:.1e}% (φ scales as 1/σ; the shape and every λ are unchanged).")
a_ = S["interface_amplitude"][SMALL]
L.append(f"- Interface on/off: the normalized decay is identical by construction (lumped interface). Amplitude at 500 mV, 200 µs/phase: "
         f"interface on, peak current {a_['I_peak_interface_on_uA']:.1f} µA (spike at each edge); off, flat {a_['I_plateau_interface_off_uA']:.1f} µA. "
         "Not modelled: a distributed interface that redistributes current over the pad (would matter only within about one pad size).")
L.append("- Predicted peak artifact at 500 mV (interface on, instantaneous): " +
         "; ".join(f"{r}: {v['1_pitch_peak']:.0f} mV at 1 pitch, {v['10_pitch_peak']:.1f} mV at 10, {v['100_pitch_peak']:.2f} mV at 100"
                   for r, v in S["phi_at_500mV_mV"].items()) + ".")
L.append("## 4. Comparison")
for r, v in S["model_vs_point_source"].items():
    L.append(f"- Model vs point source I/(2πσr), {r}: largest difference over 1-5 pitches {v['max_abs_dev_1_5_pitches']*100:.1f}%; "
             f"difference first exceeds 5% at {v['first_pitch_dev_over_5pct'] or 'none within 220'} and 20% at "
             f"{v['first_pitch_dev_over_20pct'] or 'none within 220'} pitches.")
L.append("- " + S["saturation_comparison"])
L.append("## 5. Validation status (honest)")
L.append("- Solver verified against exact solutions (1D-3D, disk on an insulating plane, half-space far field), grid convergence with GCI, "
         "current conservation and reciprocity: automated test suite (43 tests as of Nov 30).")
g = S["grid_uncertainty_rel"]
L.append("- Grid uncertainty of these profiles: " + "; ".join(f"{r} median {v['median']*100:.2f}%, max {v['max']*100:.2f}%" for r, v in g.items()) +
         " (the periphery maximum is next to the ring, where φ itself goes to zero, so a relative uncertainty is large there).")
L.append("- Blind-tagged: the array prediction provisional-prediction-v1 (Nov 10). Nothing here has been compared with a MaxOne recording.")
L.append("- The decay will be measured in our saline phantom (planned January 2027) and compared with a prediction tagged beforehand.")
L.append("## 6. What would test it")
L.append("- A single-pad stimulation recorded on all electrodes with the stimulation settings, return/reference arrangement and medium height stated.")
(OUT / "outline.md").write_text("\n".join(L) + "\n")
print(f"\ntotal {time.time()-t_start:.0f} s; wrote {OUT.relative_to(ROOT)}/ and {FIG.relative_to(ROOT)}/")
for line in L[3:]:
    print(line)
