"""NV feasibility study (Dec 5, Aim 4 extension). SIMULATED.
Definitions: notes/NV_METHODS.md. Model: src/nv_feasibility.py.

Parts
  A  robustness sweep: axon height z0 x sensor standoff d x sensor size x feed
     x axon orientation x distance rho; magnitude, direction-selective
     (angle sweep, data-calibrated angle, non-proportional floor), single-shot
     matched-filter SNR and trials for SNR 5, vs the electric channel
  B  baseline table at matched noise: electric, |B|, direction, gradiometer,
     paired feed + return, and combinations
  C  dynamic range: largest stimulus field at any NV in the sensor vs the
     linear range of the readout
  D  2D maps: is the axon's field pattern separable from the stimulus pattern?
  E  benchmarks against published NV numbers

    python runs/nv_feasibility.py [--quick]
"""
import sys, json, time, importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import nv_feasibility as F
from interface import capacitance_from_impedance, pulse_summary

spec = importlib.util.spec_from_file_location("magsig", ROOT / "runs" / "magnetic_signature.py")
ms = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms)
QUICK = "--quick" in sys.argv
OUT = ROOT / "results" / "runs" / ("nv_feasibility_quick" if QUICK else "nv_feasibility")
OUT.mkdir(parents=True, exist_ok=True)
um = 1e-6

ETA = 15e-12                     # T/sqrt(Hz), Barry et al. 2016
ETAS_BETTER = [1e-12, 0.3e-12]   # hypothetical
E_N = 50e-9                      # V/sqrt(Hz), ASSUMED: 5 uV rms over 10 kHz (the S1 5 uV level)
T_ON = 400e-6                    # s, biphasic pulse duration
N_CAL = 100                      # pulses used to measure the stimulus direction from the data
F_NP = [1e-3, 1e-2]              # ASSUMED fraction of the stimulus field not proportional to i(t)
DELTAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 5.0]
LINEWIDTHS = [0.1e6, 1e6]        # Hz, ASSUMED ODMR linewidths
Z0S = [1.0, 3.0, 10.0]
DS = [5.0, 10.0, 30.0, 100.0]
RHOS = [20.0, 50.0, 100.0, 200.0]
SIZES = {"point": (0, 0, 0), "13x50x50 um": (50 * um, 50 * um, 13 * um),
         "Barry 13x200x2000 along axon": (2000 * um, 200 * um, 13 * um),
         "Barry 13x200x2000 across axon": (200 * um, 2000 * um, 13 * um)}
GRAD_G = 20.0
SEP = 17.5
if QUICK:
    Z0S, DS, RHOS = [1.0], [10.0], [20.0, 100.0]
    SIZES = {k: SIZES[k] for k in ("point", "13x50x50 um")}


def setup():
    A_th = ms.stim_current()
    S = None
    a3r = json.loads((ROOT / "results" / "runs" / "magnetic_signature" / "magnetic_signature.json").read_text())
    R_sol = a3r["stimulus"]["R_solution_ohm"]
    I = pulse_summary(A_th, 200e-6, R_sol, capacitance_from_impedance(300e3))["peak_current_A"]
    AP = ms.axon_ap()
    return I, AP


def phi_trace(AP, z0, cv, dx=5e-6, span=2.5e-3):
    X = np.arange(-span, span + dx / 2, dx)
    xs, im = AP["xs"], AP["im"]
    ph = np.array([np.sum(im / (2 * np.pi * ms.SIGMA * np.sqrt((xs - x) ** 2 + z0 ** 2))) for x in X])
    t = -X / cv
    o = np.argsort(t)
    return t[o], ph[o]


def nv_pp(A):
    dirs = np.vstack([np.eye(3), F.NV_AXES])
    return float(max(np.ptp(A @ n) for n in dirs))


def channel(A, Bs, dt, delta_deg=None, cal=False):
    """Peak stimulus / peak spike in one magnetic channel and its single-shot SNR.
    A: axon trace (nt, 3); Bs: stimulus vector at peak current. delta None -> |B| channel."""
    if delta_deg is None and not cal:
        return {"ratio": float(np.linalg.norm(Bs) / np.linalg.norm(A, axis=1).max()),
                "snr_single": F.matched_snr(A, dt, ETA)}
    e = Bs / np.linalg.norm(Bs)
    Ap = F.perp_part(A, e)
    d = F.calibration_angle(Bs, ETA, T_ON, N_CAL) if cal else np.radians(delta_deg)
    ap = np.linalg.norm(Ap, axis=1).max()
    ok = ap > 1e-6 * np.linalg.norm(A, axis=1).max()           # else: no axon signal left in this channel
    return {"ratio": float(np.linalg.norm(Bs) * np.sin(min(d, np.pi / 2)) / ap) if ok else None,
            "snr_single": F.matched_snr(Ap, dt, ETA) if ok else 0.0, "delta_deg": float(np.degrees(d))}


def trials(snr1, target=5.0):
    return None if snr1 < 1e-9 else float(np.ceil((target / snr1) ** 2))     # None: the channel holds no axon signal


def part_A(I, AP, cv):
    rows, traces = [], {}
    for z0 in Z0S:
        te, ph = phi_trace(AP, z0 * um, cv)
        dte = te[1] - te[0]
        phi_pk = float(np.abs(ph).max())
        snr_e = F.matched_snr(ph[:, None], dte, E_N)
        for d in DS:
            for sname, (Lx, Ly, Lz) in SIZES.items():
                t0 = time.time()
                t, A = F.axon_trace(AP, z0 * um, d * um, Lx, Ly, Lz, cv, ny=21 if Ly else None)
                dt = t[1] - t[0]
                traces[(z0, d, sname)] = (t, A)
                Apk = float(np.linalg.norm(A, axis=1).max())
                feeds = ["vertical", "horizontal"] if sname == "point" else ["horizontal"]
                for feed in feeds:
                    for orient in F.ORIENT:
                        for rho in RHOS:
                            Bs, spread, bmax = F.stim_mean(I, rho * um, orient, d * um, Lx, Ly, Lz, feed, full=True)
                            mag = channel(A, Bs, dt)
                            e = Bs / np.linalg.norm(Bs)
                            perp_frac = float(np.linalg.norm(F.perp_part(A, e), axis=1).max() / Apk)
                            angs = {str(dl): channel(A, Bs, dt, dl)["ratio"] for dl in DELTAS}
                            t_eff = (mag["snr_single"] * ETA / Apk) ** 2
                            cal = channel(A, Bs, dt, cal=True)
                            e_ratio = F.phi_surface(I, rho * um, ms.SIGMA) / phi_pk
                            rows.append({
                                "z0_um": z0, "d_um": d, "sensor": sname, "feed": feed, "axon": orient, "rho_um": rho,
                                "B_axon_peak_pT": Apk * 1e12, "B_axon_pp_best_pT": nv_pp(A) * 1e12,
                                "B_stim_mean_nT": float(np.linalg.norm(Bs) * 1e9), "B_stim_max_in_sensor_nT": bmax * 1e9,
                                "stim_direction_spread_deg": spread,
                                "electric_ratio": e_ratio, "electric_snr_single": snr_e, "electric_trials_snr5": trials(snr_e),
                                "magnitude_ratio": mag["ratio"], "magnitude_snr_single": mag["snr_single"],
                                "magnitude_trials_snr5": trials(mag["snr_single"]), "t_eff_us": t_eff * 1e6,
                                "axon_perp_fraction": perp_frac,
                                "direction_ratio_by_delta_deg": angs,
                                "direction_ratio_calibrated": cal["ratio"], "calibrated_delta_deg": cal["delta_deg"],
                                "direction_snr_single": cal["snr_single"], "direction_trials_snr5": trials(cal["snr_single"]),
                                "direction_floor_by_nonproportional_fraction": {str(f): (f * mag["ratio"] / perp_frac if perp_frac > 1e-9 else None) for f in F_NP},
                                "magnitude_trials_snr5_better_eta": {str(eb * 1e12): trials(mag["snr_single"] * ETA / eb) for eb in ETAS_BETTER},
                            })
                print(f"A z0 {z0} d {d} {sname}: axon peak {Apk*1e12:.3f} pT ({time.time()-t0:.1f} s)", flush=True)
    return rows, traces


def part_B(I, AP, cv, traces):
    """Matched-noise baseline, z0 1 um, d 10 um, point and 13x50x50 sensors, horizontal feed."""
    z0, d = 1.0, 10.0
    te, ph = phi_trace(AP, z0 * um, cv)
    phi_pk = float(np.abs(ph).max()); snr_e = F.matched_snr(ph[:, None], te[1] - te[0], E_N)
    out = []
    for sname in ("point", "13x50x50 um"):
        Lx, Ly, Lz = SIZES[sname]
        t, A0 = traces[(z0, d, sname)]
        dt = t[1] - t[0]
        _, Ag = F.axon_trace(AP, z0 * um, d * um, Lx, Ly, Lz, cv, ny=21 if Ly else None, y0=GRAD_G * um)
        dA = A0 - Ag
        for orient in F.ORIENT:
            for rho in RHOS:
                B0, _ = F.stim_mean(I, rho * um, orient, d * um, Lx, Ly, Lz, "horizontal")
                Bg, _ = F.stim_mean(I, rho * um, orient, d * um, Lx, Ly, Lz, "horizontal", y0=GRAD_G * um)
                Bp, _ = F.stim_mean(I, rho * um, orient, d * um, Lx, Ly, Lz, "horizontal", sep=SEP * um)
                Bpg, _ = F.stim_mean(I, rho * um, orient, d * um, Lx, Ly, Lz, "horizontal", sep=SEP * um, y0=GRAD_G * um)
                ch = {
                    "electric (monopolar)": {"ratio": F.phi_surface(I, rho * um, ms.SIGMA) / phi_pk, "snr_single": snr_e},
                    "electric (paired)": {"ratio": F.phi_surface(I, rho * um, ms.SIGMA, SEP * um) / phi_pk, "snr_single": snr_e},
                    "|B|": channel(A0, B0, dt),
                    "direction 1 deg": channel(A0, B0, dt, 1.0),
                    "direction calibrated": channel(A0, B0, dt, cal=True),
                    "gradiometer 20 um |dB|": channel(dA, B0 - Bg, dt),
                    "gradiometer + direction calibrated": channel(dA, B0 - Bg, dt, cal=True),
                    "paired feed |B|": channel(A0, Bp, dt),
                    "paired feed + direction calibrated": channel(A0, Bp, dt, cal=True),
                    "paired + gradiometer + direction calibrated": channel(dA, Bp - Bpg, dt, cal=True),
                }
                for k, v in ch.items():
                    v["trials_snr5"] = trials(v["snr_single"])
                out.append({"sensor": sname, "axon": orient, "rho_um": rho, "channels": ch})
    return out


def part_C(rows):
    worst = max(r["B_stim_max_in_sensor_nT"] for r in rows)
    return {"largest_stimulus_field_at_any_NV_nT": worst,
            "linear_range_nT_by_linewidth_Hz": {str(lw): F.linear_range_T(lw) * 1e9 for lw in LINEWIDTHS},
            "headroom_x": {str(lw): F.linear_range_T(lw) * 1e9 / worst for lw in LINEWIDTHS}}


def part_D(I, AP, cv, d=10.0, z0=1.0, half=100.0, pix=5.0):
    g = np.arange(-half, half + pix / 2, pix) * um
    X, Y = np.meshgrid(g, g, indexing="ij")
    xs = AP["xs"]
    a = np.column_stack([xs[:-1], np.zeros(len(xs) - 1), np.full(len(xs) - 1, z0 * um)])
    b = np.column_stack([xs[1:], np.zeros(len(xs) - 1), np.full(len(xs) - 1, z0 * um)])
    t, A = F.axon_trace(AP, z0 * um, d * um, 0, 0, 0, cv)
    x_pk = -cv * t[int(np.argmax(np.linalg.norm(A, axis=1)))]       # snapshot point that sits over the sensor at the peak
    P = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, -d * um)])
    Amap = F.segments_B(a, b, AP["Ia"], P + [x_pk, 0, 0])
    out = []
    for orient in F.ORIENT:
        for rho in RHOS:
            S = F.stim_field(I, rho * um, orient, P, "horizontal")
            h = 2 * um
            Sx = (F.stim_field(I, rho * um, orient, P + [h, 0, 0], "horizontal") - F.stim_field(I, rho * um, orient, P - [h, 0, 0], "horizontal")) / (2 * h)
            Sy = (F.stim_field(I, rho * um, orient, P + [0, h, 0], "horizontal") - F.stim_field(I, rho * um, orient, P - [0, h, 0], "horizontal")) / (2 * h)
            # moving the pad by (ex, ey) changes the map by -(ex dS/dx + ey dS/dy): nuisance maps for an unknown pad position
            best_axis = max(range(4), key=lambda k: F.orthogonal_fraction(Amap @ F.NV_AXES[k], S @ F.NV_AXES[k]) * np.linalg.norm(Amap @ F.NV_AXES[k]))
            n = F.NV_AXES[best_axis]
            out.append({"axon": orient, "rho_um": rho,
                        "map_energy_ratio_stim_over_axon": float(np.linalg.norm(S) / np.linalg.norm(Amap)),
                        "orthogonal_fraction_vector_amp_only": F.orthogonal_fraction(Amap, S),
                        "orthogonal_fraction_vector_amp_and_pad_position": F.orthogonal_fraction(Amap, [S, Sx, Sy]),
                        "orthogonal_fraction_best_NV_axis_amp_only": F.orthogonal_fraction(Amap @ n, S @ n),
                        "orthogonal_fraction_best_NV_axis_amp_and_pad_position": F.orthogonal_fraction(Amap @ n, [S @ n, Sx @ n, Sy @ n])})
    return {"d_um": d, "z0_um": z0, "pixel_um": pix, "half_width_um": half, "rows": out}


def part_E(rows):
    pt = [r for r in rows if r["sensor"] == "point" and r["z0_um"] == 1.0 and r["d_um"] == 10.0][0]
    br = [r for r in rows if r["sensor"].startswith("Barry") and "along" in r["sensor"] and r["z0_um"] == 1.0 and r["d_um"] == 10.0]
    e = {"ours_point_10um_peak_pT": pt["B_axon_peak_pT"], "ours_point_10um_pp_best_pT": pt["B_axon_pp_best_pT"],
         "published": {
             "Barry et al. 2016 PNAS 113:14133": "15 pT/sqrt(Hz), 13x200x2000 um NV volume ~10 um from the sample; "
                                                 "~4.1 nT peak-to-peak from a single invertebrate giant axon (worm, squid)",
             "Parashar et al. arXiv:2004.14802": "simulated mammalian action potential ~36 pT peak-to-peak (their geometry)",
             "Zhang et al. Front. Neurosci. 2022 (doi 10.3389/fnins.2022.1034391)": "NV sensitivity, dynamic range and bandwidth for "
                                                 "magnetoneurography/myography; simulated action potentials in a muscle phantom"}}
    if br:
        e["ours_Barry_volume_10um_peak_pT"] = br[0]["B_axon_peak_pT"]
        e["giant_axon_over_ours_in_Barry_volume"] = 4.1e3 / br[0]["B_axon_pp_best_pT"]
    return e


def main():
    t0 = time.time()
    I, AP = setup()
    cv = AP["cv_m_per_s"]
    rows, traces = part_A(I, AP, cv)
    base = part_B(I, AP, cv, traces)
    out = {"label": "SIMULATED", "peak_current_A": I, "cv_m_per_s": cv, "sigma_S_per_m": ms.SIGMA,
           "eta_T_per_rtHz": ETA, "electric_noise_V_per_rtHz_ASSUMED": E_N, "t_on_s": T_ON, "n_cal_pulses": N_CAL,
           "A_robustness": rows, "B_baseline": base, "C_dynamic_range": part_C(rows), "D_maps": part_D(I, AP, cv),
           "E_benchmarks": part_E(rows), "quick": QUICK}
    out["runtime_s"] = time.time() - t0
    (OUT / "nv_feasibility.json").write_text(json.dumps(out, indent=1))
    print(f"done in {out['runtime_s']:.0f} s -> {OUT}")
    return out


if __name__ == "__main__":
    main()
