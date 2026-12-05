"""NV-magnetometer uses, ideas 3 and 4 (Dec 5, item 16 extensions). SIMULATED.

Common setup = runs/magnetic_signature.py: MaxOne provisional field (top
plate return) at the Aim 3 over-the-pad threshold current, the Aim 3 axon
spike. Sensor points under the chip at rho 20-200 um from the pad, azimuths
0 and 60 deg, depths 10, 30, 100 um. The axon (1 um above the chip) passes
right over the sensor point, running radial, at 45 deg, or tangential to
the pad.

IDEA 3, direction. NV centres measure field components. (a) Full vector
magnetometry: read the component perpendicular to the stimulus field. In the
quasi-static model the stimulus field's direction at a point is fixed in
time (every current is proportional to i(t)), so the stimulus cancels except
for the alignment error delta (0.1, 1, 3 deg): residual |B_s| sin(delta).
(b) A single NV axis: the four <111> axes of a (100) diamond, best axis per
point.

IDEA 4, cancelling the feed field.
 (a) Bipolar stimulation with a local return pad (17.5, 35, 52.5 um away,
     MaxOne pitch 17.5 um): the fluid carries a current dipole and the feed
     and return lines run as a pair. Fluid: two point sources on the
     insulating plane (+I, -I; hemispherical spreading, quadrature to 2 mm).
     Lines: vertical pair (ideal) or horizontal pair in the chip plane (2 um
     deep, 1.2 mm along -y, then down). Electric comparison on the chip:
     I/(2 pi sigma) (1/r1 - 1/r2), the same current, so the electric ratio
     improves too.
 (b) Gradiometer: difference of two sensor spots 10, 20, 50 um apart
     (second spot off the axon, perpendicular to it), monopolar case.

    python runs/nv_uses.py [--quick]
"""
import sys
import json
import time
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from magnetic import biot_savart_volume, biot_savart_segments, hemisphere_source
from nv_uses import NV_AXES, rotz, perp_ratio, axis_ratios, polyline_B, gradiometer_ratio
from electrodes import interpolate_at
from interface import capacitance_from_impedance, pulse_summary

spec = importlib.util.spec_from_file_location("magsig", ROOT / "runs" / "magnetic_signature.py")
ms = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms)
QUICK = ms.QUICK
um, mm = 1e-6, 1e-3
OUT = ROOT / "results" / "runs" / ("nv_uses_quick" if QUICK else "nv_uses")
OUT.mkdir(parents=True, exist_ok=True)
RHO = [20.0, 50.0, 100.0, 200.0]
DEPTH = [10.0, 30.0, 100.0]
AZ = [0.0, 60.0]
ORIENT = {"radial": 0.0, "45 deg": 45.0, "tangential": 90.0}
DELTAS = [0.1, 1.0, 3.0]
SEPS = [17.5, 35.0, 52.5]
GRAD = [10.0, 20.0, 50.0]
H_DEPTH, H_LEN = 2 * um, 1.2 * mm


def setup():
    S = ms.stimulus()
    A_th = ms.stim_current()
    C = capacitance_from_impedance(300e3)
    I = pulse_summary(A_th, 200e-6, S["r"]["R_solution_ohm"], C)["peak_current_A"]
    AP = ms.axon_ap()
    N = len(AP["xs"])
    xs = AP["xs"]
    segA = np.column_stack([xs[:-1], np.zeros(N - 1), np.full(N - 1, ms.Z0)])
    segB = np.column_stack([xs[1:], np.zeros(N - 1), np.full(N - 1, ms.Z0)])
    x_mid = xs[N // 2]
    Bax_loc, xbest = {}, {}
    for d in DEPTH:
        scan = np.array([[x_mid + xo * um, 0, -d * um] for xo in np.linspace(-30, 30, 25)])
        B = biot_savart_segments(segA, segB, AP["Ia"], scan)
        k = int(np.argmax(np.linalg.norm(B, axis=1)))
        Bax_loc[d], xbest[d] = B[k], scan[k, 0]
    phi_ap = float(np.max(np.abs([np.sum(AP["im"] / (2 * np.pi * ms.SIGMA * np.sqrt((xs - x0) ** 2 + ms.Z0 ** 2)))
                                  for x0 in x_mid + np.linspace(-30, 30, 61) * um])))
    def axon_B(depth, theta_deg, perp_off=0.0):
        """Axon field at the sensor (and at perp_off um to the side), rotated so the axon runs at theta."""
        if perp_off == 0.0:
            b = Bax_loc[depth]
        else:
            b = biot_savart_segments(segA, segB, AP["Ia"], [[xbest[depth], perp_off * um, -depth * um]])[0]
        return rotz(b, np.radians(theta_deg))
    return {"S": S, "I": I, "AP": AP, "phi_ap": phi_ap, "axon_B": axon_B, "A_th": A_th}


def sensor_points(sx, sy, depth):
    return {(rho, az): np.array([sx + rho * um * np.cos(np.radians(az)), sy + rho * um * np.sin(np.radians(az)),
                                 -depth * um]) for rho in RHO for az in AZ}


def run():
    t0 = time.time()
    U = setup()
    S, I = U["S"], U["I"]
    sx, sy = S["sx"], S["sy"]
    r = S["r"]
    rows3, rows4a, rows4b = [], [], []
    hor_path = [[sx, sy - H_LEN, -1e3], [sx, sy - H_LEN, -H_DEPTH], [sx, sy, -H_DEPTH], [sx, sy, 0.0]]
    for d in DEPTH:
        P = sensor_points(sx, sy, d)
        keys = list(P)
        pts = np.array([P[k] for k in keys])
        Bmed = biot_savart_volume(S["src"], S["J"], S["dV"], pts) * I
        Bvert = biot_savart_segments([[sx, sy, -1e3]], [[sx, sy, 0.0]], I, pts)
        Bhor = polyline_B(hor_path, I, pts)
        phi_s = np.abs(interpolate_at(r["phi_per_A"], r["x_grid"], r["y_grid"], r["z_grid"],
                                      np.column_stack([pts[:, :2], np.zeros(len(pts))])) * I)
        for n, (rho, az) in enumerate(keys):
            e_ratio = float(phi_s[n] / U["phi_ap"])
            for feed, Bs in (("vertical feed", Bmed[n] + Bvert[n]), ("horizontal feed", Bmed[n] + Bhor[n])):
                for oname, oth in ORIENT.items():
                    Ba = U["axon_B"](d, az + oth)
                    ax = axis_ratios(Bs, Ba)
                    row = {"rho_um": rho, "azimuth_deg": az, "depth_um": d, "feed": feed, "axon": oname,
                           "electric_ratio": e_ratio, "magnitude_ratio": float(np.linalg.norm(Bs) / np.linalg.norm(Ba)),
                           "axon_perp_fraction": perp_ratio(Bs, Ba, 1.0)[1] / float(np.linalg.norm(Ba)),
                           **{f"perp_ratio_delta_{dl:g}deg": perp_ratio(Bs, Ba, dl)[0] for dl in DELTAS},
                           "nv_axis_ratios": ax.tolist(), "nv_best_axis_ratio": float(ax.min())}
                    rows3.append(row)
            # 4b gradiometer (monopolar): second spot perpendicular to the axon, off it
            for feed, Bfn in (("vertical feed", lambda q: biot_savart_segments([[sx, sy, -1e3]], [[sx, sy, 0.0]], I, q)),
                              ("horizontal feed", lambda q: polyline_B(hor_path, I, q))):
                for oname, oth in ORIENT.items():
                    th = np.radians(az + oth)
                    w = np.array([-np.sin(th), np.cos(th), 0.0])
                    for g in GRAD:
                        p2 = pts[n] + g * um * w
                        Bs1 = biot_savart_volume(S["src"], S["J"], S["dV"], pts[n:n + 1])[0] * I + Bfn(pts[n:n + 1])[0]
                        Bs2 = biot_savart_volume(S["src"], S["J"], S["dV"], p2[None])[0] * I + Bfn(p2[None])[0]
                        Ba1 = U["axon_B"](d, az + oth); Ba2 = U["axon_B"](d, az + oth, perp_off=g)
                        rows4b.append({"rho_um": rho, "azimuth_deg": az, "depth_um": d, "feed": feed, "axon": oname,
                                       "spacing_um": g, "electric_ratio": e_ratio,
                                       "single_spot_ratio": float(np.linalg.norm(Bs1) / np.linalg.norm(Ba1)),
                                       "gradiometer_ratio": gradiometer_ratio(Bs1, Bs2, Ba1, Ba2)})
    # 4a bipolar with a local return pad (along -x from the pad), fluid as two point sources
    srcH, JH, dVH = hemisphere_source(I, 0.5 * um, 2 * mm, *((60, 24, 48) if QUICK else (120, 36, 72)))
    for sep in SEPS:
        ret = np.array([sx - sep * um, sy, 0.0])
        for d in DEPTH:
            P = sensor_points(sx, sy, d)
            keys = list(P); pts = np.array([P[k] for k in keys])
            Bfl = biot_savart_volume(srcH + [sx, sy, 0.0], JH, dVH, pts) - \
                biot_savart_volume(srcH + ret, JH, dVH, pts)
            Bpv = biot_savart_segments([[sx, sy, -1e3], ret], [[sx, sy, 0.0], ret + [0, 0, -1e3]], [I, I], pts)
            hp_ret = [[ret[0], sy, 0.0], [ret[0], sy, -H_DEPTH], [ret[0], sy - H_LEN, -H_DEPTH], [ret[0], sy - H_LEN, -1e3]]
            Bph = polyline_B(hor_path, I, pts) + polyline_B(hp_ret, I, pts)
            for n, (rho, az) in enumerate(keys):
                chip = pts[n, :2]
                r1, r2 = np.hypot(*(chip - [sx, sy])), np.hypot(*(chip - ret[:2]))
                phi_b = abs(I / (2 * np.pi * ms.SIGMA) * (1 / r1 - 1 / r2))
                for oname, oth in ORIENT.items():
                    Ba = U["axon_B"](d, az + oth)
                    for lines, Bl in (("vertical pair", Bpv[n]), ("horizontal pair", Bph[n])):
                        Bs = Bfl[n] + Bl
                        rows4a.append({"separation_um": sep, "rho_um": rho, "azimuth_deg": az, "depth_um": d,
                                       "axon": oname, "lines": lines,
                                       "electric_ratio_bipolar": float(phi_b / U["phi_ap"]),
                                       "magnetic_ratio_bipolar": float(np.linalg.norm(Bs) / np.linalg.norm(Ba)),
                                       "nv_best_axis_ratio_bipolar": float(axis_ratios(Bs, Ba).min())})
    out = {"simulated": True, "current_A": I, "threshold_V": U["A_th"], "phi_ap_V": U["phi_ap"],
           "idea3_direction": rows3, "idea4a_bipolar_paired": rows4a, "idea4b_gradiometer": rows4b,
           "assumed": {"alignment_errors_deg": DELTAS, "nv_axes": "4 <111> axes of a (100) diamond",
                       "horizontal_feed": "2 um under the pad, 1.2 mm along -y, then down",
                       "bipolar_fluid": "two point sources on the insulating plane, quadrature to 2 mm",
                       "bipolar_current": "the same peak current as monopolar (threshold not recomputed)"},
           "quick": QUICK, "runtime_s": time.time() - t0}
    (OUT / "nv_uses.json").write_text(json.dumps(out, indent=2))
    summarize(out)
    print(f"wrote {OUT.relative_to(ROOT)}/nv_uses.json ({time.time()-t0:.0f} s)")
    return out


def summarize(out):
    def med(rows, key, **f):
        v = [q[key] for q in rows if all(q[k] == x for k, x in f.items())]
        return float(np.median(v)) if v else float("nan")
    print("IDEA 3 (depth 10 um, azimuth 0; ratio = stimulus / axon, smaller is better):")
    for feed in ("vertical feed", "horizontal feed"):
        for rho in RHO:
            for ax in ORIENT:
                q = [x for x in out["idea3_direction"] if x["depth_um"] == 10.0 and x["azimuth_deg"] == 0.0
                     and x["feed"] == feed and x["rho_um"] == rho and x["axon"] == ax][0]
                print(f"  {feed:15s} rho {rho:5.0f} {ax:10s}: electric {q['electric_ratio']:7.1f} | |B| "
                      f"{q['magnitude_ratio']:7.1f} | perp (1 deg) {q['perp_ratio_delta_1deg']:8.2f} "
                      f"(0.1 deg {q['perp_ratio_delta_0.1deg']:7.2f}) axon kept {q['axon_perp_fraction']:.2f} | "
                      f"best NV axis {q['nv_best_axis_ratio']:7.1f}")
    print("IDEA 4a bipolar, local return (depth 10 um, azimuth 0, tangential axon):")
    for sep in SEPS:
        for rho in RHO:
            for lines in ("vertical pair", "horizontal pair"):
                q = [x for x in out["idea4a_bipolar_paired"] if x["separation_um"] == sep and x["rho_um"] == rho
                     and x["depth_um"] == 10.0 and x["azimuth_deg"] == 0.0 and x["axon"] == "tangential"
                     and x["lines"] == lines][0]
                print(f"  sep {sep:5.1f} rho {rho:5.0f} {lines:15s}: electric {q['electric_ratio_bipolar']:8.2f} | "
                      f"magnetic {q['magnetic_ratio_bipolar']:8.2f} | best NV axis {q['nv_best_axis_ratio_bipolar']:8.2f}")
    print("IDEA 4b gradiometer (monopolar, depth 10 um, azimuth 0, tangential axon):")
    for feed in ("vertical feed", "horizontal feed"):
        for rho in RHO:
            qs = [x for x in out["idea4b_gradiometer"] if x["feed"] == feed and x["rho_um"] == rho
                  and x["depth_um"] == 10.0 and x["azimuth_deg"] == 0.0 and x["axon"] == "tangential"]
            print(f"  {feed:15s} rho {rho:5.0f}: electric {qs[0]['electric_ratio']:7.1f}, single spot "
                  f"{qs[0]['single_spot_ratio']:7.1f}; gradiometer " +
                  ", ".join(f"{q['spacing_um']:g} um {q['gradiometer_ratio']:7.1f}" for q in qs))


if __name__ == "__main__":
    run()
