"""Plan step 29 / Part 6E (Dec 5, item 15): blind predictions for the
three-tip probe (6E.1), the bent probe (6E.2), the edge scan (6E.3) and the
RC-chain model nerve fibre, from the committed tank field of layout
E1_distance (disk flush in the plate). Uses src/probes.py.

    python runs/probe_predict.py [notes/probe_setup.json] [--quick] [--label <name>]

A committed run REFUSES while any required input is blank (the printed probe's
tip spacing; the RC chain's tap pitch, R_a, R_m, C_m; the preamp chain
inputs). --quick fills them with provisional stand-ins and lists them.
OUTPUT results/probe_predictions/<label>/probe_predictions.json
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phantom import load_setup, solve_tank, measurement_chain, disk_half_space, uniform_disk_half_space, mm
from probes import (PROBE_SETUP, resolve_probe_setup, second_difference, bent_vectors, noise_floor,
                    rc_chain_response)

QUICK = "--quick" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else ("probe_quick" if QUICK else None)
if label in args:
    args.remove(label)
if label is None and not QUICK:
    sys.exit("--label is required for a committed prediction")


def run():
    t0 = time.time()
    setup = load_setup()
    ps = json.loads(Path(args[0]).read_text()) if args else json.loads(json.dumps(PROBE_SETUP))
    chain = measurement_chain(setup, quick=QUICK)            # refuses first if the preamp inputs are blank
    P = resolve_probe_setup(ps, quick=QUICK)
    OUT = ROOT / "results" / "probe_predictions" / label
    if OUT.exists() and any(OUT.iterdir()) and not QUICK:
        sys.exit(f"{OUT.relative_to(ROOT)} exists -- predictions are never overwritten")
    OUT.mkdir(parents=True, exist_ok=True)
    sig = setup["part6"]["sigma_nominal_S_per_m"]
    I = P["current_A"]
    sol = solve_tank(setup, 6.0 if QUICK else 2.0, verbose=False, layout="E1_distance")
    geo = sol["geo"]
    V = lambda pts: sol["G_point"](np.atleast_2d(pts)) * I / sig          # volts at the probe
    zt = float(np.mean(geo["tip_z"]))
    c0 = np.array([geo["sx"], geo["sy"], geo["pt"] + zt])                  # above the disk centre, mid tip
    d3 = np.array([*geo["direction"], 0.0])
    d = P["three_tip_spacing_mm"] * mm
    floor = noise_floor(chain["noise_at_probe_V"], chain["lsb_at_probe_V"], P["n_traces_averaged"], P["noise_floor_k"])
    dist = geo["dist"]
    centres = c0[None, :] + dist[:, None] * d3[None, :]
    # 6E.1 three-tip probe along the line
    s2 = second_difference(V, centres, -d3, d3, d)
    e1 = [{"distance_mm": float(x / mm), "second_difference_uV": float(v * 1e6),
           "activating_function_V_per_m2": float(v / d ** 2),
           "performed": bool(abs(v) >= floor),
           "note": "" if abs(v) >= floor else "not performed: below the noise floor (plan 6E.1)"}
          for x, v in zip(dist, s2)]
    # 6E.2 bent probe
    e2 = {}
    for ang in P["bent_angles_deg"]:
        um_, up_ = bent_vectors(d3, ang)
        sb = second_difference(V, centres, um_, up_, d)
        e2[f"{ang:g}"] = [{"distance_mm": float(x / mm), "second_difference_uV": float(v * 1e6),
                           "minus_straight_uV": float((v - s) * 1e6), "performed": bool(abs(v) >= floor)}
                          for x, v, s in zip(dist, sb, s2)]
    # 6E.3 edge scan, radial three-tip probe
    a, b, st = P["edge_scan_mm"]
    xs = np.arange(a, b + 1e-9, st) * mm
    ce = c0[None, :] + xs[:, None] * d3[None, :]
    se = second_difference(V, ce, -d3, d3, d)
    rad = geo["a"]
    def ideal(Gfun):
        f_ = lambda pts: Gfun(np.hypot(pts[:, 0] - geo["sx"], pts[:, 1] - geo["sy"]), pts[:, 2] - geo["pt"]) * I / sig
        return second_difference(f_, ce, -d3, d3, d)
    sn = ideal(lambda r, z: disk_half_space(r, z, rad))
    su = ideal(lambda r, z: np.array([uniform_disk_half_space(rr, zz, rad) for rr, zz in zip(r, z)]))
    e3 = {"centre_mm": (xs / mm).tolist(), "full_model_uV": (se * 1e6).tolist(), "newman_disk_uV": (sn * 1e6).tolist(),
          "uniform_disk_uV": (su * 1e6).tolist(), "disk_radius_mm": float(rad / mm),
          "full_peak_at_mm": float(xs[np.argmax(np.abs(se))] / mm), "performed": (np.abs(se) >= floor).tolist()}
    # RC chain along the line, centred over the disk
    rc = P["rc_chain"]
    nn, pitch = int(rc["n_nodes"]), rc["tap_pitch_mm"] * mm
    taps = c0[None, :] + ((np.arange(nn) - (nn - 1) / 2) * pitch)[:, None] * d3[None, :]
    Gt = sol["G_point"](taps) / sig                       # V per A at each tap
    rcres = {}
    for pw in P["pulse_width_us"]:
        dt = min(1e-6, rc["C_membrane_F"] * rc["R_axial_ohm"] / 50); T = pw * 1e-6 * 3; t = np.arange(int(T / dt)) * dt
        Iw = np.where(t < pw * 1e-6, I, 0.0)
        Vm = rc_chain_response(Iw[:, None] * Gt[None, :], dt, rc["R_axial_ohm"], rc["R_membrane_ohm"], rc["C_membrane_F"])
        mid = nn // 2
        rcres[f"{pw:g}"] = {"peak_Vm_centre_uV": float(Vm[:, mid].max() * 1e6), "min_Vm_centre_uV": float(Vm[:, mid].min() * 1e6),
                            "peak_Vm_by_node_uV": (np.abs(Vm).max(0) * 1e6).tolist(),
                            "tau_membrane_us": rc["R_membrane_ohm"] * rc["C_membrane_F"] * 1e6}
    out = {"label": label, "quick": QUICK, "layout": "E1_distance", "sigma_nominal": sig, "current_A": I,
           "probe_setup": P, "provisional_inputs": P["provisional"] + chain["provisional"],
           "noise_floor_uV": floor * 1e6, "three_tip_6E1": e1, "bent_6E2": e2, "edge_scan_6E3": e3, "rc_chain": rcres,
           "runtime_s": time.time() - t0}
    (OUT / "probe_predictions.json").write_text(json.dumps(out, indent=2))
    n_perf = sum(r["performed"] for r in e1)
    print(f"6E.1: {n_perf}/{len(e1)} positions above the noise floor ({floor*1e6:.2f} uV); "
          f"over the disk centre {e1[0]['second_difference_uV']:.2f} uV")
    for ang, rr in e2.items():
        print(f"6E.2 bent {ang} deg: at 5 mm {[r for r in rr if abs(r['distance_mm']-5)<1e-9][0]['minus_straight_uV']:+.3f} uV vs straight")
    print(f"6E.3 edge scan: |second difference| peaks at {e3['full_peak_at_mm']:.2f} mm (disk radius {e3['disk_radius_mm']:.1f} mm)")
    for pw, v in rcres.items():
        print(f"RC chain {pw} us: centre node peak {v['peak_Vm_centre_uV']:.2f} uV (tau {v['tau_membrane_us']:.0f} us)")
    if out["provisional_inputs"]:
        print("PROVISIONAL (quick only): " + ", ".join(out["provisional_inputs"]))
    print(f"wrote {OUT.relative_to(ROOT)}/probe_predictions.json ({time.time()-t0:.0f} s)")
    return out


if __name__ == "__main__":
    run()
