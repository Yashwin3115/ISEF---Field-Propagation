"""P5 + R5 (Dec 5, item 16): magnetic signature of the stimulus vs the axon's
own action potential, at a magnetometer plane 10-100 um under the chip
surface, against the same comparison done electrically.

STIMULUS. The provisional MaxOne field (top-plate return): J = -sigma grad phi
from the solver in a box around the pad (+-0.6 mm, up to 0.6 mm high), plus the
feed current: ASSUMED to arrive along a straight vertical wire under the pad
(the chip's routing is not known). The closed-circuit reference is Ampere:
with that wire, a circle of radius rho under the insulating chip encloses only
the wire, so B_phi = mu0 I / (2 pi rho), whatever the fluid currents do. The
Biot-Savart result (box + wire) is reported next to it, and the gap measures
what the currents outside the box and the non-axisymmetric return contribute.
Current: the peak interface current at the Aim 3 over-the-pad threshold
(results/runs/aim3: Na 8000 axon, 1 um, 300 kOhm), biphasic 200 us/phase.

AXON. The Aim 3 axon (Mainen-Sejnowski 37 C, 1 um, 2 mm, Na 8000) lying
1 um above the chip along x, an action potential launched at one end by
current injection. Axial current I_a = dV / r_a per compartment. Its magnetic
field (Biot-Savart of the axial current filament; the volume return currents
in the fluid are not included, the usual primary-current approximation) and
its extracellular potential on the chip (transmembrane currents as point
sources on an insulating plane, 1/(2 pi sigma r)) at the moment the spike
passes over the sensor point.

RATIOS. Electric: |phi_stim| / |phi_AP| at a chip point rho from the pad.
Magnetic: |B_stim| / |B_AP| at the sensor point rho from the pad, depth z.
If the magnetic ratio is smaller, magnetic sensing is relatively cleaner just
after stimulation (hypothesis 5).

NV. Resonance shift gamma B (28.025 GHz/T) and the averaging time for SNR 1,
t = (eta / B)^2, at eta = 15 pT/sqrt(Hz) (Barry et al. 2016, PNAS 113:14133).

    python runs/magnetic_signature.py [--quick]
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from maxone import transfer_run, electrode_xy, CHIPS, PROVISIONAL, um, mm
from interface import capacitance_from_impedance, pulse_summary
from neuron import Axon, MainenMembrane
from magnetic import (biot_savart_volume, biot_savart_segments, ampere_below_plane, nv_numbers, NV_SENSITIVITY,
                      GAMMA_NV_HZ_PER_T)

QUICK = "--quick" in sys.argv
NAME = "magnetic_signature_quick" if QUICK else "magnetic_signature"
OUT = ROOT / "results" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True)
RHO_UM = [20.0, 50.0, 100.0, 200.0]
DEPTH_UM = [10.0, 30.0, 100.0]
BOX = 0.6 * mm
SIGMA = PROVISIONAL["sigma_S_per_m"]
D_AX, RA, Z0, LENGTH = 1e-4, 150.0, 1 * um, 2 * mm      # cm, ohm cm, m, m
N = 500 if QUICK else 1000
DT = 0.002 if QUICK else 0.001


def stimulus():
    grid = dict(n_pad=4, growth=1.2, h_array=100 * um, h_far=1.0 * mm) if QUICK else \
        dict(n_pad=8, growth=1.10, h_array=50 * um, h_far=0.5 * mm)
    r = transfer_run({}, verbose=False, **grid)
    x, y, z, phi = r["x_grid"], r["y_grid"], r["z_grid"], r["phi_per_A"]
    sx, sy = electrode_xy(*PROVISIONAL["stim_col_row"])
    gx, gy, gz = np.gradient(phi, x, y, z, edge_order=2)
    bx = np.abs(x - sx) < BOX; by = np.abs(y - sy) < BOX; bz = z < BOX
    wx, wy, wz = (np.gradient(a) for a in (x, y, z))
    X, Y, Z = np.meshgrid(x[bx], y[by], z[bz], indexing="ij")
    sl = np.ix_(bx, by, bz)
    J = -SIGMA * np.stack([gx[sl], gy[sl], gz[sl]], -1).reshape(-1, 3)            # per ampere
    dV = (wx[bx][:, None, None] * wy[by][None, :, None] * wz[bz][None, None, :]).ravel()
    src = np.stack([X, Y, Z], -1).reshape(-1, 3)
    return {"r": r, "sx": sx, "sy": sy, "src": src, "J": J, "dV": dV}


def stim_current():
    a3 = json.loads((ROOT / "results" / "runs" / "aim3" / "summary.json").read_text())
    th = [q for q in a3["thresholds"] if q["membrane"] == "Na 8000 37C" and q["impedance"] == "|Z| 300 kOhm"
          and q["model"] == "full" and q["z0_um"] == 1.0 and q["angle_deg"] == 0 and q["y0_um"] == 0.0][0]
    return th["threshold_mV"] * 1e-3


def axon_ap():
    mem = MainenMembrane(gna_pS_um2=8000.0)
    ax = Axon(n=N, dx_cm=LENGTH / N * 100, d_cm=D_AX, Ra_ohm_cm=RA, dt_ms=DT, membrane=mem)
    inj = np.zeros((N, 1)); inj[:5] = 2000.0                                          # uA/cm^2 at one end
    steps_inj = int(round(0.3 / DT))
    out = ax.run(3.0, I_inj_fn=lambda s: inj if s < steps_inj else 0.0, record=list(range(N)))
    Vt = np.array(out["traces"])                                                      # (steps, N) mV
    if Vt.ndim == 3:
        Vt = Vt[..., 0]
    mid = N // 2
    k = int(np.argmax(Vt[:, mid]))                                                    # spike peak over the middle
    V = Vt[k] * 1e-3
    dx = LENGTH / N
    r_a = RA * (dx * 100) / (np.pi * (D_AX / 2) ** 2)                                  # ohm per compartment
    Ia = (V[:-1] - V[1:]) / r_a                                                       # A, flowing +x
    im = np.concatenate([[-Ia[0]], Ia[:-1] - Ia[1:], [Ia[-1]]])                       # transmembrane, outward
    xs = (np.arange(N) - (N - 1) / 2) * dx
    v_peak = float(Vt[k, mid])
    # conduction velocity from peak times at 1/4 and 3/4 of the axon
    t1, t2 = np.argmax(Vt[:, N // 4]) * DT, np.argmax(Vt[:, 3 * N // 4]) * DT
    cv = (LENGTH / 2) / ((t2 - t1) * 1e-3) if t2 > t1 else None
    return {"xs": xs, "Ia": Ia, "im": im, "V_peak_mV": v_peak, "cv_m_per_s": cv, "Ia_max_nA": float(np.abs(Ia).max() * 1e9)}


def run():
    t0 = time.time()
    S = stimulus()
    A_th = stim_current()
    C = capacitance_from_impedance(300e3)
    I_peak = pulse_summary(A_th, 200e-6, S["r"]["R_solution_ohm"], C)["peak_current_A"]
    sx, sy = S["sx"], S["sy"]
    pts = np.array([[sx + rho * um, sy, -dep * um] for rho in RHO_UM for dep in DEPTH_UM])
    Bv = biot_savart_volume(S["src"], S["J"], S["dV"], pts) * I_peak
    Bw = biot_savart_segments([[sx, sy, -1e3]], [[sx, sy, 0.0]], I_peak, pts)
    Bs = np.linalg.norm(Bv + Bw, axis=1)
    Bamp = ampere_below_plane(I_peak, pts[:, 0] - sx)
    # stimulus potential on the chip at rho (solver, z = 0)
    from electrodes import interpolate_at
    r = S["r"]
    chip = np.array([[sx + rho * um, sy, 0.0] for rho in RHO_UM])
    phi_s = interpolate_at(r["phi_per_A"], r["x_grid"], r["y_grid"], r["z_grid"], chip) * I_peak
    # axon
    AP = axon_ap()
    xs = AP["xs"]
    segs_a = np.column_stack([xs[:-1], np.zeros(N - 1), np.full(N - 1, Z0)])
    segs_b = np.column_stack([xs[1:], np.zeros(N - 1), np.full(N - 1, Z0)])
    x_peak = xs[N // 2]
    Bax = {dep: float(np.linalg.norm(biot_savart_segments(segs_a, segs_b, AP["Ia"], [[x_peak + xo, 0, -dep * um]
                                                                                     for xo in [0]])[0]))
           for dep in DEPTH_UM}
    # max |B| near the spike (scan +-30 um along x at each depth)
    for dep in DEPTH_UM:
        scan = [[x_peak + xo * um, 0, -dep * um] for xo in np.linspace(-30, 30, 25)]
        Bax[dep] = float(np.linalg.norm(biot_savart_segments(segs_a, segs_b, AP["Ia"], scan), axis=1).max())
    phi_ap = float(np.max(np.abs([np.sum(AP["im"] / (2 * np.pi * SIGMA * np.sqrt((xs - x0) ** 2 + Z0 ** 2)))
                                  for x0 in x_peak + np.linspace(-30, 30, 61) * um])))
    rows = []
    for i, (rho, dep) in enumerate([(a, b) for a in RHO_UM for b in DEPTH_UM]):
        j = RHO_UM.index(rho)
        e_ratio = abs(phi_s[j]) / phi_ap
        m_ratio = Bs[i] / Bax[dep]
        rows.append({"rho_um": rho, "depth_um": dep, "B_stim_T": float(Bs[i]), "B_stim_ampere_T": float(Bamp[i]),
                     "biot_savart_over_ampere": float(Bs[i] / Bamp[i]), "B_axon_T": Bax[dep],
                     "phi_stim_V": float(phi_s[j]), "phi_axon_V": phi_ap, "electric_ratio": float(e_ratio),
                     "magnetic_ratio": float(m_ratio), "magnetic_cleaner": bool(m_ratio < e_ratio),
                     "nv_axon": nv_numbers([Bax[dep]]), "nv_stim": nv_numbers([Bs[i]])})
    out = {"stimulus": {"threshold_V": A_th, "peak_current_A": float(I_peak), "R_solution_ohm": S["r"]["R_solution_ohm"],
                        "feed": "ASSUMED straight vertical wire under the pad", "box_half_width_mm": BOX / mm},
           "axon": {k: v for k, v in AP.items() if k in ("V_peak_mV", "cv_m_per_s", "Ia_max_nA")},
           "nv": {"gamma_Hz_per_T": GAMMA_NV_HZ_PER_T, **NV_SENSITIVITY}, "rows": rows, "quick": QUICK,
           "runtime_s": time.time() - t0}
    (OUT / "magnetic_signature.json").write_text(json.dumps(out, indent=2))
    print(f"stimulus at threshold: {A_th*1e3:.0f} mV -> peak {I_peak*1e6:.2f} uA; axon AP peak {AP['V_peak_mV']:.0f} mV, "
          f"axial current max {AP['Ia_max_nA']:.2f} nA, CV {AP['cv_m_per_s'] or float('nan'):.2f} m/s; "
          f"|phi_AP| on the chip {phi_ap*1e6:.1f} uV")
    for q in rows:
        print(f"  rho {q['rho_um']:5.0f} um, depth {q['depth_um']:5.0f} um: B_stim {q['B_stim_T']*1e9:8.3f} nT "
              f"(Ampere {q['B_stim_ampere_T']*1e9:8.3f}), B_axon {q['B_axon_T']*1e12:8.3f} pT; ratios electric "
              f"{q['electric_ratio']:8.1f}, magnetic {q['magnetic_ratio']:8.1f}; NV axon {q['nv_axon']['shift_Hz'][0]*1e3:.2f} mHz, "
              f"t(SNR1) {q['nv_axon']['averaging_time_s_for_SNR1'][0]:.3g} s")
    print(f"wrote {OUT.relative_to(ROOT)}/magnetic_signature.json ({time.time()-t0:.0f} s)")
    return out


if __name__ == "__main__":
    run()
