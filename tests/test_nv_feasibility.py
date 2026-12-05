"""NV feasibility (Aim 4 extension): kernels and the analytic identities in notes/NV_METHODS.md."""
import os, sys, importlib.util
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import nv_feasibility as F
from magnetic import biot_savart_segments, MU0


def main():
    ok = True
    rng = np.random.default_rng(1)
    a = rng.random((6, 3)) * 1e-4; b = a + rng.random((6, 3)) * 1e-5; p = rng.random((9, 3)) * 1e-4 - [0, 0, 2e-4]
    c = np.allclose(F.segments_B(a, b, 1e-6, p, chunk=4), biot_savart_segments(a, b, 1e-6, p), rtol=1e-10, atol=1e-25)
    print("chunked segment Biot-Savart = reference:", c); ok &= c
    I = 9.33e-6
    Bv = np.linalg.norm(F.stim_field(I, 50e-6, "tangential", [[0, 0, -10e-6]], "vertical")[0])
    c = np.isclose(Bv, MU0 * I / (2 * np.pi * 50e-6), rtol=1e-9)
    print("vertical feed = Ampere:", c); ok &= c
    Bh = np.linalg.norm(F.stim_field(I, 20e-6, "tangential", [[0, 0, -10e-6]], "horizontal")[0])
    c = 0.2 < Bh / (MU0 * I / (2 * np.pi * 20e-6)) < 0.8
    print("horizontal in-chip feed (running away from the sensor) partly cancels the pad field:", c, round(Bh * 1e9, 2), "nT"); ok &= c
    c = np.isclose(F.linear_range_T(1e6) * 1e9, 17841.2, rtol=1e-4)
    print("linear range at 1 MHz linewidth 17.8 uT:", c); ok &= c
    sig = np.full((100, 1), 2e-12)
    c = np.isclose(F.matched_snr(sig, 1e-5, 1e-12), 2 * np.sqrt(1e-3))
    print("matched SNR of a constant field = B sqrt(T) / eta:", c); ok &= c
    S = rng.normal(size=(50, 3)); A = rng.normal(size=(50, 3))
    c = F.orthogonal_fraction(3 * S, S) < 1e-12 and abs(F.orthogonal_fraction(A, S) - 1) < 0.3
    print("orthogonal fraction: copy of the nuisance -> 0, random -> ~1:", c); ok &= c
    # analytic identities with the real spike
    spec = importlib.util.spec_from_file_location("magsig", os.path.join(ROOT, "runs", "magnetic_signature.py"))
    ms = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms)
    AP = ms.axon_ap(); cv = AP["cv_m_per_s"]
    t, Ax = F.axon_trace(AP, 1e-6, 10e-6, 0, 0, 0, cv)
    apk = np.linalg.norm(Ax, axis=1).max()
    phi_pk = max(abs(np.sum(AP["im"] / (2 * np.pi * ms.SIGMA * np.sqrt((AP["xs"] - x) ** 2 + 1e-12)))) for x in np.linspace(-3e-5, 3e-5, 61))
    g = []
    for rho in (20e-6, 50e-6, 200e-6):
        Bs = F.stim_field(I, rho, "tangential", [[0, 0, -10e-6]], "vertical")[0]
        mag = np.linalg.norm(Bs) / apk
        el = F.phi_surface(I, rho, ms.SIGMA) / phi_pk
        e = Bs / np.linalg.norm(Bs)
        perp = np.linalg.norm(Bs) * np.sin(np.radians(1)) / np.linalg.norm(F.perp_part(Ax, e), axis=1).max()
        g.append((el / mag, perp / mag))
    g = np.array(g)
    c1 = np.ptp(g[:, 0]) < 1e-9 * g[0, 0] and np.isclose(g[0, 0], apk / (ms.SIGMA * MU0 * phi_pk), rtol=0.05)
    print("electric/magnetic ratio is the same at every distance = B_ax / (sigma mu0 phi_ax):", c1, round(g[0, 0], 3)); ok &= c1
    c2 = np.allclose(g[:, 1], np.sin(np.radians(1)), rtol=1e-6)
    print("tangential axon: direction ratio = magnitude ratio x sin(delta) (pure leakage):", c2); ok &= c2
    Bs = F.stim_field(I, 20e-6, "tangential", [[0, 0, -10e-6]], "vertical")[0]
    d = F.calibration_angle(Bs, 15e-12, 400e-6, 100)
    r = np.linalg.norm(Bs) * d / apk
    c3 = np.isclose(r, 15e-12 / (apk * np.sqrt(400e-6 * 100)), rtol=1e-9)
    print("data-calibrated direction: residual ratio = eta / (B_ax sqrt(T N)), independent of the stimulus:", c3, round(r, 2)); ok &= c3
    t5, A5 = F.axon_trace(AP, 1e-6, 10e-6, 50e-6, 50e-6, 13e-6, cv, ny=9)
    c4 = np.linalg.norm(A5, axis=1).max() < 0.5 * apk
    print("a 13x50x50 um sensor averages the axon field down:", c4); ok &= c4
    print("ALL PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
