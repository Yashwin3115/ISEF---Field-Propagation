"""P5 + R5 (Dec 5, item 16): magnetic field of the stimulus current and of an
axon's action potential, for a magnetometer plane under the chip.

biot_savart_volume  B = mu0/4pi sum J dV x R / |R|^3 over source cells
biot_savart_segments  exact field of straight current segments (closed
                    filaments: feed wires, an axon's axial current)
ampere_below_plane  the axisymmetric reference: a current I fed by a straight
                    wire along the axis from below into a point/disk source on
                    an insulating plane. Under the plane, a circle of radius rho
                    encloses only the wire, so B_phi = mu0 I / (2 pi rho),
                    whatever the current does in the fluid.
NV                  electron spin resonance shift df = gamma B,
                    gamma = 28.025 GHz/T (free-electron gyromagnetic ratio,
                    CODATA; the NV g-factor is 2.003). Averaging time for
                    SNR 1 at sensitivity eta: t = (eta / B)^2.
"""
import numpy as np

MU0 = 4e-7 * np.pi
GAMMA_NV_HZ_PER_T = 28.025e9
NV_SENSITIVITY = {"eta_T_per_rtHz": 15e-12,
                  "source": "Barry et al. 2016, PNAS 113(49):14133, doi 10.1073/pnas.1601513113 (PMC5150388): "
                            "15 +- 1 pT/sqrt(Hz) from a 13 x 200 x 2000 um^3 NV volume, ~10 um from the sample; "
                            "4.1 nT peak-to-peak from a single worm giant-axon AP"}


def biot_savart_volume(src, J, dV, pts, chunk=200_000):
    """src (n,3) m, J (n,3) A/m^2, dV (n,) m^3, pts (m,3) -> B (m,3) T."""
    pts = np.atleast_2d(pts); B = np.zeros((len(pts), 3))
    for a in range(0, len(src), chunk):
        s, j, v = src[a:a + chunk], J[a:a + chunk], dV[a:a + chunk]
        for i, p in enumerate(pts):
            R = p[None, :] - s
            r3 = np.sum(R * R, 1) ** 1.5
            B[i] += np.sum(np.cross(j * v[:, None], R) / r3[:, None], 0)
    return MU0 / (4 * np.pi) * B


def biot_savart_segments(a, b, I, pts):
    """Straight segments a->b (k,3) carrying I (k,) A; exact finite-segment formula."""
    pts = np.atleast_2d(pts); a = np.atleast_2d(a); b = np.atleast_2d(b); I = np.broadcast_to(I, (len(a),))
    B = np.zeros((len(pts), 3))
    L = b - a
    for i, p in enumerate(pts):
        ra, rb = p - a, p - b
        c = np.cross(L, ra)
        c2 = np.sum(c * c, 1)
        ok = c2 > 1e-30
        na, nb = np.linalg.norm(ra, axis=1), np.linalg.norm(rb, axis=1)
        f = np.zeros(len(a))
        f[ok] = (np.sum(L * ra, 1)[ok] / na[ok] - np.sum(L * rb, 1)[ok] / nb[ok]) / c2[ok]
        B[i] = MU0 / (4 * np.pi) * np.sum((I * f)[:, None] * c, 0)
    return B


def ampere_below_plane(I, rho):
    return MU0 * I / (2 * np.pi * np.asarray(rho, float))


def hemisphere_source(I, r0, R, n_r=160, n_th=48, n_ph=96):
    """Quadrature cells for a point current I spreading radially into z > 0,
    r0 < r < R: J = I / (2 pi r^2) r_hat. Returns src, J, dV."""
    lr, wr = np.polynomial.legendre.leggauss(n_r)
    u = 0.5 * (lr + 1) * np.log(R / r0) + np.log(r0); r = np.exp(u); dr = 0.5 * np.log(R / r0) * wr * r
    lt, wt = np.polynomial.legendre.leggauss(n_th)
    th = 0.25 * np.pi * (lt + 1); dth = 0.25 * np.pi * wt
    ph = (np.arange(n_ph) + 0.5) * 2 * np.pi / n_ph; dph = 2 * np.pi / n_ph
    Rr, T, P = np.meshgrid(r, th, ph, indexing="ij")
    W = (dr[:, None, None] * dth[None, :, None] * dph) * Rr ** 2 * np.sin(T)
    rhat = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
    src = (Rr[..., None] * rhat).reshape(-1, 3)
    J = (I / (2 * np.pi * Rr ** 2))[..., None] * rhat
    return src, J.reshape(-1, 3), W.ravel()


def nv_numbers(B_T, eta=NV_SENSITIVITY["eta_T_per_rtHz"]):
    B_T = np.abs(np.asarray(B_T, float))
    with np.errstate(divide="ignore"):
        return {"shift_Hz": (GAMMA_NV_HZ_PER_T * B_T).tolist(), "averaging_time_s_for_SNR1": ((eta / B_T) ** 2).tolist()}
