"""NV idea 1 (Dec 5), SIMULATED: a magnetic "current camera" under the chip
that locates the stimulation return.

Model: the stimulating pad is a point source of current I on an insulating
plane (z = 0); the fluid fills z > 0. The return is a bare wire tip at
q = (X, Y, Z) in the bath (Z > 0), its insulated lead going straight up out
of the bath. The feed reaches the pad by a vertical wire from below. Fluid
potential (method of images, insulating plane):
    phi = I / (4 pi sigma) [2 / |r| - 1 / |r - q| - 1 / |r - q*|],  q* = (X, Y, -Z)
so J = I / (4 pi) [2 r/|r|^3 - (r - q)/|r - q|^3 - (r - q*)/|r - q*|^3] in z > 0.
B below the plane = (pad source + feed: Ampere, mu0 I / (2 pi rho), exact)
                  + (the sink terms, by quadrature on a spherical grid around q
                     restricted to z > 0) + (the return lead, exact segment).
Only the last two depend on q.

RESULT (negative): the q-dependent part vanishes below the plane. Volume
(ohmic) currents in a half-space bounded by an insulating plane give no
normal field Bz outside it, the vertical wires give no Bz either, and the
field below (minus the infinite-line field mu0 I / (2 pi rho), which carries
the same axis current) is then curl-free with Bz = 0, i.e. zero. So the map
under the chip is mu0 I / (2 pi rho) for EVERY return position: a camera
under the chip cannot locate the return. The quadrature residual shrinks
with refinement (return_visibility), which is the numerical check.
"""
import numpy as np
from magnetic import MU0, biot_savart_segments, ampere_below_plane

LEAD_TOP = 0.05                    # m: the return lead leaves the model 50 mm up


def _sphere_cells(q, n_r, n_th, n_ph, r0=1e-6, R=0.03):
    lr, wr = np.polynomial.legendre.leggauss(n_r)
    u = 0.5 * (lr + 1) * np.log(R / r0) + np.log(r0); r = np.exp(u); dr = 0.5 * np.log(R / r0) * wr * r
    lt, wt = np.polynomial.legendre.leggauss(n_th)
    th = 0.5 * np.pi * (lt + 1); dth = 0.5 * np.pi * wt
    ph = (np.arange(n_ph) + 0.5) * 2 * np.pi / n_ph; dph = 2 * np.pi / n_ph
    Rr, T, P = np.meshgrid(r, th, ph, indexing="ij")
    W = (dr[:, None, None] * dth[None, :, None] * dph) * Rr ** 2 * np.sin(T)
    rhat = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
    pos = q[None, None, None, :] + Rr[..., None] * rhat
    return pos.reshape(-1, 3), W.ravel()


def sink_field(q, I, pts, n=(48, 40, 80)):
    """B (m, 3) at pts (below the plane) of the sink currents
    -I/(4 pi) [(r - q)/|r - q|^3 + (r - q*)/|r - q*|^3] over z > 0, plus the
    return lead from q straight up (current flowing up, out of the bath)."""
    q = np.asarray(q, float)
    qs = q * [1, 1, -1]
    pos, W = _sphere_cells(q, *n)
    keep = pos[:, 2] > 0
    pos, W = pos[keep], W[keep]
    d1 = pos - q; d2 = pos - qs
    J = -I / (4 * np.pi) * (d1 / np.linalg.norm(d1, axis=1)[:, None] ** 3 + d2 / np.linalg.norm(d2, axis=1)[:, None] ** 3)
    pts = np.atleast_2d(pts)
    B = np.zeros((len(pts), 3))
    for i, p in enumerate(pts):
        Rv = p[None] - pos
        r3 = np.sum(Rv * Rv, 1) ** 1.5
        B[i] = MU0 / (4 * np.pi) * np.sum(np.cross(J * W[:, None], Rv) / r3[:, None], 0)
    B += biot_savart_segments([q], [[q[0], q[1], LEAD_TOP]], I, pts)
    return B


def source_feed_field(I, pts):
    """Pad source + vertical feed (exact): azimuthal mu0 I / (2 pi rho)."""
    pts = np.atleast_2d(pts)
    rho = np.hypot(pts[:, 0], pts[:, 1])
    mag = ampere_below_plane(I, rho)
    phi_hat = np.column_stack([-pts[:, 1], pts[:, 0], np.zeros(len(pts))]) / rho[:, None]
    return mag[:, None] * phi_hat


def camera_pixels(half_width, n, depth):
    g = np.linspace(-half_width, half_width, n)
    X, Y = np.meshgrid(g, g, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, -depth)])
    return P[np.hypot(P[:, 0], P[:, 1]) > 1e-9]            # skip the pixel right under the pad


def return_visibility(q, I, pts, grids=((24, 20, 40), (48, 40, 80), (96, 60, 120))):
    """max over pts of |B_q-dependent| / |B_source+feed| for each quadrature
    grid (coarse -> fine); should fall toward 0 if the return is invisible."""
    src = np.linalg.norm(source_feed_field(I, pts), axis=1)
    return [float(np.max(np.linalg.norm(sink_field(q, I, pts, n=n), axis=1) / src)) for n in grids]
