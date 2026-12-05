"""NV feasibility (Dec 5, the "Aim 4 extension" Yashwin approved). SIMULATED.
Definitions of every quantity are in notes/NV_METHODS.md.

Geometry (chip surface z = 0, insulating; fluid z > 0; sensor below, z < 0).
  Axon: straight, along +x, at height z0 above the chip, centred over the
  sensor (x = 0, y = 0). Its field is Biot-Savart of the axial currents of the
  Aim 3 spike snapshot; the spike travels at cv, so the field at a fixed point
  over time is the snapshot field shifted: B(p, t) = B_snap(p - cv t x_hat).
  Stimulating pad on the chip at horizontal distance rho from the sensor
  centre, placed by the axon orientation: tangential (pad at -y: the axon runs
  around the pad), radial (pad at -x: the axon runs away from it), 45 deg.
  Monopolar pad, distant return. Field below the chip (exact for a half-space
  with an insulating face, see src/nv_camera.py):
      vertical feed:   mu0 I / (2 pi rho_p) phi_hat           (Ampere)
      horizontal feed: Ampere - (semi-infinite vertical wire under the pad)
                       + (feed polyline: down 2 um, then 1.2 mm in the chip
                         plane away from the sensor, then straight down)
  Bipolar (paired) stimulation: the same with -I at a return pad `sep` away
  (on the far side from the sensor); the two feed lines run as a pair.
Sensor: a box (along-axon Lx, across Ly, thickness Lz) whose top face is at
depth d below the chip. A linear NV ensemble reports the volume-mean field
vector (field shifts << ODMR linewidth). Point sensor: Lx = Ly = Lz = 0.
"""
import numpy as np
from magnetic import MU0

H_FEED_DEPTH = 2e-6
H_FEED_LEN = 1.2e-3
NV_AXES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)
ORIENT = {"tangential": np.array([0.0, -1.0]), "45 deg": np.array([-1.0, -1.0]) / np.sqrt(2),
          "radial": np.array([-1.0, 0.0])}


# ---------------------------------------------------------------- field kernels
def segments_B(a, b, I, pts, chunk=256):
    """Exact finite straight segments a->b (k, 3), currents I (k,), at pts (m, 3); vectorised in chunks."""
    a = np.atleast_2d(a); b = np.atleast_2d(b); pts = np.atleast_2d(pts)
    I = np.broadcast_to(np.asarray(I, float), (len(a),))
    L = b - a
    out = np.empty((len(pts), 3))
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk, None, :]
        ra, rb = p - a[None], p - b[None]
        c = np.cross(L[None], ra)
        c2 = np.sum(c * c, -1)
        na, nb = np.linalg.norm(ra, axis=-1), np.linalg.norm(rb, axis=-1)
        num = np.sum(L[None] * ra, -1) / na - np.sum(L[None] * rb, -1) / nb
        f = np.where(c2 > 1e-30, num / np.where(c2 > 1e-30, c2, 1.0), 0.0)
        out[s:s + chunk] = MU0 / (4 * np.pi) * np.sum((I * f)[..., None] * c, 1)
    return out


def ampere(I, pad, pts):
    pts = np.atleast_2d(pts)
    dx, dy = pts[:, 0] - pad[0], pts[:, 1] - pad[1]
    r2 = np.maximum(dx * dx + dy * dy, 1e-18)
    return MU0 * I / (2 * np.pi) * np.column_stack([-dy / r2, dx / r2, np.zeros(len(pts))])


def _feed_path(pad, away):
    """Horizontal feed: from the pad down 2 um, then 1.2 mm along `away` (unit 2-vector), then down to -1 m.
    Current flows UP the path into the pad, so the path is listed from the far end to the pad."""
    e = np.array([away[0], away[1], 0.0])
    p0 = np.array([pad[0], pad[1], 0.0])
    return np.array([p0 + H_FEED_LEN * e + [0, 0, -1.0], p0 + H_FEED_LEN * e + [0, 0, -H_FEED_DEPTH],
                     p0 + [0, 0, -H_FEED_DEPTH], p0])


def pad_field(I, pad, pts, feed, away):
    """Field below the chip of a pad injecting I (current up its feed, out into the fluid)."""
    B = ampere(I, pad, pts)
    if feed == "horizontal":
        P = _feed_path(pad, away)
        vert = segments_B([[pad[0], pad[1], -1.0]], [[pad[0], pad[1], 0.0]], I, pts)
        B = B - vert + segments_B(P[:-1], P[1:], I, pts)
    return B


def stim_field(I, rho, orient, pts, feed="vertical", sep=None):
    """Stimulus field (per the module docstring). sep: bipolar return-pad distance (None = monopolar)."""
    u = ORIENT[orient]
    pad = rho * u
    B = pad_field(I, pad, pts, feed, u)
    if sep is not None:
        ret = (rho + sep) * u
        B = B + pad_field(-I, ret, pts, feed, u)
    return B


def phi_surface(I, rho, sigma, sep=None):
    """Electric stimulus potential at the electrode under the sensor centre (on the chip)."""
    v = I / (2 * np.pi * sigma * rho)
    if sep is not None:
        v -= I / (2 * np.pi * sigma * (rho + sep))
    return abs(v)


# ---------------------------------------------------------------- sensor boxes
def gl(n, L):
    if n == 1 or L == 0:
        return np.zeros(1), np.ones(1)
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * L * x, 0.5 * w


def sinh_nodes(n, L, c):
    """Nodes/weights over [-L/2, L/2] packed near 0 (scale c): y = c sinh(u)."""
    if n == 1 or L == 0:
        return np.zeros(1), np.ones(1)
    U = np.arcsinh(0.5 * L / c)
    u, w = np.polynomial.legendre.leggauss(n)
    y = c * np.sinh(U * u)
    wy = w * U * c * np.cosh(U * u)
    return y, wy / L


def box_nodes(d, Ly, Lz, ny, nz, y0=0.0):
    """(y, z, weight) nodes across and through the box (top face at depth d,
    centred at y0); across-nodes packed near the axon (y = 0) on a sinh map."""
    y, wy = sinh_nodes(ny, Ly, max(d, 2e-6)) if ny > 1 else (np.zeros(1), np.ones(1))
    y = y + y0
    z, wz = gl(nz, Lz)
    z = -d - 0.5 * Lz + z
    Y, Z = np.meshgrid(y, z, indexing="ij")
    W = np.outer(wy, wz)
    return Y.ravel(), Z.ravel(), (W / W.sum()).ravel()


def axon_trace(AP, z0, d, Lx, Ly, Lz, cv, dx=5e-6, ny=None, nz=None, span=2.5e-3, y0=0.0):
    """Time course of the sensor-mean axon field (box centred at y0 across the
    axon). Returns t (s), B (nt, 3)."""
    ny = ny or (1 if Ly == 0 else 41)
    nz = nz or (1 if Lz == 0 else 3)
    xs = AP["xs"]
    a = np.column_stack([xs[:-1], np.zeros(len(xs) - 1), np.full(len(xs) - 1, z0)])
    b = np.column_stack([xs[1:], np.zeros(len(xs) - 1), np.full(len(xs) - 1, z0)])
    X = np.arange(-span, span + dx / 2, dx)
    Y, Z, W = box_nodes(d, Ly, Lz, ny, nz, y0)
    pts = np.column_stack([np.repeat(X, len(Y)), np.tile(Y, len(X)), np.tile(Z, len(X))])
    B = segments_B(a, b, AP["Ia"], pts).reshape(len(X), len(Y), 3)
    Bl = np.einsum("xyc,y->xc", B, W)                       # mean over the cross-section
    nwin = max(1, int(round(Lx / dx)))
    if nwin > 1:
        k = np.ones(nwin) / nwin
        Bl = np.column_stack([np.convolve(Bl[:, c], k, mode="same") for c in range(3)])
    # a sensor at x = 0 sees the snapshot point x = -cv t  ->  t = -X / cv
    t = -X / cv
    o = np.argsort(t)
    return t[o], Bl[o]


def stim_mean(I, rho, orient, d, Lx, Ly, Lz, feed="vertical", sep=None, n=(201, 81, 3), y0=0.0, full=False):
    """Sensor-mean stimulus field vector and the spread of its direction over
    the box (deg, weighted RMS); full=True adds the largest |B| at any node."""
    if Lx == 0 and Ly == 0 and Lz == 0:
        B = stim_field(I, rho, orient, [[0.0, y0, -d]], feed, sep)[0]
        return (B, 0.0, float(np.linalg.norm(B))) if full else (B, 0.0)
    x, wx = gl(n[0], Lx); y, wy = gl(n[1], Ly); z, wz = gl(n[2], Lz)
    y = y + y0
    z = -d - 0.5 * Lz + z
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    W = np.einsum("i,j,k->ijk", wx, wy, wz).ravel(); W /= W.sum()
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    B = stim_field(I, rho, orient, pts, feed, sep)
    m = W @ B
    e = m / np.linalg.norm(m)
    cosang = np.clip((B @ e) / np.maximum(np.linalg.norm(B, axis=1), 1e-300), -1, 1)
    spread = float(np.degrees(np.sqrt(W @ np.arccos(cosang) ** 2)))
    return (m, spread, float(np.linalg.norm(B, axis=1).max())) if full else (m, spread)


# ---------------------------------------------------------------- channel metrics
def perp_part(B, e):
    return B - np.outer(B @ e, e)


def matched_snr(sig, dt, noise_density):
    """Single-shot matched-filter SNR of a known waveform sig (nt, k) in white noise of
    amplitude spectral density noise_density on each of the k components."""
    sig = np.asarray(sig).reshape(len(sig), -1)
    return float(np.sqrt(np.sum(sig ** 2) * dt) / noise_density)


def calibration_angle(Bs_peak, eta, t_on, n_pulses):
    """Rad: direction error when the stimulus direction is estimated from the data itself
    (perpendicular components at noise eta over t_on per pulse, n_pulses averaged)."""
    return eta / (np.linalg.norm(Bs_peak) * np.sqrt(t_on * n_pulses))


def linear_range_T(linewidth_Hz, gamma=28.025e9):
    """Half the ODMR linewidth in field units: the NV readout stays linear well inside it."""
    return 0.5 * linewidth_Hz / gamma


def orthogonal_fraction(A, S):
    """Fraction of the axon map A (pixels x components) left after fitting
    out free amplitudes of the nuisance maps S (one map or a list of maps)."""
    a = np.ravel(A)
    M = np.column_stack([np.ravel(x) for x in (S if isinstance(S, (list, tuple)) else [S])])
    c, *_ = np.linalg.lstsq(M, a, rcond=None)
    return float(np.linalg.norm(a - M @ c) / np.linalg.norm(a))
