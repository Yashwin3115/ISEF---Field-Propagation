"""Item 6 (Dec 5): the Mena et al. 2017 512-electrode array (Litke system,
60 um hexagonal pitch) and the blind spatial-artifact prediction for
mena-prediction-v1.

Geometry: data/mena_geometry/getElectrodeCoords.m (commit 898e8c2, MIT),
parsed here; nothing else from that repository is read before the tag.

Model (ASSUMED, stated in notes/mena_pass_criteria.md):
  - the array is an insulating plane; the medium above is homogeneous
    (retina + Ames saline treated as one conductor). The normalized pattern
    does not depend on sigma.
  - the stimulating electrode is an equipotential disk of radius A_STIM on
    the plane: phi(r) = I / (2 pi sigma a) arcsin(a / r) in the plane (Newman).
  - the return (bath ground) is unknown: candidates RETURNS below. The
    recording reference is taken at the return (it is the bath ground), so
    every potential is relative to it.
  - recording gains vary from electrode to electrode with relative SD
    GAIN_SD (ASSUMED); the band is widened by +-2 GAIN_SD.
  - normalization: each electrode's amplitude is divided by the mean of the
    six nearest neighbours of the stimulating electrode (the 60 um ring),
    which is less noisy than one maximum.
"""
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COORDS_M = ROOT / "data" / "mena_geometry" / "getElectrodeCoords.m"
um = 1e-6
STIM_ELECTRODE = 404                     # 1-based (MATLAB), from the README: stimElecs = 404
A_STIM = 5 * um                          # ASSUMED disk radius (Litke arrays: 5-15 um diameter)
GAIN_SD = 0.05                           # ASSUMED electrode-to-electrode gain spread (relative SD)
PITCH = 60 * um

# candidate returns: name -> function(xy_m) giving the return's contribution geometry
RETURNS = {
    "distant ground (half-space)": {"type": "infinity"},
    "bath ring r = 3 mm in the array plane": {"type": "ring", "radius_m": 3e-3, "height_m": 0.0},
    "bath ring r = 6 mm in the array plane": {"type": "ring", "radius_m": 6e-3, "height_m": 0.0},
    "wire 2 mm above the array centre": {"type": "point", "xyz_m": (0.0, 0.0, 2e-3)},
    "wire 3 mm to the side, 1 mm up": {"type": "point", "xyz_m": (3e-3, 0.0, 1e-3)},
}


def _numbers(block):
    block = block.replace("...", " ")
    return [float(t) for t in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", block)]


def electrode_coords(path=COORDS_M):
    """(512, 2) electrode positions in metres, index 0 = MATLAB electrode 1."""
    s = path.read_text()
    a = s.index("if(num_elecs==512)")
    b = s.index("else", a)
    branch = s[a:b]
    xb = branch[branch.index("xCoords = [") + len("xCoords = ["):]
    xb = xb[:xb.index("]")]
    yb = branch[branch.index("yCoords = [") + len("yCoords = ["):]
    yb = yb[:yb.index("]")]
    x, y = np.array(_numbers(xb)), np.array(_numbers(yb))
    if len(x) != 512 or len(y) != 512:
        raise ValueError(f"parsed {len(x)} x and {len(y)} y coordinates, expected 512")
    return np.column_stack([x, y]) * um


def _ring_potential(P, R, h, n=720):
    """Potential (per unit 1/(2 pi sigma)) at in-plane points P of a unit sink
    spread uniformly on a ring of radius R at height h above the plane
    (the plane's image doubles it: the factor 2 is in 1/(2 pi sigma))."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rx, ry = R * np.cos(th), R * np.sin(th)
    d = np.sqrt((P[:, 0:1] - rx[None]) ** 2 + (P[:, 1:2] - ry[None]) ** 2 + h ** 2)
    return np.mean(1.0 / d, axis=1)


RETURN_EQUIV_RADIUS = 0.25e-3     # ASSUMED: the return wire's access resistance as a sphere of this radius
REFERENCES = ("distant reference", "reference at the return")


def potential(xy, stim_index, ret, a=A_STIM, reference="distant reference"):
    """phi x 2 pi sigma / I at the electrode positions xy (n, 2) for the
    stimulating electrode stim_index (0-based) and one candidate return.
    reference: "distant reference" (a separate, current-free bath electrode
    far away: potential 0 at infinity) or "reference at the return" (the
    recording reference is the return wire itself, whose potential includes
    its access resistance, modelled as a sphere of RETURN_EQUIV_RADIUS).
    The stimulating electrode itself gets the disk potential pi/2 / a."""
    s = xy[stim_index]
    r = np.hypot(*(xy - s).T)
    src = np.where(r > a, np.arcsin(np.minimum(a / np.maximum(r, 1e-30), 1.0)) / a, np.pi / 2 / a)
    if ret["type"] == "infinity":
        return src
    if ret["type"] == "ring":
        sink = _ring_potential(xy, ret["radius_m"], ret["height_m"])
        refp = np.array([ret["radius_m"], 0.0, ret["height_m"]])
        # the ring's own potential at its wire: a ring of n points, each with the sphere-equivalent radius
        L = 2 * np.pi * ret["radius_m"]
        sink_at_ref = float(np.log(8 * ret["radius_m"] / RETURN_EQUIV_RADIUS) / (np.pi * ret["radius_m"])) \
            if L > 0 else 0.0
    else:
        refp = np.array(ret["xyz_m"])
        sink = 1.0 / np.sqrt((xy[:, 0] - refp[0]) ** 2 + (xy[:, 1] - refp[1]) ** 2 + refp[2] ** 2)
        sink_at_ref = 1.0 / RETURN_EQUIV_RADIUS
    phi = src - sink
    if reference == "reference at the return":
        src_at_ref = float(1.0 / np.linalg.norm(np.r_[s, 0.0] - refp))
        phi = phi - (src_at_ref - sink_at_ref)
    return phi


def neighbours(xy, i, k=6):
    d = np.hypot(*(xy - xy[i]).T)
    d[i] = np.inf
    return np.argsort(d)[:k]


def normalized(phi, xy, stim_index):
    nb = neighbours(xy, stim_index)
    return phi / np.mean(phi[nb])


def prediction(stim_1based=STIM_ELECTRODE, xy=None, gain_sd=GAIN_SD):
    """Normalized predicted amplitude per electrode for one stimulating
    electrode: nominal (distant ground), band over RETURNS widened by gains."""
    xy = electrode_coords() if xy is None else xy
    i = stim_1based - 1
    pats = {}
    for k, v in RETURNS.items():
        for ref in (REFERENCES[:1] if v["type"] == "infinity" else REFERENCES):
            pats[f"{k} | {ref}"] = normalized(potential(xy, i, v, reference=ref), xy, i)
    P = np.array(list(pats.values()))
    lo = P.min(0) * (1 - 2 * gain_sd)
    hi = P.max(0) * (1 + 2 * gain_sd)
    dist = np.hypot(*(xy - xy[i]).T)
    return {"xy_m": xy, "stim_index": i, "distance_m": dist, "nominal": pats["distant ground (half-space) | distant reference"],
            "band_lo": lo, "band_hi": hi, "by_return": pats}


# ----------------------------------------------------------------- pass rules (fixed before the tag)
RULE = {
    "P1_radius_um": 600.0,            # electrodes within this distance of the stimulating electrode (excl. itself)
    "P1_min_predicted": 0.05,         # and with predicted normalized amplitude >= this (above the far-field floor)
    "P1_in_band_fraction": 0.80,      # median over amplitudes of the in-band fraction must be >= this
    "P1_spearman": 0.80,              # and the median Spearman rho (predicted vs measured) >= this
    "H_rank": 2,                      # hybrid: physics pattern x gains + rank-2 correction
    "H_gain_clip_sd": 3.0,            # fitted gains limited to 1 +- 3 GAIN_SD (the prior; free gains would
                                      # absorb any pattern and make the physics test empty)
    "H_noninferior_margin": 0.02,     # hybrid residual <= 1.02 x low-rank (rank 3) residual ...
    "H_win_fraction": 0.70,           # ... on >= 70% of the held-out amplitudes
    "H_physics_VE": 0.80,             # and the physics term alone explains >= 80% of the held-out variance
                                      # (median over held-out amplitudes)
    "S9_footprint_rel": 0.10,         # cell footprint: electrodes with EI peak-to-peak >= 10% of the cell's max
    "S9_spearman": 0.50,              # predicted vs observed threshold order: Spearman rho >= 0.5
    "S9_perm_p": 0.05,                # with permutation p < 0.05
    "S9_first_in_top": 3,             # and the first cell to respond is among the predicted top 3
}


def p1_scores(art, pred):
    """art: (J, E, T) artifact (Art0 axis order j, e, t). For each amplitude:
    the fraction of scored electrodes inside the band and Spearman rho."""
    from scipy.stats import spearmanr
    xy, i = pred["xy_m"], pred["stim_index"]
    nb = neighbours(xy, i)
    keep = (pred["distance_m"] > 1e-9) & (pred["distance_m"] <= RULE["P1_radius_um"] * um) \
        & (pred["nominal"] >= RULE["P1_min_predicted"])
    keep[i] = False
    out = []
    for j in range(art.shape[0]):
        A = np.abs(art[j])
        t = int(np.argmax(A[nb].mean(0)))
        m = A[:, t] / np.mean(A[nb, t])
        inside = (m >= pred["band_lo"]) & (m <= pred["band_hi"])
        rho = spearmanr(pred["nominal"][keep], m[keep]).statistic
        out.append({"j": j, "t_star": t, "in_band_fraction": float(inside[keep].mean()), "spearman": float(rho),
                    "n_scored": int(keep.sum())})
    fr = np.median([o["in_band_fraction"] for o in out]); rh = np.median([o["spearman"] for o in out])
    return {"per_amplitude": out, "median_in_band_fraction": float(fr), "median_spearman": float(rh),
            "pass": bool(fr >= RULE["P1_in_band_fraction"] and rh >= RULE["P1_spearman"])}


def hybrid_vs_lowrank(art, pred, rank=None, gain_sd=GAIN_SD):
    """4B: calibration = even amplitude indices, test = odd. Hybrid: the
    physics spatial pattern (nominal) times per-electrode gains fitted on the
    calibration set and clipped to 1 +- H_gain_clip_sd x gain_sd, plus a
    rank-r spatial correction learned from the calibration residuals.
    Low-rank: rank r+1 spatial basis from the calibration set alone. On each
    test amplitude both fit only time courses (least squares); residual RMS
    over electrodes (stimulating electrode excluded). Also the variance the
    physics term alone explains on each test amplitude."""
    r = RULE["H_rank"] if rank is None else rank
    J, E, T = art.shape
    i = pred["stim_index"]
    m = np.ones(E, bool); m[i] = False
    X = np.asarray(art, float)[:, m, :]
    p = pred["nominal"][m]
    cal, test = np.arange(0, J, 2), np.arange(1, J, 2)
    num = np.zeros(m.sum()); den = np.zeros(m.sum())
    for j in cal:
        s_ = p @ X[j] / (p @ p)
        num += X[j] @ s_; den += (s_ @ s_) * p
    g = np.where(np.abs(den) > 0, num / np.where(den == 0, 1, den), 1.0)
    g = g / np.median(g)
    c = RULE["H_gain_clip_sd"] * gain_sd
    g = np.clip(g, 1 - c, 1 + c)
    phys = g * p
    R = np.concatenate([X[j] - np.outer(phys, phys @ X[j] / (phys @ phys)) for j in cal], axis=1)
    U = np.linalg.svd(R, full_matrices=False)[0][:, :r]
    Bh = np.column_stack([phys, U])
    L = np.linalg.svd(np.concatenate([X[j] for j in cal], axis=1), full_matrices=False)[0][:, :r + 1]
    res, ve = [], []
    for j in test:
        rh = X[j] - Bh @ np.linalg.lstsq(Bh, X[j], rcond=None)[0]
        rl = X[j] - L @ np.linalg.lstsq(L, X[j], rcond=None)[0]
        rp = X[j] - np.outer(phys, phys @ X[j] / (phys @ phys))
        res.append((float(np.sqrt(np.mean(rh ** 2))), float(np.sqrt(np.mean(rl ** 2)))))
        ve.append(float(1 - np.sum(rp ** 2) / np.sum(X[j] ** 2)))
    res = np.array(res)
    win = float(np.mean(res[:, 0] <= (1 + RULE["H_noninferior_margin"]) * res[:, 1]))
    VE = float(np.median(ve))
    return {"rank": r, "residual_rms_hybrid": res[:, 0].tolist(), "residual_rms_lowrank": res[:, 1].tolist(),
            "noninferior_fraction": win, "physics_variance_explained": ve, "median_physics_VE": VE,
            "gain_fitted_range": [float(g.min()), float(g.max())],
            "pass": bool(win >= RULE["H_win_fraction"] and VE >= RULE["H_physics_VE"])}


def synthetic_art(pred, true_pattern, J=34, T=55, gain_sd=GAIN_SD, extra=0.1, noise=0.01, seed=0):
    """Synthetic Art0-shaped tensor (J, E, T): true_pattern x gains x a pulse
    time course scaled by amplitude, plus a smooth extra spatial component
    (relative size `extra`) with its own time course, plus white noise
    (relative to the largest neighbour amplitude). For the 4B test only."""
    rng = np.random.default_rng(seed)
    xy = pred["xy_m"]
    E = len(xy)
    g = 1 + gain_sd * rng.normal(size=E)
    t = np.arange(T)
    s1 = np.exp(-((t - 8) / 3.0) ** 2) - 0.6 * np.exp(-((t - 14) / 5.0) ** 2)
    s2 = np.exp(-t / 20.0) * (t > 5)
    ex = (xy[:, 0] - xy[:, 0].mean()) / np.ptp(xy[:, 0]) + 0.5
    amps = np.linspace(0.1, 4.0, J)
    nb = neighbours(xy, pred["stim_index"])
    scale = np.mean(true_pattern[nb])
    A = np.empty((J, E, T))
    for j, a in enumerate(amps):
        A[j] = a * (np.outer(g * true_pattern, s1) + extra * scale * np.outer(ex, s2) * (1 + 0.3 * np.sin(j)))
        A[j] += noise * scale * a * rng.normal(size=(E, T))
    return A


def step9_order(templates, xy, stim_index):
    """Step 9 rule: a cell's predicted threshold rank is set by the smallest
    distance from the stimulating electrode to the cell's footprint (the
    electrodes where its EI peak-to-peak is >= S9_footprint_rel of its own
    maximum; the stimulating electrode's own EI value is ignored). The
    threshold rises monotonically with distance in every model here (Aim 3:
    1 : 2.6 : 8.5 at 0, 10, 20 um), so only the order is predicted.
    templates: list of (E, T) or (T, E) arrays. Returns min distances (m)."""
    d_e = np.hypot(*(xy - xy[stim_index]).T)
    out = []
    for V in templates:
        V = np.asarray(V, float)
        if V.shape[0] != len(xy):
            V = V.T
        p2p = V.max(1) - V.min(1)
        p2p[stim_index] = 0.0
        foot = p2p >= RULE["S9_footprint_rel"] * p2p.max()
        out.append(float(d_e[foot].min()))
    return np.array(out)


def step9_score(pred_dist, observed_threshold, n_perm=20000, seed=0):
    """observed_threshold: 50% activation amplitude per cell (np.inf if the
    cell never reached 50% within listAmps)."""
    from scipy.stats import spearmanr
    obs = np.asarray(observed_threshold, float)
    big = np.nanmax(obs[np.isfinite(obs)]) * 10 if np.isfinite(obs).any() else 1.0
    o = np.where(np.isfinite(obs), obs, big)
    rho = float(spearmanr(pred_dist, o).statistic)
    rng = np.random.default_rng(seed)
    perm = np.array([spearmanr(rng.permutation(pred_dist), o).statistic for _ in range(n_perm)])
    p = float((np.sum(perm >= rho) + 1) / (n_perm + 1))
    first = int(np.argmin(o))
    top = np.argsort(pred_dist)[:RULE["S9_first_in_top"]]
    return {"spearman": rho, "perm_p": p, "first_cell": first, "predicted_top": top.tolist(),
            "first_in_top": bool(first in top),
            "pass": bool(rho >= RULE["S9_spearman"] and p < RULE["S9_perm_p"] and first in top)}
