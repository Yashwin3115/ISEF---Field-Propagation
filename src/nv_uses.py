"""NV-magnetometer uses (Dec 5, item 16 extensions; Yashwin's request "can we
do all of them"). SIMULATED only: no NV hardware is modelled beyond a white
field noise of NV_SENSITIVITY (Barry et al. 2016) and the four NV axes.

Idea 3  direction: read the field component perpendicular to the stimulus
        field (vector magnetometry), or project on one of the four NV axes.
Idea 4  feed cancellation: a paired feed + return line, and a gradiometer
        (difference of two sensor spots).
Idea 1  current camera: identify the return location from a B map.
Idea 2  magnetic reference for artifact removal (src/nv_reference.py).
Idea 5  averaging time for the axon's field.
"""
import numpy as np
from magnetic import NV_SENSITIVITY, biot_savart_segments

NV_AXES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)
ETA = NV_SENSITIVITY["eta_T_per_rtHz"]


def rotz(v, th):
    c, s = np.cos(th), np.sin(th)
    v = np.asarray(v, float)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def perp_ratio(Bs, Bax, delta_deg):
    """Stimulus/axon ratio for the component perpendicular to the stimulus
    field, when the stimulus direction is known (or the sensor aligned) to
    within delta_deg: the stimulus leaks in as |Bs| sin(delta). The axon
    keeps its component perpendicular to the stimulus direction."""
    Bs, Bax = np.asarray(Bs, float), np.asarray(Bax, float)
    e = Bs / np.linalg.norm(Bs)
    ax_perp = np.linalg.norm(Bax - (Bax @ e) * e)
    return float(np.linalg.norm(Bs) * np.sin(np.radians(delta_deg)) / max(ax_perp, 1e-300)), float(ax_perp)


def axis_ratios(Bs, Bax, axes=NV_AXES):
    """|Bs . n| / |Bax . n| for each NV axis n."""
    return np.abs(axes @ Bs) / np.maximum(np.abs(axes @ Bax), 1e-300)


def averaging_time(B, snr=1.0, eta=ETA):
    """Seconds of averaging for SNR `snr` on a field B with white noise eta."""
    return (snr * eta / np.asarray(B, float)) ** 2


def polyline_B(path, I, pts):
    """B (m, 3) of a current I flowing along the polyline path (k, 3), in
    the order the points are given."""
    path = np.asarray(path, float)
    return biot_savart_segments(path[:-1], path[1:], I, pts)


def gradiometer_ratio(Bs1, Bs2, Ba1, Ba2):
    """Stimulus/axon ratio of the difference of two sensor spots (vector
    magnitude of the differences)."""
    return float(np.linalg.norm(np.asarray(Bs1) - Bs2) / max(np.linalg.norm(np.asarray(Ba1) - Ba2), 1e-300))


def trials_needed(B, t_eff=1e-3, snr=5.0, eta=ETA):
    """Idea 5: repeated stimuli (spike-triggered averaging) needed to see a
    spike of peak field B with SNR `snr`, the spike's useful duration t_eff
    (matched filter): N = (snr eta / B)^2 / t_eff, rounded up."""
    return np.ceil(averaging_time(B, snr, eta) / t_eff)
