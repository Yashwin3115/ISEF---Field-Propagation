"""Shared set-up for the Aim 3 numerical and criterion studies (Hub #1, #5;
later #3, #4): the production field, the pulse current, the axons, and the
activation criterion read from notes/aim3_criteria.json.

The representative cases are the production ones (runs/aim3_activation.py):
MaxOne provisional settings, top-plate return, |Z| 300 kOhm, biphasic
200 us/phase starting at 0.1 ms; a straight 1 um unmyelinated axon, 2 mm,
Mainen-Sejnowski channels at 37 C with Na 8000 pS/um^2, 1 um above the chip,
parallel to the pad's 8.75 um side, at sideways offsets 0 ("over the pad"),
10 and 20 um.
"""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from maxone import transfer_run, electrode_xy, CHIPS, PROVISIONAL, um, mm
from interface import capacitance_from_impedance, biphasic, circuit_current
from neuron import Axon, MainenMembrane, straight_axon_points, thresholds

ROOT = Path(__file__).resolve().parent.parent
CRITERIA_FILE = ROOT / "notes" / "aim3_criteria.json"

LENGTH = 2 * mm
D_AXON_CM = 1e-4
RA = 150.0
GNA = 8000.0
Z0 = 1 * um
T_PULSE_MS = 0.1
PHASE_S = 200e-6
OFFSETS_UM = [0.0, 10.0, 20.0]
GRID_FULL = dict(n_pad=8, growth=1.10, h_array=50 * um, h_far=0.5 * mm)
GRID_QUICK = dict(n_pad=4, growth=1.2, h_array=100 * um, h_far=1.0 * mm)


def load_criteria():
    c = json.loads(CRITERIA_FILE.read_text())
    if c.get("version") != "aim3-criteria-v1":
        raise ValueError(f"{CRITERIA_FILE}: expected version aim3-criteria-v1, found {c.get('version')}")
    return c


def production_field(quick=False):
    """Solved field (V per A) as a cubic interpolator on a box around the pad,
    plus the pad-to-return resistance, sigma and the pad centre."""
    p = dict(PROVISIONAL)
    sx, sy = electrode_xy(*p["stim_col_row"])
    r = transfer_run({}, verbose=False, **(GRID_QUICK if quick else GRID_FULL))
    x, y, z, phi = r["x_grid"], r["y_grid"], r["z_grid"], r["phi_per_A"]
    half = LENGTH / 2 + 0.3 * mm
    bx = (x > sx - half) & (x < sx + half)
    by = (y > sy - half) & (y < sy + half)
    bz = z < 80 * um
    field = RegularGridInterpolator((x[bx], y[by], z[bz]), phi[np.ix_(bx, by, bz)], method="cubic",
                                    bounds_error=True)
    return {"field": field, "R_sol": r["R_solution_ohm"], "sigma": p["sigma_S_per_m"], "sx": sx, "sy": sy,
            "C": capacitance_from_impedance(CHIPS[p["chip"]]["z_1kHz"][0]), "unknowns": r["grid"]["unknowns"]}


def pulse_end_ms(phase_s=PHASE_S):
    return T_PULSE_MS + 2 * phase_s * 1e3


def unit_current(F, dt_ms, t_end_ms, phase_s=PHASE_S, sub=20):
    """Current per time step (A) for a 1 V biphasic pulse, averaged over each step."""
    steps = int(round(t_end_ms / dt_ms))
    t = (np.arange(steps * sub) + 0.5) * (dt_ms / sub) * 1e-3
    i = circuit_current(t, biphasic(1.0, phase_s, T_PULSE_MS * 1e-3), F["R_sol"], F["C"])
    return i.reshape(steps, sub).mean(axis=1)


def current_fn(F, phase_s=PHASE_S):
    """i(t) for a 1 V pulse at any time t (ms), for the ODE cross-check."""
    steps = biphasic(1.0, phase_s, T_PULSE_MS * 1e-3)
    return lambda t_ms: float(circuit_current(np.array([t_ms * 1e-3]), steps, F["R_sol"], F["C"])[0])


def profiles(F, n_comp, offsets_um=OFFSETS_UM, z0=Z0, angle_deg=0.0):
    """Field along each axon (V per A), solved field and point source:
    arrays (n_comp, n_axons)."""
    th = np.deg2rad(angle_deg)
    u = np.array([np.cos(th), np.sin(th)])
    nrm = np.array([-np.sin(th), np.cos(th)])
    full, point = [], []
    for y0 in offsets_um:
        c = np.array([F["sx"], F["sy"]]) + y0 * um * nrm
        pts, _ = straight_axon_points(np.array([*c, z0]), u, LENGTH, n_comp)
        full.append(F["field"](pts))
        rr = np.sqrt((pts[:, 0] - F["sx"]) ** 2 + (pts[:, 1] - F["sy"]) ** 2 + pts[:, 2] ** 2)
        point.append(1 / (2 * np.pi * F["sigma"] * rr))
    return np.column_stack(full), np.column_stack(point)


def make_axon(n_comp, dt_ms, gna=GNA):
    return Axon(n=n_comp, dx_cm=LENGTH / n_comp * 100, d_cm=D_AXON_CM, Ra_ohm_cm=RA, dt_ms=dt_ms,
                membrane=MainenMembrane(gna_pS_um2=gna))


def check_sites(n_comp, crit_variant):
    """Compartment indices for the criterion: 'local' = nearest the pad (the
    axon centre); otherwise the compartments check_distance_um either side."""
    mid = n_comp // 2
    if crit_variant.get("check_where", "").startswith("the compartment nearest"):
        return [mid]
    step_um = LENGTH / n_comp / um
    k = int(round(crit_variant.get("check_distance_um", 500.0) / step_um))
    return [mid - k, mid + k]


def criterion(crit, name="primary"):
    """The primary criterion, or the primary with one sensitivity alternative applied."""
    base = dict(crit["primary"])
    if name != "primary":
        base.update(crit["sensitivity_alternatives"][name])
    return base


def threshold_search(axon, Phi, iu, dt_ms, cv, crit, phase_s=PHASE_S):
    """Thresholds (V) under criterion cv, with the v1 block check at 1.5 x threshold.
    Returns (thresholds, block_flags)."""
    s = crit["threshold_search"]
    until = pulse_end_ms(phase_s) + cv["window_after_pulse_end_ms"]
    t_end = len(iu) * dt_ms
    if t_end + 1e-9 < until:
        raise ValueError(f"simulation ends at {t_end} ms, before the criterion window ({until} ms)")
    sites = check_sites(axon.n, cv)
    th = thresholds(axon, Phi, iu, t_end, sites, amp_max_V=s["amplitude_range_V"][1],
                    iterations=s["iterations"], fire_level_mV=cv["level_mV"], fire_until_ms=until)
    ok = np.isfinite(th)
    block = np.zeros(len(th), bool)
    if ok.any():
        amps = np.where(ok, 1.5 * th, 0.0)
        def Ve(st):
            if st >= len(iu) or (iu[st] == 0 and (st == 0 or iu[st - 1] == 0)):
                return None
            return Phi * 1e3 * (amps * iu[st])[None, :]
        fired = axon.run(t_end, Ve_fn=Ve, n_axons=Phi.shape[1], fire_check=sites, fire_level_mV=cv["level_mV"],
                         fire_until_ms=until)["fired"]
        block = ok & ~fired
    return th, block


# ---------------------------------------------------------------- AIS axon (Dec 12, 2026)
# Main Aim 3 axon from Dec 12 on (runs/aim3_ais_main.py). The functions above
# are unchanged, so every earlier result (uniform 2 mm axon, the 4.1x) still
# reproduces exactly.
#   soma end (sealed) -> 0-5 um hillock (Na 8000) -> 5-45 um axon initial
#   segment (Na 30000) -> axon (Na 8000), 1 mm, 1 um diameter, 37 C.
# AIS position/length: Grubb & Burrone 2010 (Nature 465:1070); density ratio:
# Mainen et al. 1995 (Neuron 15:1427), Mainen & Sejnowski 1996 (ModelDB 2488).
AIS_LENGTH = 1 * mm
AIS_START_UM, AIS_END_UM = 5.0, 45.0
GNA_AIS = 30000.0


def make_ais_axon(n_comp, dt_ms, ais_um=(AIS_START_UM, AIS_END_UM), length=AIS_LENGTH,
                  gna_axon=GNA, gna_ais=GNA_AIS, settle_ms=20.0):
    """Soma-ended axon with an AIS, settled to rest. Returns (axon, residual drift mV/ms)."""
    from neuron import SegmentedMembrane, settle
    dx = length / n_comp
    s = (np.arange(n_comp) + 0.5) * dx
    g = np.full(n_comp, gna_axon)
    if ais_um is not None:
        g[(s >= ais_um[0] * um) & (s < ais_um[1] * um)] = gna_ais
    ax = Axon(n=n_comp, dx_cm=dx * 100, d_cm=D_AXON_CM, Ra_ohm_cm=RA, dt_ms=dt_ms,
              membrane=SegmentedMembrane(g))
    return ax, settle(ax, settle_ms)


def ais_profiles(F, n_comp, s_pad_um, offsets_um, length=AIS_LENGTH, z0=Z0):
    """Field along soma-ended axons (V per A) lying along +x, with the pad centre
    s_pad_um from the soma end and offsets_um sideways: (solved, point), each (n, n_axons)."""
    full, point = [], []
    for y0 in offsets_um:
        start = np.array([F["sx"] - s_pad_um * um, F["sy"] + y0 * um, z0])
        pts, _ = straight_axon_points(start, np.array([1.0, 0.0]), length, n_comp, start=True)
        full.append(F["field"](pts))
        rr = np.sqrt((pts[:, 0] - F["sx"]) ** 2 + (pts[:, 1] - F["sy"]) ** 2 + pts[:, 2] ** 2)
        point.append(1 / (2 * np.pi * F["sigma"] * rr))
    return np.column_stack(full), np.column_stack(point)


def ais_check_site(n_comp, s_pad_um, cv, length=AIS_LENGTH):
    """v1 primary criterion for a soma-ended axon: check_distance_um down the
    axon from the compartment nearest the pad."""
    dx = length / n_comp
    near = int(np.clip(np.floor(s_pad_um * um / dx), 0, n_comp - 1))
    return [near + int(round(cv["check_distance_um"] * um / dx))]
