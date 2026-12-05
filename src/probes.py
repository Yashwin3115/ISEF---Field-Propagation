"""Plan step 29 / Part 6E (Dec 5, item 15): how sharply the potential curves,
measured with probes, predicted from the committed tank field.

  6E.1 three-tip probe   second difference V(x-d) - 2 V(x) + V(x+d) along the
                         recording line (d = tip spacing): the activating
                         function times d^2. NOT PERFORMED at a position whose
                         predicted value is below the noise floor (the plan's
                         rule); the floor is the probe-channel noise of three
                         readings combined (1, -2, 1) -> sqrt(6) x one reading,
                         averaged over the planned traces, k = 2.
  6E.2 bent probe        the same three tips with the outer one bent by an
                         angle (30 or 45 deg; a parameter) in the horizontal
                         plane: a curved fibre's second difference picks up
                         the first-derivative x curvature term.
  6E.3 edge scan         the three-tip probe, oriented radially, scanned across
                         the disk edge: the equipotential disk's current
                         crowds at its rim, so the second difference peaks
                         there; a uniform-current disk does not.
  RC chain               a passive cable built from resistors and capacitors
                         (axial R_a between nodes, membrane R_m || C_m from
                         each node to its tank tap): the membrane voltage is
                         driven by the second difference of the tap potentials
                         (the activating function of the chain).
                         R_a, R_m and C_m are REQUIRED placeholders: a
                         committed prediction refuses until they are measured.
"""
import numpy as np

PROBE_SETUP = {
    "_comment": "Step 29 probes. Values marked None are REQUIRED (measured) before a committed prediction; "
                "--quick uses the PROVISIONAL stand-ins below and says so.",
    "three_tip_spacing_mm": None,                 # printed design 1.0 mm; MEASURE the printed probe
    "bent_angles_deg": [30.0, 45.0],              # parameter: both are predicted
    "edge_scan_mm": [0.0, 8.0, 0.25],             # start, stop, step of the probe centre from the disk centre
    "n_traces_averaged": 20,
    "noise_floor_k": 2.0,
    "rc_chain": {"n_nodes": 11, "tap_pitch_mm": None, "R_axial_ohm": None, "R_membrane_ohm": None,
                 "C_membrane_F": None},
    "current_A": 1.0e-4,
    "pulse_width_us": [100.0, 200.0, 500.0],
}
PROBE_PROVISIONAL = {"three_tip_spacing_mm": 1.0, "rc_chain.tap_pitch_mm": 1.0, "rc_chain.R_axial_ohm": 1.0e4,
                     "rc_chain.R_membrane_ohm": 1.0e6, "rc_chain.C_membrane_F": 1.0e-8}


def missing_probe_inputs(ps):
    miss = []
    if ps.get("three_tip_spacing_mm") is None:
        miss.append("three_tip_spacing_mm (measure the printed probe)")
    for k in ("tap_pitch_mm", "R_axial_ohm", "R_membrane_ohm", "C_membrane_F"):
        if ps["rc_chain"].get(k) is None:
            miss.append(f"rc_chain.{k} (measured component value)")
    return miss


def resolve_probe_setup(ps, quick=False):
    """Fill blanks with stand-ins on --quick; refuse otherwise."""
    miss = missing_probe_inputs(ps)
    if miss and not quick:
        raise SystemExit("REFUSED: required probe inputs are blank -- " + "; ".join(miss))
    out = {**ps, "rc_chain": dict(ps["rc_chain"])}
    prov = []
    for k, v in PROBE_PROVISIONAL.items():
        if k.startswith("rc_chain."):
            kk = k.split(".", 1)[1]
            if out["rc_chain"].get(kk) is None:
                out["rc_chain"][kk] = v; prov.append(k)
        elif out.get(k) is None:
            out[k] = v; prov.append(k)
    out["provisional"] = prov
    return out


def second_difference(Vfun, centre, u_minus, u_plus, d):
    """V(c + d u_plus) - 2 V(c) + V(c + d u_minus) for points (n, 3) and unit vectors."""
    c = np.atleast_2d(centre)
    return Vfun(c + d * np.asarray(u_plus)[None, :]) - 2 * Vfun(c) + Vfun(c + d * np.asarray(u_minus)[None, :])


def bent_vectors(u, angle_deg, w=(0.0, 0.0, 1.0)):
    """Straight back tip along -u, bent front tip at angle from +u towards n = w x u (horizontal plane)."""
    u = np.asarray(u, float); u = u / np.linalg.norm(u)
    n = np.cross(np.asarray(w, float), u); n = n / np.linalg.norm(n)
    th = np.radians(angle_deg)
    return -u, np.cos(th) * u + np.sin(th) * n


def noise_floor(noise_at_probe_V, lsb_at_probe_V, n_traces, k=2.0):
    """k x the SD of a (1, -2, 1) combination of three averaged plateau readings."""
    one = np.hypot(noise_at_probe_V / np.sqrt(n_traces), lsb_at_probe_V / np.sqrt(12))
    return k * np.sqrt(6.0) * one


def rc_chain_response(Ve, dt, R_a, R_m, C_m):
    """Passive cable of len(Ve[0]) nodes, sealed ends. Ve: (n_t, n) tap
    potentials. Implicit Euler on
        C_m dVm/dt = -Vm/R_m + (L Vm)/R_a + (L Ve)/R_a,
    L = second-difference operator with sealed ends. Returns Vm (n_t, n)."""
    Ve = np.asarray(Ve, float)
    nt, n = Ve.shape
    L = np.diag(-2.0 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    L[0, 0] = L[-1, -1] = -1.0
    A = np.eye(n) * (C_m / dt + 1 / R_m) - L / R_a
    Ainv = np.linalg.inv(A)
    Vm = np.zeros((nt, n)); v = np.zeros(n)
    for i in range(nt):
        v = Ainv @ (C_m / dt * v + (L @ Ve[i]) / R_a)
        Vm[i] = v
    return Vm
