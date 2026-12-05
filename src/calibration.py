"""R2 (Dec 5, item 14): calibrate the measurement chain on a resistor network.

A network of known resistors (each with its tolerance, or better its value
measured with a multimeter) is driven by the AD3 generator through the series
resistor, exactly like the phantom. The voltages at its nodes are read
through the same probe channel (preamp + AD3). Because the network's node
voltages follow from Ohm's and Kirchhoff's laws alone, the readings test the
whole chain (gain, offset, the current measurement) with no field model
involved.

solve_network: nodal analysis (node 0 = ground; a current source, or a
  voltage source through its series resistance).
network_band: Monte Carlo over the resistor tolerances (uniform within
  +-tol if only the nominal value is known, normal with the multimeter's SD
  if measured) and the current measurement.
calibrate: fitted chain gain (least squares through the origin, plus an
  optional offset), each node's reading against its band, and pass/fail.
"""
import numpy as np


def solve_network(n_nodes, resistors, source):
    """resistors: list of (node_a, node_b, ohms); node 0 is ground.
    source: {"type": "current", "node": k, "amps": I} or
            {"type": "voltage", "node": k, "volts": V, "series_ohm": Rs}
            (a voltage source behind Rs into node k).
    Returns node voltages v[0..n_nodes-1] (v[0] = 0) and the source current."""
    G = np.zeros((n_nodes, n_nodes)); b = np.zeros(n_nodes)
    for a, c, R in resistors:
        g = 1.0 / R
        G[a, a] += g; G[c, c] += g; G[a, c] -= g; G[c, a] -= g
    k = source["node"]
    if source["type"] == "current":
        b[k] += source["amps"]
    elif source["type"] == "voltage":
        g = 1.0 / source["series_ohm"]
        G[k, k] += g; b[k] += source["volts"] * g
    else:
        raise ValueError("source type must be 'current' or 'voltage'")
    v = np.zeros(n_nodes)
    v[1:] = np.linalg.solve(G[1:, 1:], b[1:])
    I = source["amps"] if source["type"] == "current" else (source["volts"] - v[k]) / source["series_ohm"]
    return v, float(I)


def resistor_values(net, rng=None, n=1):
    """Resistor values: measured (normal, SD) where given, else nominal with
    a uniform tolerance. Returns (n, n_resistors)."""
    out = []
    for r in net["resistors"]:
        if r.get("measured_ohm") is not None:
            sd = r.get("measured_sd_ohm", 0.0) or 0.0
            out.append(r["measured_ohm"] + (rng.normal(0, sd, n) if rng is not None else np.zeros(n)))
        else:
            tol = r["tolerance_rel"]
            out.append(r["nominal_ohm"] * (1 + (rng.uniform(-tol, tol, n) if rng is not None else np.zeros(n))))
    return np.array(out).T


def network_band(net, current_A, current_rel_sd=0.0, n=4000, seed=1):
    """Node voltages per ampere of the MEASURED source current (the phantom's
    convention: readings are divided by the current measured on channel 2),
    times current_A; Monte Carlo over the resistors and the current reading.
    Returns nominal, lo, hi (2.5 / 97.5 %) for every probed node."""
    rng = np.random.default_rng(seed)
    nodes = net["probe_nodes"]
    def per_amp(Rv):
        res = [(r["a"], r["b"], R) for r, R in zip(net["resistors"], Rv)]
        v, I = solve_network(net["n_nodes"], res, net["source"])
        return v[nodes] / I
    nom = per_amp(resistor_values(net)[0]) * current_A
    S = np.array([per_amp(Rv) for Rv in resistor_values(net, rng, n)])
    S = S * current_A * (1 + rng.normal(0, current_rel_sd, n))[:, None]
    lo, hi = np.percentile(S, [2.5, 97.5], axis=0)
    return nom, lo, hi


def calibrate(net, readings_V, reading_sd_V, current_A, current_rel_sd=0.0, fit_offset=False):
    """readings_V: chain readings at the probe nodes (already divided by the
    nominal gain, i.e. in volts at the probe). The chain gain correction g
    (and offset c) is fitted; each node passes if its reading lies in its
    band widened by the reading's own 2 SD."""
    nom, lo, hi = network_band(net, current_A, current_rel_sd)
    y = np.asarray(readings_V, float); s = np.broadcast_to(np.asarray(reading_sd_V, float), y.shape)
    X = np.column_stack([nom, np.ones_like(nom)]) if fit_offset else nom[:, None]
    W = 1 / s ** 2
    A = X.T @ (W[:, None] * X)
    coef = np.linalg.solve(A, X.T @ (W * y))
    cov = np.linalg.inv(A)
    g = float(coef[0]); c = float(coef[1]) if fit_offset else 0.0
    half = np.maximum(hi - nom, nom - lo)
    inside = np.abs(y - nom) <= half + 2 * s
    return {"nominal_V": nom.tolist(), "band_lo_V": lo.tolist(), "band_hi_V": hi.tolist(),
            "readings_V": y.tolist(), "reading_sd_V": s.tolist(), "inside": inside.tolist(),
            "all_inside": bool(inside.all()), "gain_correction": g, "gain_correction_sd": float(np.sqrt(cov[0, 0])),
            "offset_V": c, "offset_sd_V": float(np.sqrt(cov[1, 1])) if fit_offset else 0.0,
            "residual_after_fit_V": (y - X @ coef).tolist()}


# A default network (the template, notes/calibration_network_template.json):
# a 47 kOhm series resistor from the generator into a ladder that divides the
# signal down to the phantom's probe range (uV to mV per uA).
TEMPLATE = {
    "_comment": "R2 resistor-network calibration. Fill measured_ohm (multimeter) for every resistor before "
                "a committed calibration; until then the nominal value and tolerance are used and the "
                "result is PROVISIONAL. Nodes: 0 = ground (the return), 1 = the generator side of the "
                "ladder, 2-5 = probe nodes.",
    "n_nodes": 6,
    "source": {"type": "voltage", "node": 1, "volts": 5.0, "series_ohm": 47e3},
    "resistors": [
        {"a": 1, "b": 2, "nominal_ohm": 1000.0, "tolerance_rel": 0.01, "measured_ohm": None},
        {"a": 2, "b": 3, "nominal_ohm": 100.0, "tolerance_rel": 0.01, "measured_ohm": None},
        {"a": 3, "b": 4, "nominal_ohm": 10.0, "tolerance_rel": 0.01, "measured_ohm": None},
        {"a": 4, "b": 5, "nominal_ohm": 1.0, "tolerance_rel": 0.01, "measured_ohm": None},
        {"a": 5, "b": 0, "nominal_ohm": 1.0, "tolerance_rel": 0.01, "measured_ohm": None},
    ],
    "probe_nodes": [2, 3, 4, 5],
}


def missing_measurements(net):
    return [f"resistors[{i}].measured_ohm" for i, r in enumerate(net["resistors"]) if r.get("measured_ohm") is None]
