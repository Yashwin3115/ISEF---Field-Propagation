"""Human sensory (DRG) neuron membrane, and the 50 um Axion pad it sits on.

WHY. Aim 3 so far used Mainen-Sejnowski channels (cortical neuron). The Kolber
lab records from Anatomic RealDRG cells: human iPSC-derived SENSORY neurons,
which use different sodium and potassium channels.

CHANNELS (kinetics as printed in Verma et al., arXiv:2001.04915, Appendix A,
Eqs. 7-28, a small-DRG-neuron model; they credit Sheets et al. 2007 and
Choi & Waxman 2011 for the sodium channels and K_A, Schild et al. 1994 for K_dr):
    Nav1.7  m^3 h s   the TTX-sensitive channel that starts the spike
    Nav1.8  m h       TTX-resistant
    K_dr    n         delayed rectifier
    K_A     n h       transient
    leak
The rates are taken as room-temperature values (22 C, ASSUMED: the source
states no temperature) and sped up by Q10^((T-22)/10) for 37 C.

HOW MUCH OF EACH CHANNEL. Not copied from the source's rat-based cell: set
from voltage-clamp measurements on RealDRG cells themselves (Stem Cell Res
Ther 2024, 10.1186/s13287-024-03696-2, automated patch clamp, days 16-35):
    total sodium current          279-339 pA/pF   -> 300 used
    TTX-resistant sodium current   27-31  pA/pF   -> 30 used
    potassium current             216-457 pA/pF   -> 300 used
    rest (same protocol, manual)  -68 to -75 mV   -> -71 used
densities_from_currents() runs a simulated voltage clamp and picks the maximal
conductances that give those peaks. ASSUMED: hold -100 mV; sodium peak over
steps -60..+40 mV; potassium at +40 mV after 50 ms; bath E_Na, E_K as in the model.

Units as in neuron.py: mV, ms, mS/cm^2, uA/cm^2, uF/cm^2 (1 pA/pF = 1 uA/cm^2
at 1 uF/cm^2).
"""
import numpy as np
from scipy.optimize import brentq

T_REF = 22.0
RESTING_MV = -71.0
TARGETS = {"na_total": 300.0, "na_ttxr": 30.0, "k_total": 300.0}       # pA/pF
G_VERMA = {"g17": 18.0, "g18": 7.0, "gk": 4.78, "gka": 8.33, "gl": 0.0575}   # source's own cell
ENA, EK = 67.1, -84.7


def _sig(x):
    return 1.0 / (1.0 + np.exp(np.clip(x, -500, 500)))


def gate_curves(V):
    """Steady state and time constant (ms, at T_REF) of every gate."""
    V = np.asarray(V, float)
    ab = lambda a, b: (a / (a + b), 1 / (a + b))
    am, bm = 15.5 * _sig(-(V - 5) / 12.08), 35.2 * _sig((V + 72.7) / 16.7)
    ah = 0.38685 * _sig((V + 122.35) / 15.29)
    bh = -0.00283 + 2.00283 * _sig(-(V + 5.5266) / 12.70195)
    bh = np.maximum(bh, 0.0)                     # the fit dips below 0 at very negative V
    as_ = 0.00003 + 0.00092 * _sig((V + 93.9) / 16.6)
    bs = 132.05 - 132.05 * _sig((V - 384.9) / 28.5)
    am8, bm8 = 2.85 - 2.839 * _sig((V - 1.159) / 13.95), 7.6205 * _sig((V + 46.463) / 8.8289)
    th8 = 1.218 + 42.043 * np.exp(-(V + 38.1) ** 2 / (2 * 15.19 ** 2))
    x = V + 14.273
    small = np.abs(x) < 1e-6
    an = np.where(small, 0.01265, 0.001265 * x / np.where(small, 1.0, -np.expm1(-x / 10)))
    bn = 0.125 * np.exp(np.clip(-(V + 55) / 2.5, -500, 500))
    return [ab(am, bm), ab(ah, bh), ab(as_, bs), ab(am8, bm8), (_sig((V + 32.2) / 4), th8),
            (_sig(-(V + 14.62) / 18.38), 1 / (an + bn) + 1),
            (_sig(-(V + 5.4) / 16.4) ** 4, 0.25 + 10.04 * np.exp(-(V + 24.67) ** 2 / (2 * 34.8 ** 2))),
            (_sig((V + 49.9) / 4.6), 20 + 50 * np.exp(-(V + 40) ** 2 / (2 * 40 ** 2)))]


def clamp_peaks(hold=-100.0):
    """Peak current per unit maximal conductance (mV) for each channel in a
    simulated room-temperature voltage clamp: Nav1.7+Nav1.8 traces, and K at +40."""
    t = np.arange(0, 50, 0.005)
    g0 = [float(c[0]) for c in gate_curves(hold)]
    def traces(V):
        x = [inf + (a - inf) * np.exp(-t / tau) for a, (inf, tau) in zip(g0, gate_curves(V))]
        return x[0] ** 3 * x[1] * x[2] * (V - ENA), x[3] * x[4] * (V - ENA), x[5] * (V - EK), x[6] * x[7] * (V - EK)
    return {V: traces(float(V)) for V in range(-60, 41, 5)}


def densities_from_currents(na_total=300.0, na_ttxr=30.0, k_total=300.0, ka_ratio=G_VERMA["gka"] / G_VERMA["gk"]):
    """Maximal conductances (mS/cm^2) that reproduce measured current densities (pA/pF)."""
    tr = clamp_peaks()
    g18 = na_ttxr / max(-i[1].min() for i in tr.values())
    f = lambda g17: max(-(g17 * i[0] + g18 * i[1]).min() for i in tr.values()) - na_total
    g17 = brentq(f, 0.0, 1000.0) if na_total > na_ttxr else 0.0
    kd, ka = tr[40][2][-1], tr[40][3][-1]
    gk = k_total / (kd + ka_ratio * ka)
    return {"g17": float(g17), "g18": float(g18), "gk": float(gk), "gka": float(gk * ka_ratio)}


class DRGMembrane:
    """Drop-in membrane for neuron.Axon. na_scale multiplies the
    Nav1.7 density (axon vs cell body). Nav1.8 stays at its measured density:
    scaling it too would let the axon keep firing in TTX, which RealDRG cells do
    not. ttx=True removes Nav1.7."""
    TABLE = np.arange(-400.0, 400.0 + 1e-9, 0.05)

    def __init__(self, dens=None, celsius=37.0, q10=3.0, na_scale=1.0, k_scale=1.0, ttx=False,
                 v_rest=RESTING_MV, gl=G_VERMA["gl"], C=1.0):
        d = dict(dens or densities_from_currents(**TARGETS))
        self.g17 = 0.0 if ttx else d["g17"] * na_scale
        self.g18, self.gk, self.gka = d["g18"], d["gk"] * k_scale, d["gka"] * k_scale
        self.C, self.gl, self.V_rest = C, gl, v_rest
        self.phi = q10 ** ((celsius - T_REF) / 10)
        self.name = f"human DRG neuron, {celsius:g} C"
        # leak reversal that puts rest at v_rest (as measured), with every channel in place
        # (TTX does not move the leak: compute it with Nav1.7 present)
        g = [float(c[0]) for c in gate_curves(v_rest)]
        i = ((d["g17"] * na_scale * g[0] ** 3 * g[1] * g[2] + self.g18 * g[3] * g[4]) * (v_rest - ENA)
             + (self.gk * g[5] + self.gka * g[6] * g[7]) * (v_rest - EK))
        self.El = v_rest + i / gl
        c = gate_curves(self.TABLE)
        self._inf = [a[0] for a in c]
        self._rate = [self.phi / a[1] for a in c]
        self._dt = None

    def init_gates(self, V):
        return [c[0] for c in gate_curves(V)]

    def update_gates(self, V, g, dt):
        if self._dt != dt:
            self._dec, self._dt = [np.exp(-dt * r) for r in self._rate], dt
        k = np.clip((V + 400.0) * 20.0 + 0.5, 0, len(self.TABLE) - 1).astype(np.int32)
        for x, inf, dec in zip(g, self._inf, self._dec):
            xi = inf[k]
            x[:] = xi + (x - xi) * dec[k]

    def conductances(self, g):
        gna = self.g17 * g[0] ** 3 * g[1] * g[2] + self.g18 * g[3] * g[4]
        gk = self.gk * g[5] + self.gka * g[6] * g[7]
        return gna + gk + self.gl, gna * ENA + gk * EK + self.gl * self.El


# --- the electrode -------------------------------------------------------------------------------

def disk_field(r_m, z_m, a_m=25e-6):
    """Exact potential of an equipotential disk on an insulating floor with a far
    return, per volt on the disk (Newman 1966; the same solution the solver is
    verified against)."""
    s = np.sqrt((r_m - a_m) ** 2 + z_m ** 2) + np.sqrt((r_m + a_m) ** 2 + z_m ** 2)
    return 2 / np.pi * np.arcsin(np.clip(2 * a_m / s, 0, 1))


def pad_waveform(dt_ms, t_end_ms, phase_ms=0.2, C_nF=50.0, R_series=0.0, R_sol=1 / (4 * 1.5 * 25e-6),
                 t0_ms=0.1, sub=10, cathodic_first=True):
    """Fluid potential at the pad per volt set on the stimulator, averaged over
    each time step. Series circuit of interface.py: R_series, C, R_sol."""
    from interface import biphasic, circuit_current
    n = int(round(t_end_ms / dt_ms))
    t = (np.arange(n * sub) + 0.5) * dt_ms / sub * 1e-3
    A = -1.0 if cathodic_first else 1.0
    i = circuit_current(t, biphasic(A, phase_ms * 1e-3, t0_ms * 1e-3), R_sol, C_nF * 1e-9, R_buf=R_series)
    return (i * R_sol).reshape(n, sub).mean(1)
