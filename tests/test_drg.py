"""Checks on the sensory neuron membrane and pad (src/drg.py).

1. rest: stays at the measured resting potential for 100 ms (22 and 37 C)
2. the simulated voltage clamp returns the measured current densities
3. one compartment against an independent ODE solver (LSODA), 37 C
4. a 17 pF cell body at 22 C needs about the current measured on Anatomic
   sensory neurons to fire (control 121 +/- 16 pA; not used to set anything):
   within a factor of 2
5. a 0.5 um axon conducts at 37 C, and stops once Nav1.7 is removed (TTX)
6. pad field: 1 V on the disk, 2a/(pi r) far away, and Laplace's equation;
   the finite-volume solver on the same disk within 5% above the pad
7. pad waveform: cathodic first, equals the plain square pulse for a huge C
"""
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from drg import (DRGMembrane, densities_from_currents, clamp_peaks, gate_curves, disk_field, pad_waveform,
                 TARGETS, ENA, EK, RESTING_MV)
from neuron import Axon

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

def cell(mem, I, on_ms, T, dt=0.0025):
    I = np.atleast_1d(np.asarray(I, float))
    r = Axon(1, 1e-3, 1e-3, dt_ms=dt, membrane=mem).run(
        T, I_inj_fn=lambda s: I[None, :] if s * dt < on_ms else 0.0, record=[0], n_axons=len(I))
    return r["t_ms"], r["traces"][:, 0, :]

# 1
dr = [np.abs(cell(DRGMembrane(celsius=T), 0.0, 0, 100, 0.01)[1] - RESTING_MV).max() for T in (22, 37)]
check("rest", max(dr) < 0.05, f"largest drift {max(dr):.1e} mV")

# 2
d, tr = densities_from_currents(), clamp_peaks()
tot = max(-(d["g17"] * i[0] + d["g18"] * i[1]).min() for i in tr.values())
r18 = max(-(d["g18"] * i[1]).min() for i in tr.values())
k = d["gk"] * tr[40][2][-1] + d["gka"] * tr[40][3][-1]
check("measured current densities reproduced", max(abs(tot / 300 - 1), abs(r18 / 30 - 1), abs(k / 300 - 1)) < 1e-3
      and TARGETS["na_total"] == 300, f"Na {tot:.1f}, TTX-R {r18:.1f}, K {k:.1f} pA/pF")

# 3
m = DRGMembrane(na_scale=5.0)
t, v = cell(m, 300.0, 0.3, 4.0, 0.001)
def ode(tt, y):
    V, g = y[0], y[1:]
    c = gate_curves(V)
    ii = ((m.g17 * g[0] ** 3 * g[1] * g[2] + m.g18 * g[3] * g[4]) * (V - ENA)
          + (m.gk * g[5] + m.gka * g[6] * g[7]) * (V - EK) + m.gl * (V - m.El))
    return [(300.0 if tt < 0.3 else 0.0) - ii] + [(a - x) / b * m.phi for x, (a, b) in zip(g, c)]
s = solve_ivp(ode, (0, 4), [RESTING_MV, *[float(c[0]) for c in gate_curves(RESTING_MV)]], t_eval=t,
              method="LSODA", max_step=0.002, rtol=1e-8, atol=1e-10)
e = abs(v.max() - s.y[0].max()); te = abs(t[v[:, 0].argmax()] - t[s.y[0].argmax()])
check("against an independent ODE solver", e < 1.0 and te < 0.02 and v.max() > 0,
      f"peak {v.max():+.2f} vs {s.y[0].max():+.2f} mV, timing {te*1e3:.0f} us apart")

# 4
pA = np.arange(20.0, 400.0, 10.0)
v = cell(DRGMembrane(celsius=22), pA / 17.0, 200, 200, 0.01)[1]
rheo = pA[np.argmax(v.max(0) > 0)]
check("current needed to fire a 17 pF cell, 22 C", (v.max(0) > 0).any() and 60 <= rheo <= 242,
      f"{rheo:.0f} pA (measured 121 +/- 16)")

# 5
def conducts(ttx):
    inj = np.zeros((200, 1)); inj[:10] = 600.0
    r = Axon(200, 5e-4, 0.5e-4, Ra_ohm_cm=100.0, dt_ms=0.005, membrane=DRGMembrane(na_scale=5.0, q10=2.5, ttx=ttx)).run(
        12.0, I_inj_fn=lambda s: inj if s * 0.005 < 0.5 else 0.0, record=[60, 160])
    x = r["traces"][:, :, 0]
    return (400e-6 / ((np.argmax(x[:, 1] > 0) - np.argmax(x[:, 0] > 0)) * 0.005e-3)) if (x > 0).any(0).all() else None
v0, v1 = conducts(False), conducts(True)
check("0.5 um axon conducts at 37 C, and not without Nav1.7", v0 is not None and 0.1 < v0 < 1.0 and v1 is None,
      f"{v0} m/s, with TTX {v1}")

# 6
R = np.array([0.0, 10e-6, 24e-6])
far = disk_field(5e-3, 0.0) / (2 * 25e-6 / (np.pi * 5e-3)) - 1
h = 0.05e-6
def lap(r, z):
    f = disk_field
    return ((f(r + h, z) - 2 * f(r, z) + f(r - h, z)) + (f(r + h, z) - f(r - h, z)) * h / (2 * r)
            + (f(r, z + h) - 2 * f(r, z) + f(r, z - h))) / h ** 2
L = max(abs(lap(r, z)) * 25e-6 ** 2 for r, z in [(10e-6, 5e-6), (30e-6, 3e-6), (60e-6, 40e-6)])
check("pad field, exact formula", np.allclose(disk_field(R, 0.0), 1) and abs(far) < 1e-4 and L < 1e-3,
      f"far field {far:+.1e}, Laplacian {L:.1e}")
from grid import graded_axis
from fd3d import face_mask
from electrodes import stimulate, disk, interpolate_at
um = 1e-6
ax = graded_axis(-5000 * um, 5000 * um, 0.0, 1 * um, 27 * um, 1.2, 500 * um)
az = graded_axis(0.0, 5000 * um, 0.0, 1 * um, 10 * um, 1.2, 500 * um)
sh = (len(ax), len(ax), len(az))
r = stimulate(ax, ax, az, np.full(sh, 1.5), disk(ax, ax, az, (0, 0), 25 * um), "voltage", 1.0,
              face_mask(sh, ["x-", "x+", "y-", "y+", "z+"]))
q = np.array([[0, 0, 10 * um], [15 * um, 0, 10 * um], [40 * um, 0, 10 * um], [60 * um, 0, 3 * um]])
num = interpolate_at(r["phi"], ax, ax, az, q)
ex = disk_field(np.hypot(q[:, 0], q[:, 1]), q[:, 2])
check("pad field against our solver", np.max(np.abs(num / ex - 1)) < 0.05, f"solver/exact {np.round(num/ex, 3)}")

# 7
w = pad_waveform(0.005, 2.0, C_nF=1e9)
check("pad waveform", abs(w[40] + 1) < 1e-3 and abs(w[80] - 1) < 1e-3 and abs(w[-1]) < 1e-3 and w[5] == 0, "")

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
