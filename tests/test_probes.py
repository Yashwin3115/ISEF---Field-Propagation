"""Step 29 / 6E (Dec 5, item 15): probe predictions, SYNTHETIC checks.

1. three-tip second difference of a point source 1/(2 pi sigma r) along a
   line at height h equals d^2 x the analytic second derivative (to O(d^2))
2. bent probe: at 0 deg it equals the straight probe; for V linear in space
   (uniform field) the straight second difference is 0 and the bent one is
   d (cos th - 1) E-component -- the first-derivative term a bend picks up
3. RC chain: a step drive (quadratic tap potentials) against the exact
   eigen-solution of the linear ODE; first-order convergence in dt
4. noise floor: k sqrt(6) x one averaged reading; required inputs refuse
   a committed prediction; quick fills them and lists them
"""
import sys
import json
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from probes import (second_difference, bent_vectors, rc_chain_response, noise_floor, PROBE_SETUP,
                    resolve_probe_setup, missing_probe_inputs)

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

sig, h, d = 1.5, 1e-3, 0.1e-3
V = lambda P: 1 / (2 * np.pi * sig * np.linalg.norm(P, axis=1))
x = np.array([2e-3, 5e-3, 10e-3])
C = np.column_stack([x, np.zeros(3), np.full(3, h)])
s2 = second_difference(V, C, [-1, 0, 0], [1, 0, 0], d)
r = np.hypot(x, h)
d2 = (3 * x ** 2 / r ** 5 - 1 / r ** 3) / (2 * np.pi * sig)
check("three-tip probe = d^2 x second derivative", np.allclose(s2, d2 * d ** 2, rtol=2e-3),
      ", ".join(f"{a/b/d**2:.4f}" for a, b in zip(s2, d2)))

um_, up_ = bent_vectors([1, 0, 0], 0.0)
E = np.array([3.0, -2.0, 0.5])
Vlin = lambda P: P @ E
b0 = second_difference(V, C, um_, up_, d)
um45, up45 = bent_vectors([1, 0, 0], 45.0)
bl = second_difference(Vlin, C, um45, up45, d)
st = second_difference(Vlin, C, [-1, 0, 0], [1, 0, 0], d)
exp_ = d * (E @ up45 - E[0])
check("bent probe: 0 deg = straight; uniform field gives only the bend term",
      np.allclose(b0, s2) and np.allclose(st, 0, atol=1e-15) and np.allclose(bl, exp_),
      f"45 deg in a uniform field: {bl[0]:.3e} (expected {exp_:.3e})")

n, Ra, Rm, Cm = 9, 1e4, 1e6, 1e-9
k = np.arange(n) - (n - 1) / 2
Ve0 = 1e-3 * k ** 2                                   # a step drive switched on at t = 0
Lmat = np.diag(-2.0 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
Lmat[0, 0] = Lmat[-1, -1] = -1.0
M = (-np.eye(n) / Rm + Lmat / Ra) / Cm                # dVm/dt = M Vm + b
bvec = (Lmat @ Ve0) / Ra / Cm
w, U = np.linalg.eigh(M)
Vss = -np.linalg.solve(M, bvec)
def exact(t):
    c = np.linalg.solve(U, -Vss)
    return np.array([Vss + U @ (np.exp(w * tt) * c) for tt in t])
errs = []
for dt in (2e-6, 1e-6):
    t = np.arange(1, 3001) * dt
    Vm = rc_chain_response(np.repeat(Ve0[None, :], len(t), 0), dt, Ra, Rm, Cm)
    errs.append(np.max(np.abs(Vm - exact(t))) / np.max(np.abs(Vss)))
check("RC chain vs exact solution (first order in dt)", errs[1] < 2e-2 and 1.6 < errs[0] / errs[1] < 2.4,
      f"max error {errs[0]:.2e} at 2 us, {errs[1]:.2e} at 1 us (ratio {errs[0]/errs[1]:.2f}); "
      f"steady centre {Vss[n//2]*1e3:.3f} mV, membrane tau {Rm*Cm*1e6:.0f} us")

fl = noise_floor(4e-6, 3.36e-6, 20, 2.0)
one = np.hypot(4e-6 / np.sqrt(20), 3.36e-6 / np.sqrt(12))
miss = missing_probe_inputs(PROBE_SETUP)
try:
    resolve_probe_setup(PROBE_SETUP); refused = False
except SystemExit as e:
    refused = "REFUSED" in str(e)
q = resolve_probe_setup(PROBE_SETUP, quick=True)
check("noise floor; required inputs refused, quick provisional",
      abs(fl - 2 * np.sqrt(6) * one) < 1e-18 and len(miss) == 5 and refused and len(q["provisional"]) == 5,
      f"floor {fl*1e6:.2f} uV; {len(miss)} required: " + ", ".join(m.split(" (")[0] for m in miss))
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
