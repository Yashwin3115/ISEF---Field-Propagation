"""Checks of src/neuron3d.py (whole neuron). Run: python tests/test_neuron3d.py

1. A straight cable built by Cell and pulsed from outside gives the same V(t)
   as src/neuron.py's Axon (same equations, separate assembly).
2. Passive steady state: input conductance of a soma with one long dendrite
   against the exact cable formula.
3. Charge: a uniform outside potential does nothing to a branched cell.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from neuron import Axon, SegmentedMembrane
from neuron3d import (Cell, Simulator, straight_sections, read_swc, AXON, DEND, SOMA, RA_OHM_CM)

ok = []
# 1
N, DX, DT = 200, 2.0, 0.001
c = Cell(straight_sections(N * DX, 0.5), 0, h_near=DX, ais_um=(4, 44))
sim = Simulator(c, dt_ms=DT)
m = np.flatnonzero(c.is_membrane)
x = c.pos[:, 0]
phi = 1e4 / np.sqrt((x - 26) ** 2 + 25)                      # V per A, any smooth bump
iu = np.r_[np.full(200, 1e-4), np.full(200, -1e-4)]
a = sim.run(phi, iu, [1.0], 1.2, record_every=1)["V"][:, m, 0]
s = (np.arange(N) + 0.5) * DX
g = np.where((s >= 4) & (s < 44), 30000.0, 8000.0)
ax = Axon(n=N, dx_cm=DX * 1e-4, d_cm=1e-4, Ra_ohm_cm=RA_OHM_CM, dt_ms=DT, membrane=SegmentedMembrane(g))
ax.V0, ax.g0 = sim.V0[m], [q[m] if np.ndim(q) and len(q) == c.n else q for q in sim.g0]
Ve = (phi[m] * 1e3)[:, None]
b = ax.run(1.2, Ve_fn=lambda k: Ve * iu[k] if k < len(iu) else None, record=list(range(N)))["traces"][:, :, 0]
err = np.abs(a - b).max()
ok.append(len(m) == N and err < 0.05 and a.max() > 20)
print(f"1. straight cable vs src/neuron.py: largest difference {err:.1e} mV over a full spike (peak {a.max():+.0f} mV)")
# 2
r, L, R = 0.5, 3000.0, 8.0
c = Cell(straight_sections(L, r, DEND), R, h_near=2.0)
gm = 1e3 / 30000.0                                           # mS/cm^2
Vp = np.zeros(c.n); I = np.zeros(c.n); I[0] = 1e-6           # 1 nA (uA x 1e-3) into the soma centre
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
V = spsolve((diags([c.area * gm], [0]) - c.lap).tocsc(), I)
lam = np.sqrt((30000.0 * 2 * r * 1e-4) / (4 * RA_OHM_CM))    # cm
g_inf = np.pi * (r * 1e-4) ** 2 / (RA_OHM_CM * lam) * 1e3
exact = 4 * np.pi * (R * 1e-4) ** 2 * gm + g_inf * np.tanh(L * 1e-4 / lam)
got = 1e-6 / V[c.soma_nodes].mean()
ok.append(abs(got / exact - 1) < 0.005)
print(f"2. input conductance of soma + dendrite: {got:.4e} mS, exact cable formula {exact:.4e} ({100 * (got / exact - 1):+.2f}%)")
# 3
secs, rs = read_swc(ROOT / "data" / "neuromorpho" / "Buccino_Hierlemann_Cell2.swc")
c = Cell(secs, rs, pad_xy_um=(0, 0))
push = c.lap @ np.full(c.n, 1000.0)
ok.append(np.abs(push).max() < 1e-9 * np.abs(c.lap).max() * 1000 and abs(c.lap - c.lap.T).max() < 1e-15)
print(f"3. real cell, {c.n} nodes: uniform outside voltage pushes no current; axial conductances symmetric")
print("PASS" if all(ok) else "FAIL")
sys.exit(not all(ok))
