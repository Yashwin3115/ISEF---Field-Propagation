"""Aim 2 additions (Dec 5), SYNTHETIC:

1. hybrid template: rank 0 is the physics template exactly; when the true
   artifact = physics shape + a rank-1 extra pattern inside the artifact
   window, rank 1 recovers the extra pattern (and nothing outside the window)
2. hybrid degrees of freedom: physics 3 + r (n_el + n_t - r)
3. S1 precision / recall / F1 from counts, edge cases included
4. one detection threshold for all methods: on the same trace, a better
   artifact estimate never lowers recall at a fixed k
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from recovery import hybrid_template, hybrid_dof, precision_recall_f1, detect_fast

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

rng = np.random.default_rng(1)
n_el, n_t = 40, 120
t = np.arange(n_t)
win = (t >= 10) & (t < 60)
shape = np.where(win, np.exp(-(t - 10) / 8.0), 0.0)
Z = rng.uniform(0.2, 1.0, n_el)
phys = Z[:, None] * shape[None, :] * 1e-3
g = rng.normal(0, 1, n_el); h = np.where(win, np.sin((t - 10) / 6.0), 0.0)
extra = 2e-5 * g[:, None] * h[None, :]
M = phys + extra
U = np.ones_like(M, bool)

# 1
T0, c0 = hybrid_template(M, U, phys, 0, win)
T1, c1 = hybrid_template(M, U, phys, 1, win)
err = np.abs(T1 - M).max() / np.abs(extra).max()
check("hybrid: rank 0 = physics; rank 1 recovers the extra pattern, zero outside the window",
      np.array_equal(T0, phys) and not c0.any() and err < 1e-10 and not c1[:, ~win].any(),
      f"rank-1 residual {err:.1e} of the extra pattern")

# 2
check("hybrid degrees of freedom", hybrid_dof(n_el, win.sum(), 0) == 3
      and hybrid_dof(n_el, win.sum(), 2) == 3 + 2 * (n_el + win.sum() - 2),
      f"r=2: {hybrid_dof(n_el, win.sum(), 2)}")

# 3
a = precision_recall_f1(8, 2, 10); b = precision_recall_f1(0, 0, 5); c = precision_recall_f1(0, 3, 0)
check("S1 precision / recall / F1",
      abs(a["precision"] - 0.8) < 1e-12 and abs(a["recall"] - 0.8) < 1e-12 and abs(a["f1"] - 0.8) < 1e-12
      and b["precision"] is None and b["recall"] == 0 and b["f1"] is None
      and c["precision"] == 0 and c["recall"] is None,
      f"8 hits, 2 false, 10 true -> P {a['precision']:.2f} R {a['recall']:.2f} F1 {a['f1']:.2f}")

# 4
sig = 1e-5
y = M + rng.normal(0, sig, M.shape)
spk = [(k, 30) for k in range(0, n_el, 3)]
for k, s_ in spk:
    y[k, s_] -= 12 * sig
sigma = np.full(n_el, sig)
def rec(tmpl):
    e, s = detect_fast(y - tmpl, U, sigma, 5.0)
    got = set(zip(e.tolist(), s.tolist()))
    return sum((k, s_) in got for k, s_ in spk) / len(spk)
r_none, r_phys, r_hyb = rec(np.zeros_like(M)), rec(phys), rec(T1)
check("same threshold for all methods: better template, recall not lower",
      r_hyb >= r_phys >= r_none and r_hyb == 1.0, f"recall none {r_none:.2f}, physics {r_phys:.2f}, hybrid {r_hyb:.2f}")

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
