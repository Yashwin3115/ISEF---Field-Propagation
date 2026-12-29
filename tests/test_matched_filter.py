"""Matched filter: known answers. python tests/test_matched_filter.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from matched_filter import matched_score, detect_matched, PRE, POST_S

rng = np.random.default_rng(0)
t = np.arange(-PRE, POST_S)
w = (-np.exp(-0.5 * (t / 2.0) ** 2) + 0.4 * np.exp(-0.5 * ((t - 7) / 4.0) ** 2))[None] * 100e-6
sig = np.array([10e-6])
u = np.ones((1, 200000), bool)
z, _ = matched_score(rng.normal(0, 10e-6, u.shape), u, sig, w)
assert abs(np.std(z[0, 100:-100]) - 1) < 0.02, "noise-only score must have SD 1"
print("PASS  noise-only score has SD", round(float(np.std(z[0, 100:-100])), 3))

x = np.zeros((1, 200)); x[0, 60 - PRE:60 + POST_S] += w[0]; x[0, 130 - PRE:130 + POST_S] += 0.13 * w[0]
e, s = detect_matched(x, np.ones_like(x, bool), sig, w, 3.0)
assert list(s) == [60], s
print("PASS  finds the full spike at its true sample, once, and rejects a 13% mini-spike")

y = x.copy(); uu = np.ones_like(x, bool); uu[0, 52:59] = False; y[0, 52:59] = 3e-3
e, s = detect_matched(y, uu, sig, w, 3.0)
assert list(s) == [60], s
print("PASS  still finds it when the start of the spike was lost to a saturated amplifier")
print("ALL PASS")
