"""Extra checks added AFTER seeing the first results (label them so).
    python runs/tissue_vs_power_robust.py ARRAYS_DIR OUT.json PART   PART = low or high"""
import sys, json
sys.argv, _a = [sys.argv[0], sys.argv[1], "/dev/null", "none"], sys.argv
import numpy as np
from scipy.optimize import least_squares
import tissue_vs_power_tests as T
from mena_falloff_causes import layer
part = _a[3]; z = np.load(_a[1] + "/slopes.npz"); D, xy = z["D"], z["xy"]; b, se = z[part], z[part + "_se"]; rng = np.random.default_rng(5); out = {}
T.SH["exponential"] = (lambda r, L: np.exp(-r / L), [([80.], [10.], [2000.])]); T.SH["grounded sheet"] = (lambda r, h: layer(r, -1 + 1e-9, h), [([140.], [20.], [1500.])])
NM = ["1/r", "1/r^2", "1/r^p", "tissue published", "tissue fitted", "grounded sheet", "exponential"]
use = (D > 1) & (D <= 600); r, s = D[use], se[use]; y = b[use] - b[D > 900].mean()
# 1. same handling, more shapes
out["AIC_far_mean_removed"] = {n: T.fit(n, r, y, s)[2] for n in NM}
# 2. each model gets its own free constant, fitted on ALL pads
ok = D > 1; R, Y, S = D[ok], b[ok], se[ok]; s0 = np.median(Y[R < 75]); a = {}
for n in NM:
    f = T.SH[n][0]; best = None
    for p0, lo, hi in (T.SH[n][1] or [([], [], [])]):
        m = lambda q: s0 * (q[0] * f(R, *q[2:]) / f(np.array([63.]), *q[2:])[0] + q[1])
        def cost(q):
            v = S ** 2 + (T.SP * (m(q) - s0 * q[1])) ** 2 + .3 ** 2; return np.sqrt(np.maximum(np.log(v) + 5 * np.log1p((Y - m(q)) ** 2 / v / 3) + 5, 0))
        o = least_squares(cost, [1., .02] + p0, bounds=([.02, -.5] + lo, [50., .5] + hi), x_scale=[1., .02] + [max(abs(v), .1) for v in p0], max_nfev=40); c = 2 * o.cost - 5 * len(R) + 2 * len(o.x)
        if best is None or c < best[0]: best = (c, o.x)
    a[n] = [float(best[0])] + [round(float(v), 3) for v in best[1]]
out["AIC_all_pads_free_constant"] = a
# 3. block resampling: neighbouring pads move together (12 sectors x 3 distance zones), sectors held out
th = np.arctan2(*(xy[use] - xy[403]).T); s6 = ((th + np.pi) / (np.pi / 3)).astype(int) % 6; blk = (((th + np.pi) / (np.pi / 6)).astype(int) % 12) * 3 + np.digitize(r, [250, 425]); ub = np.unique(blk)
sm = np.array([np.median(y[np.argsort(abs(np.log(r / q)))[:15]]) for q in r]); var = s ** 2 + (T.SP * sm) ** 2 + .3 ** 2; I, J = np.triu_indices(len(r), 1); w = 1 / np.sqrt(var[I] + var[J]); E = {}
for n in NM:
    m = np.zeros(len(r))
    for k in range(6): t = s6 != k; A, q, _ = T.fit(n, r[t], y[t], s[t]); m[~t] = A * T.curve(n, q, r[~t])
    E[n] = np.abs((y[I] - y[J]) - (m[I] - m[J])) * w
W = np.array([np.bincount(rng.choice(ub, len(ub)), minlength=blk.max() + 1)[blk] for _ in range(1000)], float); P = W[:, I] * W[:, J]; t = P.sum(1)
out["pair_error"] = {n: float(e.mean()) for n, e in E.items()}
out["pair_error_block_CI"] = {f"{a} minus {c}": [float(E[a].mean() - E[c].mean()), *np.percentile((P @ (E[a] - E[c])) / t, [2.5, 97.5]).tolist()] for a, c in [("tissue fitted", "1/r^p"), ("tissue fitted", "1/r^2"), ("tissue published", "1/r^2"), ("tissue published", "1/r"), ("tissue fitted", "exponential"), ("tissue fitted", "grounded sheet")]}
# 4. where is the direction pattern?
ang = np.degrees(th)
for lo, hi in ((55, 145), (145, 250), (250, 400), (400, 600)):
    k = (r >= lo) & (r < hi); X = np.c_[np.ones(k.sum()), np.cos(2 * th[k]), np.sin(2 * th[k])]; c = np.linalg.lstsq(X, y[k], rcond=None)[0]; out[f"direction {lo}-{hi} um"] = {"mean_uV_per_uA": float(c[0]), "two_fold_amplitude": float(np.hypot(*c[1:])), "strong_axis_deg_from_y": float(.5 * np.degrees(np.arctan2(c[2], c[1]))), "n": int(k.sum())}
json.dump(out, open(_a[2], "w"), indent=1); T.show(out)
