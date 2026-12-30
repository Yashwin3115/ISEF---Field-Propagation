"""Tests A, C, D, E and the power check of notes/SEPARATION_TEST_RULES.md.
    python runs/tissue_vs_power_tests.py ARRAYS_DIR OUT.json PART     PART = low, high or power
Reads slopes.npz (artifact per uA on all pads; made by mena_slopes.py)."""
import sys, json
import numpy as np
from scipy.optimize import least_squares
from mena_falloff_causes import layer

z = np.load(sys.argv[1] + "/slopes.npz"); D, xy = z["D"], z["xy"]
far = D > 900; use = (D > 1) & (D <= 600); r = D[use]; N = len(r); SP = .3
K = lambda s: (s - 1.5) / (s + 1.5)
SH = {"1/r": (lambda r: 1 / r, None), "1/r^2": (lambda r: r ** -2., None), "1/r^p": (lambda r, p: (r / 63) ** -p, [([2.], [.3], [6.])]),
      "tissue fitted": (lambda r, ls, h: layer(r, K(np.exp(ls)), h), [([np.log(.2), 120.], [np.log(.005), 10.], [np.log(1.49), 1500.]), ([np.log(.06), 200.], [np.log(.005), 10.], [np.log(1.49), 1500.])]),
      "tissue published": (lambda r: layer(r, K(1 / 17), 200.), None)}
Dfar = D[far]
def curve(name, p, r):                         # unit at 63 um, far mean removed exactly as in the data
    f = SH[name][0]; u = f(np.array([63.]), *p)[0]; return (f(r, *p) - f(Dfar, *p).mean()) / u
def nll(y, m, se):
    v = se ** 2 + (SP * m) ** 2 + .3 ** 2; return np.log(v) + 5 * np.log1p((y - m) ** 2 / v / 3)     # student-t(4), scale matched
def fit(name, r, y, se):
    s0 = np.median(y[r < 75]); best = None
    for p0, lo, hi in (SH[name][1] or [([], [], [])]):
        fun = lambda q: np.sqrt(np.maximum(nll(y, s0 * q[0] * curve(name, q[1:], r), se) + 5, 0))
        o = least_squares(fun, [1.] + p0, bounds=([.02] + lo, [50.] + hi), x_scale=[1.] + [max(abs(v), .1) for v in p0], max_nfev=40)
        c = nll(y, s0 * o.x[0] * curve(name, o.x[1:], r), se).sum()
        if best is None or c < best[0]: best = (c, o.x)
    c, q = best; return s0 * q[0], q[1:], float(c + 2 * len(q))
RING = [(55, 70), (100, 140), (150, 190), (195, 245), (250, 320), (325, 400)]
def ringpow(r, v): 
    m = np.array([np.median(v[(r >= a) & (r < b)]) for a, b in RING]); x = np.array([np.exp(np.log(r[(r >= a) & (r < b)]).mean()) for a, b in RING])
    with np.errstate(invalid="ignore", divide="ignore"): l = np.log(m)
    return -np.diff(l) / np.diff(np.log(x)), -(l[2] - l[0]) / np.log(x[2] / x[0]), -(l[5] - l[2]) / np.log(x[5] / x[2]), x
part = sys.argv[3]; rng = np.random.default_rng(12); out = {}
if part in ("low", "high"):
    b, se = z[part], z[part + "_se"]; y = b[use] - b[far].mean(); s = se[use]; out["far_mean_removed_uV_per_uA"] = float(b[far].mean())
    F = {n: fit(n, r, y, s) for n in SH}; out["fits"] = {n: {"size_uV_per_uA_at_63um": f[0], "params": [float(v) for v in f[1]], "AIC": f[2]} for n, f in F.items()}
    # A
    p, i, o, x = ringpow(r, y); B = []
    idx = [np.flatnonzero((r >= a) & (r < c)) for a, c in RING]
    for _ in range(2000):
        j = np.concatenate([rng.choice(k, len(k)) for k in idx]); q = ringpow(r[j], y[j]); B.append(np.r_[q[0], q[1], q[2], q[2] - q[1]])
    ci = np.nanpercentile(B, [2.5, 97.5], axis=0); A = {"ring_um": x.round(0).tolist(), "measured": p.tolist(), "ci": ci[:, :5].T.tolist(), "inner": [i, *ci[:, 5]], "outer": [o, *ci[:, 6]], "outer_minus_inner": [o - i, *ci[:, 7]], "bad_draws": int(np.isnan(B).any(1).sum())}
    for n, f in F.items():
        q = ringpow(r, curve(n, f[1], r)); A[n] = {"power": q[0].tolist(), "outside": int(((q[0] < ci[0, :5]) | (q[0] > ci[1, :5])).sum()), "outer_minus_inner": float(q[2] - q[1])}
    out["A"] = A
    # C: pairs, sectors held out; weights from the data's own ring medians, same for all models
    sm = np.array([np.median(y[np.argsort(abs(np.log(r / q)))[:15]]) for q in r]); var = s ** 2 + (SP * sm) ** 2 + .3 ** 2
    I, J = np.triu_indices(N, 1); w = 1 / np.sqrt(var[I] + var[J]); th = np.arctan2(*(xy[use] - xy[403]).T); sec = ((th + np.pi) / (np.pi / 3)).astype(int) % 6; E = {}
    for n in SH:
        m = np.zeros(N)
        for k in range(6):
            t = sec != k; a, q, _ = fit(n, r[t], y[t], s[t]); m[~t] = a * curve(n, q, r[~t])
        E[n] = np.abs((y[I] - y[J]) - (m[I] - m[J])) * w
    W = [rng.multinomial(N, np.ones(N) / N) for _ in range(1000)]; P = np.array([(a[I] * a[J]) for a in W], float); tot = P.sum(1); C = {"mean_error": {n: float(e.mean()) for n, e in E.items()}}
    BE = {n: P @ e / tot for n, e in E.items()}
    for a in ("tissue fitted", "tissue published"):
        for c in ("1/r", "1/r^2", "1/r^p"): C[f"{a} minus {c}"] = [float(E[a].mean() - E[c].mean()), *np.percentile(BE[a] - BE[c], [2.5, 97.5]).tolist()]
    out["C"] = C
    # D
    hs = np.geomspace(20, 800, 30); ss = np.geomspace(.01, 1.4, 30); M = np.zeros((30, 30)); s0 = np.median(y[r < 75])
    for a, sg in enumerate(ss):
        for c, h in enumerate(hs):
            m = curve("tissue fitted", [np.log(sg), h], r)
            M[a, c] = min(nll(y, s0 * g * m, s).sum() for g in np.linspace(.4, 1.8, 57))
    ok = M - M.min() < 5.99; out["D"] = {"conductivity": ss.tolist(), "thickness": hs.tolist(), "map": (M - M.min()).round(2).tolist(), "best": [float(ss[np.unravel_index(M.argmin(), M.shape)[0]]), float(hs[np.unravel_index(M.argmin(), M.shape)[1]])],
        "conductivity_range": [float(ss[ok.any(1)].min()), float(ss[ok.any(1)].max())], "thickness_range": [float(hs[ok.any(0)].min()), float(hs[ok.any(0)].max())]}
    # E
    Ee = {}; ringid = np.digitize(r, [75, 145, 192, 247, 322, 402, 500]); X = np.c_[np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)]; dd = np.hypot(*(xy[use][:, None] - xy[use][None]).transpose(2, 0, 1)); NB = (dd > 1) & (dd < 70)
    for n in ("tissue fitted", "1/r^p"):
        a, q, _ = F[n]; m = a * curve(n, q, r); e = np.clip((y - m) / np.sqrt(s ** 2 + (SP * m) ** 2 + .3 ** 2), -3, 3)
        for k in np.unique(ringid): e[ringid == k] -= e[ringid == k].mean()
        def stat(e): c = np.linalg.lstsq(X, e, rcond=None)[0]; f = X @ c; return (f ** 2).sum() / (e ** 2).sum(), (e[:, None] * e[None] * NB).sum() / NB.sum() / (e ** 2).mean()
        t0 = stat(e); T = []
        for _ in range(2000):
            g = e.copy()
            for k in np.unique(ringid): u = np.flatnonzero(ringid == k); g[u] = rng.permutation(g[u])
            T.append(stat(g))
        T = np.array(T); c = np.linalg.lstsq(X, e, rcond=None)[0]; Ee[n] = {"direction_R2": t0[0], "p_direction": float(((T[:, 0] >= t0[0]).sum() + 1) / 2001), "coef_cos_sin_cos2_sin2": c.tolist(), "neighbour_corr": float(t0[1]), "p_neighbours": float(((T[:, 1] >= t0[1]).sum() + 1) / 2001)}
        out.setdefault("resid", {})[n] = e.tolist()
    out["E"] = Ee
elif part == "power":
    s = z["low_se"][use]
    for n, p in (("tissue published", [np.log(1 / 17), 200.]), ("tissue fitted earlier", [np.log(.18), 113.]), ("power 1.85", [1.85]), ("power 2", [2.])):
        k = "1/r^p" if n.startswith("power") else "tissue fitted"; d = []
        for _ in range(60):
            y = 79 * curve(k, p, r) * np.exp(rng.normal(0, .3, N)) + rng.normal(0, s); d.append(fit("1/r^p", r, y, s)[2] - fit("tissue fitted", r, y, s)[2])
        d = np.array(d); out[n] = {"AIC_power_minus_tissue_5_50_95": np.percentile(d, [5, 50, 95]).round(1).tolist(), "picks_tissue_by_6": float((d >= 6).mean()), "picks_power_by_6": float((d <= -6).mean())}
json.dump(out, open(sys.argv[2], "w"))
def show(o, k=""):
    for a, b in o.items():
        if a in ("map", "resid", "conductivity", "thickness"): continue
        if isinstance(b, dict): show(b, k + a + " / ")
        else: print(k + a, np.round(b, 3).tolist() if not isinstance(b, str) else b)
if out: show(out)
