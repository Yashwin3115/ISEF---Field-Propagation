"""Why does the recorded artifact fade faster than our model? (Dec 30, 2026)

EXPLORATORY. These data were already seen (mena-prediction-v1 and v1.1). This
changes no locked prediction or verdict.

Data: Mena et al. 2017 Data.mat (stimulating pad 404) and Art0.mat (centred on
pad 316; the authors' composite built from other stimulating pads).

    python runs/mena_falloff_causes.py DIR OUTDIR     (DIR holds both files; ~1 min)
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mena import electrode_coords  # noqa: E402

T0 = 6                         # sample of the peak on the six nearest pads
LOW, HIGH = np.arange(3, 18), np.arange(18, 29)   # current levels between the authors' breakpoints (3, 18)
SPREAD = 0.3                   # allowed pad-to-pad spread in the fit (0.2 and 0.4 give the same order)
R0 = 63.0


def layer(r, k, h):
    """Point source on an insulating plate under a layer of thickness h (um), with
    k = (s_layer - s_above)/(s_layer + s_above). Method of images (Ness et al. 2015, Eq. 8)."""
    n = np.arange(1, 400)[:, None]
    return 1 / r + 2 * (k ** n / np.sqrt(r ** 2 + (2 * n * h) ** 2)).sum(0)


MODELS = {  # shape, start points, bounds. Size (and, if used, one constant for all pads) is fitted on top.
    "1/r (our model)": (lambda r, p: 1 / r, [[]], [], []),
    "power law": (lambda r, p: (r / R0) ** -p[0], [[2.0]], [0.2], [8]),
    "exponential": (lambda r, p: np.exp(-r / p[0]), [[80.0]], [5], [3000]),
    "1/r times exponential": (lambda r, p: np.exp(-r / p[0]) / r, [[150.0]], [5], [1e5]),
    "grounded sheet above": (lambda r, p: layer(r, -1 + 1e-9, p[0]), [[100.0], [200.0]], [5], [2000]),
    "tissue layer under saline": (lambda r, p: layer(r, p[0], p[1]), [[-.8, 100.0], [-.5, 200.0]], [-1 + 1e-9, 5], [0, 2000]),
}


def line(A, x):
    """Straight line of artifact against current, per pad: slope, its error, R2."""
    xc = x - x.mean(); a = A.mean(0); sxx = (xc ** 2).sum()
    b = np.tensordot(xc, A, 1) / sxx
    ss = ((A - a - xc[:, None] * b) ** 2).sum(0)
    return b, np.sqrt(ss / (len(x) - 2) / sxx), 1 - ss / np.maximum(((A - a) ** 2).sum(0), 1e-30)


def fit(name, r, y, se, const):
    f, starts, lb, ub = MODELS[name]
    s0 = y[r < 75].mean(); c = 1.0 if const else 1e-9
    def pred(q, r):
        return s0 * (q[0] * f(r, q[2:]) / f(np.array([R0]), q[2:])[0] + (q[1] if const else 0))
    def cost(q):
        m = pred(q, r); v = se ** 2 + (SPREAD * m) ** 2 + (.004 * s0) ** 2
        return np.sqrt(np.maximum(0, 4 * np.log1p((y - m) ** 2 / v / 4) + np.log(v / (.003 * s0) ** 2)))
    fits = [least_squares(cost, [1.0, .01 if const else 0] + p, bounds=([.01, -c] + lb, [10, c] + ub),
                          x_scale=[1, .02] + [max(abs(v), .1) for v in p]) for p in starts]
    o = min(fits, key=lambda o: o.cost)
    return pred, o.x, float(2 * o.cost + 2 * (1 + const + len(lb)))


def score(m, y, se):
    """Typical size error (x-fold) and R2 of log size, over pads measured above 4 standard errors."""
    seen = y > 4 * se; ok = seen & (m > 0); ly = np.log(y[ok]); d = ly - np.log(m[ok])
    return {"typical_fold_error": float(np.exp(np.median(np.abs(d)))), "R2_log": float(1 - (d ** 2).sum() / ((ly - ly.mean()) ** 2).sum()),
            "wrong_sign": int((seen & (m <= 0)).sum()), "n": int(ok.sum())}


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    d = loadmat(str(src / "Data.mat"), variable_names=["Art", "TracesAll", "listAmps"])
    A = np.asarray(d["Art"], float)[:, :, T0]; I = d["listAmps"].ravel()
    base = float(np.abs(np.asarray(d["TracesAll"][0], float).mean(0)).max()); trial0 = float(np.abs(d["TracesAll"][0]).max())
    xy = electrode_coords() * 1e6
    D = np.hypot(*(xy - xy[403]).T); use = (D > 1) & (D <= 600); r = D[use]; near = r < 75
    a0 = loadmat(str(src / "Art0.mat")); full = np.zeros((34, 512)); full[:, a0["els"].ravel() - 1] = a0["Arts0"][:, :, T0]
    D3 = np.hypot(*(xy - xy[315]).T); u3 = (D3 > 1) & (D3 <= 600)
    yl, sl, r2l = line(A[LOW][:, use], I[LOW]); yh, sh, _ = line(A[HIGH][:, use], I[HIGH])
    y3, s3, _ = line(full[LOW][:, u3], a0["listAmpsAll"].ravel()[LOW]); r3 = D3[u3]
    res = {"status": "EXPLORATORY, data already seen", "lowest_level_trial_mean_max_uV": base, "lowest_level_single_trial_max_uV": trial0,
           "nearest_six_uV_per_uA": {"low": float(yl[near].mean()), "high": float(yh[near].mean()), "expected_1_over_2pi_sigma_r": float(np.mean(1e6 / (2 * np.pi * 1.5 * r[near])))},
           "line_R2_nearest_six_low": float(np.median(r2l[near]))}
    # A. same shape at every current?
    rings = [(100, 125), (130, 190), (190, 250), (250, 400), (400, 600)]
    res["ring_ratio_by_level"] = {f"{I[j]:.2f}": [float(A[j, (D >= a) & (D < b)].mean() / A[j, (D > 1) & (D < 75)].mean()) for a, b in rings] for j in range(1, 29)}
    # B. local-rule test: if each channel only bends a 1/r signal, artifact depends on I/r alone
    lo_all, _, _ = line(A[LOW], I[LOW]); js = np.arange(5, 18); ex = []
    for a, b in [(55, 70), (100, 125), (130, 190)]:
        s = (D >= a) & (D < b); v = A[js][:, s].mean(1) + lo_all[s].mean() * I[0]      # add back the subtracted lowest level
        ex.append(float(linregress(np.log(I[js]), np.log(v)).slope))
    res["local_rule"] = {"power_of_current_at_65_114_161um": ex}
    # C. models: fit on low currents, test on held-out sectors, held-out far pads, the other current range, the other file
    th = np.arctan2(*(xy[use] - xy[403]).T); sec = ((th + np.pi) / (np.pi / 3)).astype(int) % 6; tab = {}
    for const in (False, True):
        for nm in MODELS:
            pred, q, aic = fit(nm, r, yl, sl, const); p = np.zeros(len(r))
            for s in range(6):
                t = sec != s; pp, qq, _ = fit(nm, r[t], yl[t], sl[t], const); p[~t] = pp(qq, r[~t])
            c = r <= 250; pp, qq, _ = fit(nm, r[c], yl[c], sl[c], const)
            res_far = score(pp(qq, r[~c]), yl[~c], sl[~c])
            g = lambda y, rr: pred(q, rr) * y[rr < 75].mean() / pred(q, rr[rr < 75]).mean()   # only the size is rescaled
            tab[nm + (" + constant" if const else "")] = {"AIC": aic, "params": [float(v) for v in q], "fit": score(pred(q, r), yl, sl),
                "heldout_sectors": score(p, yl, sl), "heldout_far_pads": res_far, "heldout_high_currents": score(g(yh, r), yh, sh), "other_file_Art0": score(g(y3, r3), y3, s3)}
    res["models"] = tab
    # D. tissue layer with NO fitted shape: published resistivity, plausible thickness
    lit = {}
    for rho in (10., 17., 27.):                 # ohm m; rat retina single-layer value 17 (Goldstein et al. 2026 preprint)
        for h in (100., 150., 200., 300.):
            k = (1 / rho - 1.5) / (1 / rho + 1.5); m = layer(r, k, h); lit[f"rho={rho:g} ohm m, h={h:g} um"] = {
                "low": score(m * yl[near].mean() / m[near].mean(), yl, sl), "high": score(m * yh[near].mean() / m[near].mean(), yh, sh),
                "Art0": score(layer(r3, k, h) * y3[r3 < 75].mean() / layer(r3[r3 < 75], k, h).mean(), y3, s3)}
    m = 1 / r; lit["our model 1/r, nothing fitted"] = {"low": score(m * yl[near].mean() / m[near].mean(), yl, sl), "high": score(m * yh[near].mean() / m[near].mean(), yh, sh),
        "Art0": score(1 / r3 * y3[r3 < 75].mean() / (1 / r3[r3 < 75]).mean(), y3, s3)}
    res["no_shape_fitted"] = lit
    (out / "summary.json").write_text(json.dumps(res, indent=1)); np.savez(out / "arrays.npz", r=r, low=yl, low_se=sl, high=yh, high_se=sh, r3=r3, art0=y3, art0_se=s3)
    print(json.dumps({k: v for k, v in res.items() if k not in ("models", "no_shape_fitted")}, indent=0)[:2500])
    f = lambda s: f"{s['typical_fold_error']:.2f}x R2 {s['R2_log']:+.2f}" + (f" ({s['wrong_sign']} wrong sign)" if s["wrong_sign"] else "")
    for k, v in tab.items(): print(f"{k:38s} AIC {v['AIC']:.0f} | sectors {f(v['heldout_sectors'])} | far {f(v['heldout_far_pads'])} | high I {f(v['heldout_high_currents'])} | Art0 {f(v['other_file_Art0'])} | {np.round(v['params'],3)}")
    for k, v in lit.items(): print(f"{k:32s}", " | ".join(f"{a} {f(s)}" for a, s in v.items()))


if __name__ == "__main__":
    main()
