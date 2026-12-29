"""Judge feedback (Dec 14, 2026): statistics for the Mena 2017 blind test.

POST-HOC. Everything here was computed AFTER the mena-prediction-v1.1 verdict
(Dec 5) and changes none of it. The frozen prediction and the frozen P1 rule
(src/mena.py) are reused unchanged; only new summary statistics are added.

Data: Mena et al. 2017 public recordings (gomena/spike_separation_artifacts,
MIT), Data.mat: TracesAll (29 amplitudes x 51 trials x 512 electrodes x 55
samples); Art is exactly the mean of the 51 trials (checked below). The
students did not record these data.

Same scoring as P1: time t* = sample where the 6 nearest neighbours of the
stimulating electrode (404) peak, amplitude normalized to their mean, the
153 scored electrodes (<= 600 um, predicted >= 0.05). Amplitude 0 is all
zeros and is left out (as in the v1.1 notes): 28 amplitudes.

What it computes (alpha = 0.05, set before running):
  1. Baselines: Spearman rho of plain distance and of the point-source
     formula 1/r, next to the model's. For one pad on a flat array the
     model's pattern is a decreasing function of distance, so all three rank
     the electrodes identically and their rho is the same (checked).
  2. Bootstrap 95% CI of rho at each amplitude and of the median over
     amplitudes (resampling the 51 trials, 2,000 times).
  3. Split-half noise ceiling: rho between two random halves of the trials,
     Spearman-Brown corrected (200 random splits): the best rho the data's
     own trial-to-trial noise allows.
  4. Randomization test: the electrode positions shuffled 10,000 times;
     how often a shuffled layout reaches the model's median rho.
  5. Log-log regression (AP Stats "inference for slope"): log10(measured)
     vs log10(distance). t-test of H0 slope = the model's own log-log slope
     (~ -1, point-source-like), 95% t-interval, r^2, residuals; plus a trial
     bootstrap CI of the slope (the t-test assumes independent electrodes,
     which neighbours are not, so the bootstrap is the safer interval).
  6. Curve fits in log space: frozen model (0 free parameters), point source
     A/r (1), power law A r^-n (2), exponential A exp(-r/L) (2): R^2, RMSE,
     AIC.
  7. Ablation: every candidate return/reference pattern of the frozen
     prediction, plus the point source without the disk, plus an
     EXPLORATORY common-average-reference version of the model (tests the
     "recording effects" idea; post-hoc, not a new blind test).

    python runs/stats_mena.py DIR      (DIR holds Data.mat)
"""
import sys
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mena import prediction, neighbours, RULE, um  # noqa: E402

OUT = ROOT / "results" / "stats" / "mena"
ALPHA = 0.05
N_BOOT, N_SPLIT, N_PERM = 2000, 200, 10000
HEADLINE_J = 20          # the amplitude used in the v1.1 notes' table


def rank_rows(X):
    """Ranks along the last axis (ties averaged)."""
    return stats.rankdata(X, axis=-1)


def spearman_many(pred_rank, X):
    """Spearman of one prediction (as ranks) with each row of X."""
    R = rank_rows(X)
    a = pred_rank - pred_rank.mean()
    B = R - R.mean(-1, keepdims=True)
    return (B @ a) / (np.sqrt((B ** 2).sum(-1)) * np.sqrt((a ** 2).sum()))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    from scipy.io import loadmat
    d = loadmat(str(Path(sys.argv[1]) / "Data.mat"), variable_names=["TracesAll", "Art", "stimElecs", "listAmps"])
    TR = np.asarray(d["TracesAll"], float)          # (J, trials, E, T)
    art = np.asarray(d["Art"], float)
    amps = np.ravel(d["listAmps"])
    P = prediction()
    i = P["stim_index"]
    assert int(np.ravel(d["stimElecs"])[0]) == i + 1
    mean_diff = float(np.abs(TR.mean(1) - art).max())
    assert mean_diff < 1e-6, "Art is not the plain trial mean"

    xy, dist = P["xy_m"], P["distance_m"]
    nb = neighbours(xy, i)
    keep = (dist > 1e-9) & (dist <= RULE["P1_radius_um"] * um) & (P["nominal"] >= RULE["P1_min_predicted"])
    keep[i] = False
    sel = np.flatnonzero(keep)
    r_um = dist[sel] / um
    J = [j for j in range(TR.shape[0]) if np.abs(art[j]).max() > 0]
    n_tr = TR.shape[1]
    rng = np.random.default_rng(20261214)

    def measured(A):
        """A: (..., E, T) trial-mean artifact -> normalized amplitude at the scored electrodes."""
        Aa = np.abs(A)
        t = np.argmax(Aa[..., nb, :].mean(-2), axis=-1)
        Aat = np.take_along_axis(Aa, t[..., None, None], axis=-1)[..., 0]
        return Aat[..., sel] / Aat[..., nb].mean(-1, keepdims=True)

    sub = np.concatenate([sel, nb])                   # only these electrodes are needed
    model = P["nominal"][sel]
    pats = {"model (disk, distant ground)": model,
            "plain distance (closer = bigger)": -r_um,
            "point source 1/r": 1.0 / r_um}
    ranks = {k: stats.rankdata(v) for k, v in pats.items()}

    # observed patterns
    M_obs = np.array([measured(art[j]) for j in J])  # (28, 153)
    rho = {k: spearman_many(rk, M_obs) for k, rk in ranks.items()}
    base = {k: {"per_amplitude": v.tolist(), "median": float(np.median(v))} for k, v in rho.items()}
    # same order up to floating-point ties at equal distances: compare the rho values themselves
    same_rank = bool(max(abs(base[k]["median"] - base["model (disk, distant ground)"]["median"]) for k in base) < 0.005)

    # 2. bootstrap over trials (resample the 51 trials, same draw for all electrodes)
    sel_sub = np.arange(len(sel)); nb_sub = np.arange(len(sel), len(sub))
    def measured_sub(A):                              # A: (..., len(sub), T)
        Aa = np.abs(A)
        t = np.argmax(Aa[..., nb_sub, :].mean(-2), axis=-1)
        Aat = np.take_along_axis(Aa, t[..., None, None], axis=-1)[..., 0]
        return Aat[..., sel_sub] / Aat[..., nb_sub].mean(-1, keepdims=True)
    TRs = TR[:, :, sub, :]                            # (J, trials, 159, T)
    boot_rho = np.empty((N_BOOT, len(J)))
    boot_meas = np.empty((N_BOOT, len(J), len(sel)))
    for b in range(N_BOOT):
        idx = rng.integers(0, n_tr, n_tr)
        Mb = measured_sub(TRs[J][:, idx].mean(1))
        boot_meas[b] = Mb
        boot_rho[b] = spearman_many(ranks["model (disk, distant ground)"], Mb)
    ci = np.percentile(boot_rho, [2.5, 97.5], axis=0)
    med_boot = np.median(boot_rho, axis=1)

    # 3. split-half noise ceiling
    ceil = np.empty((N_SPLIT, len(J)))
    for s in range(N_SPLIT):
        perm = rng.permutation(n_tr)
        h1, h2 = perm[: n_tr // 2], perm[n_tr // 2:]
        A1 = measured_sub(TRs[J][:, h1].mean(1)); A2 = measured_sub(TRs[J][:, h2].mean(1))
        r = np.array([stats.spearmanr(A1[k], A2[k]).statistic for k in range(len(J))])
        ceil[s] = 2 * r / (1 + r)
    ceil_med = np.median(ceil, axis=0)

    # 4. randomization test (shuffle which electrode is where)
    obs_med = float(np.median(rho["model (disk, distant ground)"]))
    Rm = rank_rows(M_obs); Rm = Rm - Rm.mean(-1, keepdims=True); Rm /= np.sqrt((Rm ** 2).sum(-1, keepdims=True))
    pr = ranks["model (disk, distant ground)"]
    perm_med = np.empty(N_PERM)
    for k in range(N_PERM):
        a = rng.permutation(pr); a = a - a.mean(); a /= np.sqrt((a ** 2).sum())
        perm_med[k] = np.median(Rm @ a)
    p_perm = float((np.sum(perm_med >= obs_med) + 1) / (N_PERM + 1))

    # 5. log-log regression with inference for slope
    lx = np.log10(r_um)
    model_slope = stats.linregress(lx, np.log10(model)).slope
    def slope_test(y):
        ok = y > 0
        lr = stats.linregress(lx[ok], np.log10(y[ok]))
        dfree = int(ok.sum() - 2)
        tcrit = stats.t.ppf(0.975, dfree)
        t0 = (lr.slope - model_slope) / lr.stderr
        p0 = 2 * stats.t.sf(abs(t0), dfree)
        resid = np.log10(y[ok]) - (lr.intercept + lr.slope * lx[ok])
        return {"slope": lr.slope, "intercept": lr.intercept, "r2": lr.rvalue ** 2, "se": lr.stderr, "df": dfree,
                "t_CI95": [lr.slope - tcrit * lr.stderr, lr.slope + tcrit * lr.stderr],
                "t_vs_model_slope": t0, "p_vs_model_slope": p0, "n": int(ok.sum()),
                "residual_sd_log10": float(resid.std(ddof=2))}
    slopes = [slope_test(M_obs[k]) for k in range(len(J))]
    boot_slope = np.array([[stats.linregress(lx[bm > 0], np.log10(bm[bm > 0])).slope
                            for bm in boot_meas[b]] for b in range(0, N_BOOT, 4)])     # 500 draws
    slope_boot_ci = np.percentile(boot_slope, [2.5, 97.5], axis=0)
    slope_med_boot_ci = np.percentile(np.median(boot_slope, axis=1), [2.5, 97.5])

    # 6. curve fits in log space at every amplitude
    from scipy.optimize import curve_fit
    def fits(y):
        ok = y > 0
        ly, r = np.log10(y[ok]), r_um[ok]
        sst = ((ly - ly.mean()) ** 2).sum()
        out = {}
        def rec(name, pred, k):
            ssr = ((ly - pred) ** 2).sum()
            n = len(ly)
            out[name] = {"R2": float(1 - ssr / sst), "RMSE_log10": float(np.sqrt(ssr / n)), "free_params": k,
                         "AIC": float(n * np.log(ssr / n) + 2 * k)}
        rec("frozen model (no fitting)", np.log10(model[ok]), 0)
        c = np.mean(ly + np.log10(r)); rec("point source A/r", c - np.log10(r), 1)
        lr = stats.linregress(np.log10(r), ly); rec("power law A r^-n", lr.intercept + lr.slope * np.log10(r), 2)
        lr2 = stats.linregress(r, ly); rec("exponential A exp(-r/L)", lr2.intercept + lr2.slope * r, 2)
        out["power law A r^-n"]["n"] = float(-lr.slope)
        out["exponential A exp(-r/L)"]["L_um"] = float(-1 / (lr2.slope * np.log(10)))
        return out
    curve = [fits(M_obs[k]) for k in range(len(J))]

    # 7. ablation over prediction variants
    variants = {k: v[sel] for k, v in P["by_return"].items()}
    allr = np.hypot(*(xy - xy[i]).T)
    ps = 1.0 / np.maximum(allr, 1e-30)
    variants["point source 1/r (no disk, no plane)"] = (ps / ps[nb].mean())[sel]
    nom_all = P["nominal"].copy()
    car = nom_all - nom_all.mean()                    # common-average reference over all 512
    car_n = np.abs(car) / np.abs(car[nb]).mean()
    variants["EXPLORATORY: model + common-average reference"] = car_n[sel]
    abl = {}
    for k, v in variants.items():
        rv = spearman_many(stats.rankdata(v), M_obs)
        r2 = []
        for kk in range(len(J)):
            y = M_obs[kk]; ok = (y > 0) & (v > 0)
            ly = np.log10(y[ok]); sst = ((ly - ly.mean()) ** 2).sum()
            r2.append(1 - ((ly - np.log10(v[ok])) ** 2).sum() / sst)
        abl[k] = {"median_rho": float(np.median(rv)), "median_R2_log_no_fit": float(np.median(r2)),
                  "R2_log_no_fit_at_headline": float(r2[J.index(HEADLINE_J)])}

    hj = J.index(HEADLINE_J)
    res = {
        "label": "POST-HOC statistics on the Mena blind test (after the mena-prediction-v1.1 verdict)",
        "data": "Mena et al. 2017, public; TracesAll 29 x 51 x 512 x 55; Art = trial mean (max diff %.1e)" % mean_diff,
        "alpha": ALPHA, "amplitudes_used": J, "amplitudes_uA": amps[J].tolist(), "n_scored_electrodes": int(len(sel)),
        "1_baselines_spearman": base, "1_identical_ranking": bool(same_rank),
        "2_bootstrap": {"n_boot": N_BOOT, "rho_CI95_per_amplitude": ci.T.tolist(),
                        "median_rho": obs_med, "median_rho_CI95": np.percentile(med_boot, [2.5, 97.5]).tolist()},
        "3_noise_ceiling": {"n_splits": N_SPLIT, "per_amplitude_median": ceil_med.tolist(),
                            "median_over_amplitudes": float(np.median(ceil_med))},
        "4_randomization": {"n_perm": N_PERM, "observed_median_rho": obs_med,
                            "null_median_rho_95th": float(np.percentile(perm_med, 95)),
                            "max_null": float(perm_med.max()), "p_one_sided": p_perm},
        "5_loglog_slope": {"model_slope": float(model_slope), "per_amplitude": [
            {k: (float(v) if not isinstance(v, list) else [float(x) for x in v]) for k, v in s.items()} for s in slopes],
            "bootstrap_slope_CI95_per_amplitude": slope_boot_ci.T.tolist(),
            "median_slope": float(np.median([s["slope"] for s in slopes])),
            "median_slope_bootstrap_CI95": slope_med_boot_ci.tolist(),
            "headline_amplitude_index": HEADLINE_J},
        "6_curve_fits_log_space": {"per_amplitude": curve,
                                   "median_R2": {k: float(np.median([c[k]["R2"] for c in curve])) for k in curve[0]},
                                   "best_by_AIC_count": {k: int(sum(min(c, key=lambda q: c[q]["AIC"]) == k for c in curve))
                                                         for k in curve[0]}},
        "7_ablation": abl,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(OUT / "arrays.npz", J=np.array(J), r_um=r_um, model=model, measured=M_obs,
                        rho_ci=ci, ceiling=ceil_med, perm_median=perm_med, boot_median=med_boot,
                        rho_model=rho["model (disk, distant ground)"])

    s = slopes[hj]
    print(f"identical ranking (model / distance / 1/r): {same_rank}; median rho {obs_med:.3f} "
          f"(bootstrap 95% CI {res['2_bootstrap']['median_rho_CI95'][0]:.3f}-{res['2_bootstrap']['median_rho_CI95'][1]:.3f})")
    print(f"noise ceiling median {np.median(ceil_med):.3f}; randomization p = {p_perm:.2g} "
          f"(null 95th pct {np.percentile(perm_med, 95):.3f})")
    print(f"model log-log slope {model_slope:.3f}; measured at j={HEADLINE_J}: {s['slope']:.3f} "
          f"(t CI {s['t_CI95'][0]:.3f} to {s['t_CI95'][1]:.3f}; boot CI {slope_boot_ci[0, hj]:.3f} to "
          f"{slope_boot_ci[1, hj]:.3f}), r2 {s['r2']:.3f}, t = {s['t_vs_model_slope']:.2f}, p = {s['p_vs_model_slope']:.2g}")
    print("median slope", res["5_loglog_slope"]["median_slope"], "CI", slope_med_boot_ci)
    print("median R2:", json.dumps(res["6_curve_fits_log_space"]["median_R2"], indent=1))
    print("best by AIC:", res["6_curve_fits_log_space"]["best_by_AIC_count"])
    print("ablation:", json.dumps(abl, indent=1))


if __name__ == "__main__":
    main()
