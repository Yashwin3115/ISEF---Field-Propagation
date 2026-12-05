"""NV idea 2 (Dec 5), SIMULATED: a co-located NV magnetometer as the
"true current" reference for removing the stimulus artifact from an electric
recording.

Electric channel (one recording electrode, many trials):
    G i_k(t)                       the physics artifact (medium potential),
                                   i_k the circuit current of trial k, whose
                                   R_sol and C vary from trial to trial
  + f_rec G I_peak e^(-(t - t_end)/tau_rec)   recording-electrode recovery
                                   (ASSUMED: amplitude fraction f_rec, tau_rec)
  + spikes (Aim 2 spike shape)
  -> amplifier: clip at +-sat, saturation recovery, 20 kHz bins, noise
     (src/recovery.record, the Aim 2 model).
NV channel at the same place, 10 um under the chip: k_B i_k(t), 20 kHz bins,
white noise eta sqrt(fs / 2) per sample, eta = 15 pT/sqrt(Hz) (Barry et al.
2016, PNAS 113:14133). The axon's own field (~20 pT) is added but is far
below the NV noise.

Methods compared (same detector as S1: k = 5 x MAD noise, negative troughs,
saturated samples excluded):
  none               raw recording
  physics + tail     template from the NOMINAL interface time constant
                     (per-trial scale fitted on the electric trace), then the
                     recovery tail (tau from the calibration residual mean,
                     amplitude per trial)
  NV-informed + tail the NV trace of the SAME trial fixes that trial's
                     current waveform (its time constant and amplitude, a
                     2-parameter fit; the raw NV trace is too noisy to
                     subtract directly), scaled by G/k_B from calibration
                     trials; then the same tail step
  NV shape + tail    the trial's time constant from its NV trace, the
                     amplitude from the electric trace; then the tail step
  NV raw             alpha x the raw NV trace subtracted (shown to quantify
                     the NV noise it injects)
"""
import numpy as np
from recovery import (FS, spike_shape, bin_average, unit_current_fine, record, noise_level, detect_fast, match,
                      precision_recall_f1)
from magnetic import NV_SENSITIVITY

ETA = NV_SENSITIVITY["eta_T_per_rtHz"]
SUB = 50                                   # 1 us fine steps in a 50 us sample
T_ON, PHASE = 0.5e-3, 200e-6
T_WIN = 5e-3


def simulate(n_trials, G, kB, A_V, R_sol, C, noise_V, rng, *, var_rel=0.05, f_rec=0.01, tau_rec=1e-3,
             sat_V=30e-3, recover=2, spike_amp_V=50e-6, B_spike_T=20e-12, p_spike=0.7, eta=ETA):
    t = np.arange(0, T_WIN, 1 / (FS * SUB))
    Rk = R_sol * (1 + var_rel * rng.normal(size=n_trials))
    Ck = C * (1 + var_rel * rng.normal(size=n_trials))
    i = np.stack([A_V * unit_current_fine(r, c, t, T_ON, PHASE) for r, c in zip(Rk, Ck)])
    t_end = T_ON + 2 * PHASE
    tail = (t >= t_end) * np.exp(-(t - t_end) / tau_rec)
    I_peak = np.abs(i).max(axis=1, keepdims=True)
    art = G * i + f_rec * G * I_peak * tail[None]
    has = rng.random(n_trials) < p_spike
    t_sp = t_end + rng.uniform(0.15e-3, 3.0e-3, n_trials)
    sp = np.zeros_like(art); Bsp = np.zeros_like(art)
    for k in np.flatnonzero(has):
        sh = spike_shape((t - t_sp[k]) * 1e3)
        sp[k] = spike_amp_V * sh
        Bsp[k] = B_spike_T * sh
    y, sat = record(art, sp, noise_V, sat_V, SUB, recover, rng)
    nv = bin_average(kB * i + Bsp, SUB) + rng.normal(0, eta * np.sqrt(FS / 2), (n_trials, len(t) // SUB))
    ts = (np.arange(y.shape[1]) + 0.5) / FS
    truth = [(k, int(t_sp[k] * FS), None) for k in np.flatnonzero(has)]
    return {"y": y, "sat": sat, "nv": nv, "ts": ts, "truth": truth, "has": has, "t_end": t_end, "t": t}


def template_physics(G, A_V, R_sol, C):
    t = np.arange(0, T_WIN, 1 / (FS * SUB))
    return bin_average(G * A_V * unit_current_fine(R_sol, C, t, T_ON, PHASE), SUB)


def _scale_fit(y, tpl, use):
    w = use & (np.abs(tpl) > 0.01 * np.abs(tpl).max())
    num = np.sum(np.where(w, y * tpl, 0), axis=-1); den = np.sum(np.where(w, tpl * tpl, 0), axis=-1)
    return num / np.maximum(den, 1e-300)


def _shapes(taus):
    """Binned unit-amplitude current shapes for each interface time constant
    (a series R-C driven by the biphasic step: shape depends on tau only)."""
    t = np.arange(0, T_WIN, 1 / (FS * SUB))
    return np.stack([bin_average(unit_current_fine(1.0, tau, t, T_ON, PHASE), SUB) for tau in taus])


def _tail_step(r, sim, cal, use):
    ts = sim["ts"]
    after = ts >= sim["t_end"]
    mres = np.array([np.mean(r[cal][:, j][use[cal][:, j]]) if use[cal][:, j].any() else np.nan
                     for j in range(r.shape[1])])
    best = None
    ok = after & np.isfinite(mres)
    for tau in np.geomspace(0.05e-3, 10e-3, 61):
        b = after * np.exp(-(ts - sim["t_end"]) / tau)
        amp = np.sum(mres[ok] * b[ok]) / np.sum(b[ok] ** 2)
        err = np.sum((mres[ok] - amp * b[ok]) ** 2)
        if best is None or err < best[0]:
            best = (err, tau, b)
    b = best[2]
    amp_k = _scale_fit(r, b[None], use & after[None])
    return r - amp_k[:, None] * b[None], float(best[1])


def clean_all(sim, cal, G, A_V, R_sol, C, n_tau=41, eta=ETA):
    """Returns ({method: cleaned (n_trials, n_samples)}, info); cal = mask of
    the spike-free calibration trials."""
    y, sat, nv, ts = sim["y"], sim["sat"], sim["nv"], sim["ts"]
    use = ~sat
    out = {"none": y}
    tau0 = R_sol * C
    taus = tau0 * np.geomspace(0.7, 1.4, n_tau)
    SH = _shapes(taus)                                        # (n_tau, n_samp)
    k0 = int(np.argmin(np.abs(taus - tau0)))
    a = _scale_fit(y, SH[k0][None], use)
    phys = y - a[:, None] * SH[k0][None]
    out["physics + tail"], tau_p = _tail_step(phys, sim, cal, use)
    # NV-informed: per trial, the tau and amplitude that best fit the NV trace
    win = (ts >= T_ON - 1e-4) & (ts <= sim["t_end"] + 3e-4)
    X = SH[:, win]                                            # (n_tau, n_w)
    num = nv[:, win] @ X.T                                    # (n_trials, n_tau)
    den = np.sum(X * X, axis=1)
    err = np.sum(nv[:, win] ** 2, axis=1)[:, None] - num ** 2 / den[None]
    kb = np.argmin(err, axis=1)
    amp = num[np.arange(len(kb)), kb] / den[kb]
    Bfit = amp[:, None] * SH[kb]                              # NV-estimated k_B i(t), binned
    m = use[cal]
    alpha = np.sum(np.where(m, y[cal] * Bfit[cal], 0)) / np.sum(np.where(m, Bfit[cal] ** 2, 0))
    nvi = y - alpha * Bfit
    out["NV-informed + tail"], tau_n = _tail_step(nvi, sim, cal, use)
    # NV shape only: the trial's time constant from NV, the amplitude from the electric trace
    a2 = _scale_fit(y, SH[kb], use)
    out["NV shape + tail"], _ = _tail_step(y - a2[:, None] * SH[kb], sim, cal, use)
    alpha_raw = np.sum(np.where(m, y[cal] * nv[cal], 0)) / np.sum(np.where(m, nv[cal] ** 2, 0))
    out["NV raw"] = y - alpha_raw * nv
    return out, {"alpha_V_per_T": float(alpha), "tau_rec_fitted_physics_s": tau_p, "tau_rec_fitted_nv_s": tau_n,
                 "tau_interface_nominal_s": float(tau0),
                 "tau_per_trial_from_nv_rel_sd": float(np.std(taus[kb]) / tau0),
                 "nv_noise_per_sample_T": float(eta * np.sqrt(FS / 2)),
                 "nv_raw_injected_noise_V": float(abs(alpha_raw) * eta * np.sqrt(FS / 2))}


def score(clean, sim, test, k=5.0):
    """S1 rule on the test trials, detections after the pulse end only."""
    use = ~sim["sat"][test]
    ts = sim["ts"]
    base = ts < 0.45e-3
    sig = noise_level(clean[test], base)
    win = use & (ts[None] >= sim["t_end"]) & (ts[None] <= sim["t_end"] + 3.5e-3)
    el, s = detect_fast(clean[test], win, sig, k)
    idx = np.flatnonzero(test)
    remap = {int(g): j for j, g in enumerate(idx)}
    truth = [(remap[e], s_, i_) for (e, s_, i_) in sim["truth"] if e in remap]
    found, fp = match(el, s, truth, tol=2)
    return precision_recall_f1(int(found.sum()), fp, len(truth))


def residual_rms(clean, sim, cal, t0=0.0, t1=1e-3):
    """RMS of the cleaned signal on spike-free calibration trials, t0-t1
    after the pulse end, usable samples only (artifact left + noise)."""
    ts = sim["ts"]
    w = (ts >= sim["t_end"] + t0) & (ts <= sim["t_end"] + t1)
    x = np.where(~sim["sat"][cal][:, w], clean[cal][:, w], np.nan)
    return float(np.sqrt(np.nanmean(x ** 2)))
