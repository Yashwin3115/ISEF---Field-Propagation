"""Aim 2 on REAL traces, version 5a (plan step 32; design agreed with Hub Nov 16):
recorded phantom artifacts + spikes added in software, one scope channel.

    python runs/aim2_scope.py data/phantom/raw/artifact_*.csv --phase-us 200 \\
        [--channel CH1] [--onset-us 0] [--interphase-us 0] [--hp 300] [--clip-mV 2] \\
        [--template results/interface_predictions/<tag>/probe_trace_200us.csv] [--label aim2_scope]
    python runs/aim2_scope.py --demo             made-up traces, testing only

WHAT IS REAL AND WHAT IS MODELLED (say this wherever a result is quoted):
  real      the artifact (its shape, its pulse-to-pulse changes), the noise and
            the 8-bit quantization: single sweeps saved from the scope, with
            the stimulus on and nothing else in the tank
  modelled  the amplifier. A scope has no saturation and no high-pass filter,
            so the raw phantom artifact ends when the pulse ends and is easy.
            Each recorded trace (plus spike) is therefore passed through the
            SAME software amplifier as the synthetic study: clip (optional),
            first-order high-pass (--hp, default 300 Hz, ASSUMED), 50 us
            sampling.
  modelled  the spikes: waveforms added in software, amplitudes in units of
            the MEASURED noise after the amplifier model (10, 20, 40 x), not
            in microvolts -- the scope's ADC step is far above array spikes.
This removes the circularity for the artifact's TIME COURSE only. With one
channel there is no spatial pattern: all spatial results stay synthetic.

ARMS (one channel)
  no correction; blanking (pulse + 1 ms) with interpolation; per-channel
  average of the calibration pulses; SALPA (original implementation), pure
  defaults and with a forced peg -- all unchanged from the array study.
  temporal PCA per pulse   mean + up to 3 principal components of the
            calibration pulses IN TIME, fitted to each pulse. This REPLACES the
            low-rank arms, whose basis was a spatial pattern across electrodes;
            it is a different method and is never reported as "low-rank".
  physics fixed            the committed blind template (--template: the
            interface prediction's probe trace = field solver x CPE fit), with
            NO fitted parameter. Skipped if no template is given.
  physics per-pulse        amplitude and one shape parameter (plateau droop)
            fitted to each pulse, plus an offset: the pulse timing is known,
            nothing else is taken from the data.
Traces are split once into calibration pool / validation / test (frozen in
<label>_split.json). The detection threshold of every arm is set on the
validation traces for <= 2 false detections per second, as in the array study.
"""
import sys
import json
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from scope import read_scope_csv
from recovery import (highpass, WAVEFORMS, detect_fast, blank_interp, salpa_available, salpa_clean,
                      salpa_provenance, SALPA_LABEL, SALPA_PEG_LABEL, SALPA_INSTALL, TS)


def opt(name, default=None, cast=str):
    if name in sys.argv:
        k = sys.argv.index(name)
        v = cast(sys.argv[k + 1]); del sys.argv[k:k + 2]
        return v
    return default


def flag(name):
    if name in sys.argv:
        sys.argv.remove(name); return True
    return False


DEMO, QUICK = flag("--demo"), flag("--quick")
phase_us = opt("--phase-us", 200.0 if DEMO else None, float)
onset = opt("--onset-us", 0.0, float) * 1e-6
gap = opt("--interphase-us", 0.0, float) * 1e-6
HP = opt("--hp", 300.0, float)
clip_mV = opt("--clip-mV", None, float)
channel = opt("--channel")
template_path = opt("--template")
label = opt("--label", "aim2_scope_quick" if (DEMO or QUICK) else "aim2_scope")
files = sorted(sys.argv[1:])
if phase_us is None or (not files and not DEMO):
    sys.exit(__doc__)
PH = phase_us * 1e-6
END = onset + 2 * PH + gap                              # end of the biphasic pulse
MULTS = [10.0, 20.0, 40.0]                              # spike amplitude / measured noise SD
BUDGETS = [1, 5] if (DEMO or QUICK) else [1, 2, 5, 10, 20]
N_DRAWS = 2 if (DEMO or QUICK) else 10
N_REAL = 8 if (DEMO or QUICK) else 40                   # spike placements per recorded trace
K_GRID = np.arange(4.0, 12.01, 0.5)
FP_TARGET = 2.0                                         # false detections per second
EARLY = 1e-3                                            # spikes are placed from the pulse onset to 1 ms after its end
POST = 3e-3                                             # false detections are counted to 3 ms after its end
RECOVER = 2                                             # samples lost after a clipped one
OUT = ROOT / "results" / "runs" / label
FIG = ROOT / "figures" / "runs" / label
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
t_start = time.time()


def demo_traces(n=30, seed=4):
    """Made-up scope sweeps (testing only): a 4 mV biphasic plateau with 4%
    droop, 1% amplitude and 10% droop changes from pulse to pulse, 150 uV
    noise, 8-bit quantization at 2 mV/div, 2 us sampling."""
    rng = np.random.default_rng(seed)
    dt = 2e-6
    t = -1e-3 + np.arange(3000) * dt
    lsb = 0.002 * 8 / 256
    out = []
    for _ in range(n):
        A = 4e-3 * (1 + rng.normal(0, 0.01)); d = 0.04 * (1 + rng.normal(0, 0.10))
        v = np.zeros_like(t)
        for k, sgn in ((0, 1.0), (1, -1.0)):
            a0 = onset + k * (PH + gap)
            m = (t >= a0) & (t < a0 + PH)
            v[m] = sgn * A * (1 - d * ((t[m] - a0) / PH - 0.5))
        out.append(np.round((v + rng.normal(0, 150e-6, len(t))) / lsb) * lsb)
    return t, np.array(out), [f"demo_{k:02d}" for k in range(n)]


if DEMO:
    t, V, names = demo_traces()
else:
    data = [read_scope_csv(p) for p in files]
    channel = channel or next(iter(data[0]["channels"]))
    t = data[0]["t"]
    for p, d in zip(files, data):
        if len(d["t"]) != len(t) or abs(d["t"][0] - t[0]) > 0.5 * abs(t[1] - t[0]):
            sys.exit(f"{p}: time axis differs from the first file (same scope settings are needed for all traces)")
    V = np.array([d["channels"][channel] for d in data])
    names = [Path(p).name for p in files]
dt = float(np.median(np.diff(t)))
SUB = int(round(TS / dt))
if SUB < 2 or abs(SUB * dt / TS - 1) > 0.005:
    sys.exit(f"sample interval {dt*1e6:.3g} us: need a whole number (>= 2) of scope samples per 50 us "
             "(e.g. 1, 2, 2.5, 5, 10 us). Change the time base and record again.")
n_bins = len(t) // SUB
t = t[:n_bins * SUB]; V = V[:, :n_bins * SUB]
ts = t.reshape(n_bins, SUB).mean(1)                    # amplifier sample times
if ts[0] > onset - 0.3e-3 or ts[-1] < END + 1.5e-3:
    sys.exit(f"the record covers {ts[0]*1e3:.2f} to {ts[-1]*1e3:.2f} ms; need at least 0.3 ms before the pulse "
             f"and 1.5 ms after its end ({END*1e3:.2f} ms)")
if len(V) < 12:
    sys.exit(f"{len(V)} traces: at least 12 are needed (40-60 planned)")
SAT = clip_mV * 1e-3 if clip_mV else None
BASE = ts < onset - 0.05e-3
DURING = (ts >= onset) & (ts < END)
AFTER = (ts >= END) & (ts < END + EARLY)
COUNT = (ts >= onset) & (ts < END + POST)
FITWIN = (ts > onset - 0.1e-3) & (ts < END + 1.5e-3)


def amplifier(v_fine):
    """Software amplifier: clip (optional) -> first-order high-pass -> 50 us
    sampling. v_fine: (n, samples). Returns (y, usable)."""
    x = v_fine
    sat = np.zeros(x.shape, bool)
    if SAT is not None:
        sat = np.abs(x) >= SAT
        x = np.clip(x, -SAT, SAT)
    x = highpass(x, 1 / dt, HP)
    y = x.reshape(x.shape[0], n_bins, SUB).mean(2)
    s = sat.reshape(x.shape[0], n_bins, SUB).any(2)
    bad = s.copy()
    for k in range(1, RECOVER + 1):
        bad[:, k:] |= s[:, :-k]
    return y, ~bad


# ---- frozen split
split_file = OUT / f"{label}_split.json"
if split_file.exists() and json.loads(split_file.read_text())["names"] == names:
    split = json.loads(split_file.read_text())
else:
    perm = np.random.default_rng(777).permutation(len(names))
    n_cal = max(int(round(0.4 * len(names))), 2); n_val = max(int(round(0.2 * len(names))), 2)
    split = {"names": names, "seed": 777, "calibration": sorted(int(i) for i in perm[:n_cal]),
             "validation": sorted(int(i) for i in perm[n_cal:n_cal + n_val]),
             "test": sorted(int(i) for i in perm[n_cal + n_val:])}
    split_file.write_text(json.dumps(split, indent=1))
CAL, VAL, TEST = (np.array(split[k]) for k in ("calibration", "validation", "test"))
BUDGETS = [b for b in BUDGETS if b <= len(CAL)]

Y0, U0 = amplifier(V)                                   # artifact only
sigma = float(np.std(Y0[:, BASE]))
raw_sd = float(np.std(V[:, t < onset - 0.05e-3]))
print(f"{len(V)} traces{' (DEMO, made up)' if DEMO else ''}; scope sample {dt*1e6:.3g} us -> {SUB} per 50 us; "
      f"record {ts[0]*1e3:.2f} to {ts[-1]*1e3:.2f} ms")
print(f"amplifier model: clip {'off' if SAT is None else f'+-{clip_mV:g} mV'}, high-pass "
      f"{'off' if not HP else f'{HP:g} Hz'}, 50 us sampling")
print(f"noise: {raw_sd*1e6:.1f} uV per scope sample -> {sigma*1e6:.1f} uV after the amplifier model; "
      f"artifact peak {np.max(np.abs(V.mean(0)))*1e3:.3f} mV = {np.max(np.abs(V.mean(0)))/sigma:.0f} x noise")
print(f"split: {len(CAL)} calibration, {len(VAL)} validation, {len(TEST)} test traces; spikes "
      f"{', '.join(f'{m:g}' for m in MULTS)} x noise = {', '.join(f'{m*sigma*1e6:.0f}' for m in MULTS)} uV")

# ---- spikes: one realisation = one recorded trace + (maybe) one spike
WNAMES = list(WAVEFORMS)


def realisations(ids, seed):
    """For every trace id, N_REAL copies with a spike (70%) or none (30%)."""
    rng = np.random.default_rng(seed)
    fine, truth = [], []
    for i in ids:
        for _ in range(N_REAL):
            v = V[i].copy(); tr = []
            if rng.random() < 0.7:
                t0 = rng.uniform(onset, END + EARLY)
                m = float(rng.choice(MULTS)); w = WNAMES[rng.integers(len(WNAMES))]
                v = v + m * sigma * WAVEFORMS[w]((t - t0) * 1e3)
                tr.append((0, int(np.floor((t0 - ts[0] + TS / 2) / TS)),
                           {"mult": m, "wave": w, "phase": "during" if t0 < END else "after"}))
            fine.append(v); truth.append(tr)
    y, u = amplifier(np.array(fine))
    return y, u, truth


YV, UV, TV = realisations(VAL, 11)
YT, UT, TT = realisations(TEST, 22)

# ---- templates
def rect_bases():
    """Unit biphasic rectangle and its droop shape, through the amplifier."""
    r = np.zeros_like(t); d = np.zeros_like(t)
    for k, sgn in ((0, 1.0), (1, -1.0)):
        a0 = onset + k * (PH + gap)
        m = (t >= a0) & (t < a0 + PH)
        r[m] = sgn; d[m] = -sgn * ((t[m] - a0) / PH - 0.5)
    if SAT is None:
        B, _ = amplifier(np.array([r, d]))
        return B
    return None                                         # with clipping the fit is done on scaled fine traces


BASES = rect_bases()
template_fixed = None
if template_path or DEMO:
    if DEMO:                                            # stands in for the committed blind prediction
        tp = t - onset; vp = np.zeros_like(t)
        for k, sgn in ((0, 1.0), (1, -1.0)):
            a0 = k * (PH + gap); m = (tp >= a0) & (tp < a0 + PH)
            vp[m] = sgn * 4e-3 * (1 - 0.04 * ((tp[m] - a0) / PH - 0.5))
    else:
        tr_ = np.genfromtxt(template_path, delimiter=",", names=True)
        vp = np.interp(t - onset, tr_["time_from_edge_s"], tr_["V_probe_V"], left=0.0, right=0.0)
        if tr_["time_from_edge_s"][-1] < 2 * PH + gap - 2 * dt:
            sys.exit("the --template trace does not cover both phases of the pulse")
    template_fixed = amplifier(vp[None, :])[0][0]


def fit_sub(y, u, basis_rows):
    """Least-squares fit of the basis rows (+ offset) to each trace on its
    usable samples in the fit window; returns the cleaned traces."""
    out = np.empty_like(y)
    for i in range(y.shape[0]):
        m = u[i] & FITWIN
        A = np.column_stack([b[m] for b in basis_rows] + [np.ones(m.sum())])
        c, *_ = np.linalg.lstsq(A, y[i][m], rcond=None)
        out[i] = y[i] - sum(ci * b for ci, b in zip(c[:-1], basis_rows)) - c[-1] * FITWIN
    return out


def physics_perpulse(y, u):
    if BASES is not None:
        return fit_sub(y, u, [BASES[0], BASES[1]])
    # clipping makes the amplifier nonlinear in the amplitude: search the amplitude, fit the droop linearly
    out = np.empty_like(y)
    r = np.zeros_like(t); d = np.zeros_like(t)
    for k, sgn in ((0, 1.0), (1, -1.0)):
        a0 = onset + k * (PH + gap); m = (t >= a0) & (t < a0 + PH)
        r[m] = sgn; d[m] = -sgn * ((t[m] - a0) / PH - 0.5)
    amps = np.max(np.abs(V[CAL].mean(0))) * np.linspace(0.85, 1.15, 31)
    droops = np.linspace(0.0, 0.12, 13)
    lib = np.array([amplifier((A * (r + q * d))[None, :])[0][0] for A in amps for q in droops])
    for i in range(y.shape[0]):
        m = u[i] & FITWIN
        e = ((lib[:, m] - y[i][m][None, :]) ** 2).sum(1)
        out[i] = y[i] - lib[int(np.argmin(e))]
    return out


def temporal_pca(cal_y, y, u):
    mean = cal_y.mean(0)
    k = min(3, len(cal_y) - 1)
    rows = [mean]
    if k > 0:
        _, _, Vt = np.linalg.svd(cal_y - mean, full_matrices=False)
        rows += [Vt[j] for j in range(k)]
    return fit_sub(y, u, rows), k + 1


def run_salpa(y, u, forcepeg):
    sat = SAT if SAT is not None else 10 * float(np.max(np.abs(y)))
    c = np.empty_like(y); ok = np.empty_like(u)
    for i in range(y.shape[0]):
        ci, oi = salpa_clean(y[i][None, :], u[i][None, :], np.array([sigma]), sat, seed=i, forcepeg=forcepeg)
        c[i], ok[i] = ci[0], oi[0]
    return c, ok


def score(clean, usable, truth, k, tol=2):
    """found flags (with spike info) and false detections in the counting window."""
    found, info, fp = [], [], 0
    sg = np.array([sigma])
    for i in range(clean.shape[0]):
        _, s = detect_fast(clean[i][None, :], usable[i][None, :] & COUNT[None, :], sg, k)
        used = np.zeros(len(s), bool)
        for (_, s0, inf) in truth[i]:
            hit = np.flatnonzero((np.abs(s - s0) <= tol) & ~used)
            found.append(len(hit) > 0); info.append(inf)
            if len(hit):
                used[hit[0]] = True
            used |= np.abs(s - s0) <= tol + 8            # the spike's own later phases are not false detections
        fp += int((~used).sum())
    return np.array(found, bool), info, fp / (clean.shape[0] * COUNT.sum() * TS)


def calibrate(clean, usable, truth):
    for k in K_GRID:
        if score(clean, usable, truth, k)[2] <= FP_TARGET:
            return float(k)
    return float(K_GRID[-1])


def evaluate(name, fn):
    """fn(y, u) -> (clean, usable). Threshold on validation, report on test."""
    cv, uv = fn(YV, UV); k = calibrate(cv, uv, TV)
    ct, ut = fn(YT, UT)
    found, info, fpr = score(ct, ut, TT, k)
    c0, u0 = fn(Y0[TEST], U0[TEST])
    res = lambda w: float(np.sqrt(np.mean(c0[:, w][u0[:, w]] ** 2)) / sigma) if u0[:, w].any() else None
    sel = lambda f: float(np.mean(found[[f(i) for i in info]])) if any(f(i) for i in info) else None
    met = score(cv, uv, TV, k)[2] <= FP_TARGET            # False: even the highest threshold gives too many
    return {"k": k, "false_per_s": fpr, "fp_target_met_on_validation": bool(met), "recall": float(found.mean()),
            "recall_during_pulse": sel(lambda i: i["phase"] == "during"),
            "recall_after_pulse": sel(lambda i: i["phase"] == "after"),
            "recall_by_amplitude": {f"{m:g}": sel(lambda i, m=m: i["mult"] == m) for m in MULTS},
            "residual_during_x_noise": res(DURING), "residual_after_x_noise": res(AFTER),
            "n_spikes": int(len(found))}


def blank(y, u):
    c, m = blank_interp(y, ts, onset - TS, END + 1e-3)
    return c, u & ~m[None, :]


results = {"no correction": {"all": evaluate("none", lambda y, u: (y, u))},
           "blanking (pulse + 1 ms) + interpolation": {"all": evaluate("blank", blank)},
           "physics per-pulse (amplitude + droop)": {"all": evaluate("ppp", lambda y, u: (physics_perpulse(y, u), u))}}
if template_fixed is not None:
    results["physics fixed (blind template, no fitted parameter)"] = {
        "all": evaluate("pf", lambda y, u: (y - template_fixed[None, :], u))}
else:
    print("physics fixed: SKIPPED (no --template: give the committed interface prediction's probe trace)")
if salpa_available():
    peg = (int(np.flatnonzero(ts >= onset)[0]), int(np.ceil((END - onset) / TS)) + 1)
    results[SALPA_LABEL] = {"all": evaluate("salpa", lambda y, u: run_salpa(y, u, None))}
    results[SALPA_PEG_LABEL] = {"all": evaluate("salpa_peg", lambda y, u: run_salpa(y, u, peg))}
else:
    print("SALPA arms SKIPPED: the original package is not installed. Install with:\n    " + SALPA_INSTALL)
rng = np.random.default_rng(5)
avg, pca = {}, {}
for b in BUDGETS:
    ra, rp = [], []
    for _ in range(N_DRAWS if b < len(CAL) else 1):
        ids = rng.choice(CAL, b, replace=False)
        cal = Y0[ids]
        mean = cal.mean(0)
        ra.append(evaluate("avg", lambda y, u: (y - mean[None, :], u)))
        rp.append(evaluate("pca", lambda y, u: (temporal_pca(cal, y, u)[0], u)))
    for store, runs in ((avg, ra), (pca, rp)):
        store[str(b)] = {k: (float(np.median([r[k] for r in runs])) if isinstance(runs[0][k], float) else runs[0][k])
                         for k in runs[0]}
        store[str(b)]["fp_target_met_on_validation"] = bool(all(r["fp_target_met_on_validation"] for r in runs))
        store[str(b)]["draws"] = len(runs)
results["per-channel average"] = avg
results["temporal PCA per pulse (replaces low-rank; a different method)"] = pca

print(f"\n{'arm':58s} {'budget':>6} {'recall':>7} {'during':>7} {'after':>7} {'false/s':>8} {'res.during':>10} {'res.after':>9}")
f = lambda v: "   -   " if v is None else f"{v:7.2f}"
for name, r in results.items():
    for b, q in r.items():
        print(f"{name[:58]:58s} {b:>6} {f(q['recall'])} {f(q['recall_during_pulse'])} {f(q['recall_after_pulse'])} "
              f"{q['false_per_s']:8.2f} {f(q['residual_during_x_noise']):>10} {f(q['residual_after_x_noise']):>9}"
              + ("" if q["fp_target_met_on_validation"] else "   FAILS the false-detection limit: recall not comparable"))
print("(recall of software spikes at <= 2 false detections per second; residual = RMS left after the "
      "template, in units of the noise)")
out = {"label": label, "demo": DEMO, "n_traces": len(V), "split": {k: split[k] for k in ("calibration", "validation", "test")},
       "amplifier_model": {"clip_mV": clip_mV, "highpass_hz": HP, "sample_s": TS},
       "noise_scope_sample_V": raw_sd, "noise_after_amplifier_V": sigma, "spike_multiples_of_noise": MULTS,
       "phase_us": phase_us, "budgets": BUDGETS, "realisations_per_trace": N_REAL,
       "salpa": salpa_provenance() if salpa_available() else "not installed",
       "statement": "real artifact, noise and quantization; modelled amplifier and software spikes; one "
                    "channel: time course only, all spatial results remain synthetic",
       "results": results}
(OUT / "summary.json").write_text(json.dumps(out, indent=2))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
for a_, key, ttl in ((ax[0], "recall_during_pulse", "spikes during the pulse"),
                     (ax[1], "recall_after_pulse", "spikes within 1 ms after the pulse")):
    for name, r in results.items():
        if "all" in r:
            if r["all"][key] is not None:
                a_.axhline(r["all"][key], lw=1.4, ls="--" if "SALPA" in name else "-", label=name[:38],
                           color=None)
                a_.lines[-1].set_color(f"C{len(a_.lines) - 1}")
        else:
            a_.plot([int(b) for b in r], [q[key] for q in r.values()], "o-", lw=1.6, ms=4, label=name[:38])
    a_.set_xscale("log"); a_.set_ylim(-0.03, 1.03); a_.set_xlabel("calibration pulses"); a_.set_ylabel("recall")
    a_.set_title(ttl, fontsize=10); a_.grid(True, color="0.92", lw=0.5)
ax[1].legend(frameon=False, fontsize=7)
fig.suptitle(f"Aim 2 on recorded phantom artifacts [{label}]: real artifact, modelled amplifier"
             + (" -- DEMO (made-up traces)" if DEMO else ""), fontsize=10)
fig.savefig(FIG / "aim2_scope.png", dpi=160)
print(f"\ntotal {time.time()-t_start:.0f} s; wrote {OUT.relative_to(ROOT)}/summary.json and {FIG.relative_to(ROOT)}/aim2_scope.png")
