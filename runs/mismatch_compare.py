"""Plan step 28 addendum (Dec 5): loader and comparison path for the
two-probe mismatch test. NOT run on data in this commit (--demo only).

Experiment: 40-60 single pulses recorded on two probes at the same place;
probe B has a 1 nF capacitor in series (the deliberate mismatch). With the
recording input resistance R_in (preamp, REQUIRED blank) the capacitor makes
a first-order high-pass with tau = R_in x C (1 nF x 10 MOhm = 10 ms). The
PREDICTION: trace B = HP_tau(trace A), sample by sample.

Comparison, per pulse: residual of the prediction rms(B - HP(A)) and of the
null "no mismatch" rms(B - A), over the pulse and 2 ms after it; Wilcoxon
signed-rank (one-sided) that the prediction's residual is smaller, and the
fitted tau per pulse against the predicted tau +- its tolerance band.

Guards (blind rule): a data run needs R_in filled, at least 40 pulse files,
and the git tag mismatch-prediction-v1 to exist (the prediction is tagged
before any comparison).

    python runs/mismatch_compare.py --demo
    python runs/mismatch_compare.py --data DIR      (DIR/*.csv, CH1 = probe A, CH2 = probe B)
"""
import sys
import json
import subprocess
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from scope import read_scope_csv

MISMATCH = {"C_series_F": 1e-9, "C_tolerance_rel": 0.10, "R_input_ohm": None, "R_input_tolerance_rel": None,
            "note": "R_input: the preamp input resistance on probe B's channel (REQUIRED, measure it)"}
MIN_PULSES, MAX_PULSES = 40, 60
TAG = "mismatch-prediction-v1"


def highpass(t, v, tau):
    """Exact first-order high-pass of a piecewise-linear input (C in series,
    R to ground): y' = v' - y / tau."""
    y = np.zeros_like(v)
    for k in range(1, len(v)):
        dt = t[k] - t[k - 1]
        a = np.exp(-dt / tau)
        y[k] = a * y[k - 1] + (v[k] - v[k - 1]) * tau / dt * (1 - a)
    return y


def predicted_tau(m=MISMATCH):
    if m["R_input_ohm"] is None:
        return None, None
    tau = m["R_input_ohm"] * m["C_series_F"]
    rel = np.hypot(m["C_tolerance_rel"], m["R_input_tolerance_rel"] or 0.0)
    return tau, (tau * (1 - 2 * rel), tau * (1 + 2 * rel))


def compare_pulse(t, a, b, tau, window):
    a = a - np.mean(a[t < 0]); b = b - np.mean(b[t < 0])
    w = (t >= 0) & (t <= window)
    hp = highpass(t, a, tau)
    rp = float(np.sqrt(np.mean((b - hp)[w] ** 2)))
    rn = float(np.sqrt(np.mean((b - a)[w] ** 2)))
    fit = minimize_scalar(lambda lt: np.mean((b - highpass(t, a, np.exp(lt)))[w] ** 2),
                          bounds=(np.log(tau / 100), np.log(tau * 100)), method="bounded")
    return {"rms_prediction_V": rp, "rms_null_V": rn, "tau_fit_s": float(np.exp(fit.x))}


def compare(files, m=MISMATCH, window=None):
    tau, band = predicted_tau(m)
    res = []
    for f in files:
        d = read_scope_csv(f)
        ch = list(d["channels"].values())
        res.append(compare_pulse(d["t"], ch[0], ch[1], tau, window or (d["t"].max())))
    rp = np.array([r["rms_prediction_V"] for r in res]); rn = np.array([r["rms_null_V"] for r in res])
    taus = np.array([r["tau_fit_s"] for r in res])
    p = float(wilcoxon(rp, rn, alternative="less").pvalue)
    inside = float(np.mean((taus >= band[0]) & (taus <= band[1])))
    return {"n_pulses": len(res), "tau_predicted_s": tau, "tau_band_s": [float(x) for x in band],
            "tau_fit_median_s": float(np.median(taus)), "fraction_tau_inside_band": inside,
            "wilcoxon_p_prediction_better_than_null": p,
            "median_rms_prediction_V": float(np.median(rp)), "median_rms_null_V": float(np.median(rn)),
            "pass": bool(p < 0.05 and inside >= 0.9 and np.median(taus) >= band[0] and np.median(taus) <= band[1]),
            "pass_rule": "Wilcoxon p < 0.05 AND >= 90% of fitted tau inside the band AND the median inside",
            "per_pulse": res}


def make_demo(outdir, n=48, tau_true=10e-3, seed=0, pw=200e-6, noise=20e-6):
    """Synthetic pulses: probe A a rectangular biphasic pulse at the plateau
    level plus noise; probe B = HP_tau_true(A) plus independent noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(-0.5e-3, 2.5e-3, 2e-6)
    outdir.mkdir(parents=True, exist_ok=True)
    files = []
    for k in range(n):
        amp = 5e-3 * (1 + 0.05 * rng.normal())
        clean = amp * ((t >= 0) & (t < pw)) - amp * ((t >= pw) & (t < 2 * pw))
        b = highpass(t, clean, tau_true)
        A = clean + rng.normal(0, noise, len(t)); B = b + rng.normal(0, noise, len(t))
        f = outdir / f"pulse_{k:03d}.csv"
        np.savetxt(f, np.column_stack([t, A, B]), delimiter=",", header="time,CH1,CH2", comments="")
        files.append(f)
    return files


def main():
    if "--demo" in sys.argv:
        out = ROOT / "results" / "runs" / "mismatch_demo"
        import tempfile
        out.mkdir(parents=True, exist_ok=True)
        files = make_demo(Path(tempfile.mkdtemp(prefix="mismatch_demo_")), tau_true=100e-6)   # 100 kOhm x 1 nF = 100 us
        m = dict(MISMATCH, R_input_ohm=100e3, R_input_tolerance_rel=0.05)
        r = compare(files, m, window=2 * 200e-6 + 2e-3)
        m_wrong = dict(m, R_input_ohm=1e6)
        rw = compare(files, m_wrong, window=2 * 200e-6 + 2e-3)
        s = {"demo": True, "note": "SYNTHETIC pulses only; tau_true 100 us", "right_model": {k: v for k, v in r.items() if k != "per_pulse"},
             "wrong_model_R_x10": {k: v for k, v in rw.items() if k != "per_pulse"}}
        (out / "summary.json").write_text(json.dumps(s, indent=2))
        print(f"right model: pass {r['pass']}, p {r['wilcoxon_p_prediction_better_than_null']:.1e}, "
              f"tau fit {r['tau_fit_median_s']*1e6:.2f} us in band {[round(float(x)*1e6, 1) for x in r['tau_band_s']]}")
        print(f"R x10 model: pass {rw['pass']}, tau inside {rw['fraction_tau_inside_band']:.2f}")
        return
    if "--data" not in sys.argv:
        sys.exit(__doc__)
    if MISMATCH["R_input_ohm"] is None:
        sys.exit("REFUSED: MISMATCH['R_input_ohm'] is a required blank")
    tags = subprocess.run(["git", "-C", str(ROOT), "tag", "--list", TAG], capture_output=True, text=True).stdout
    if TAG not in tags.split():
        sys.exit(f"REFUSED: tag {TAG} does not exist; commit and tag the prediction before comparing")
    files = sorted(Path(sys.argv[sys.argv.index("--data") + 1]).glob("*.csv"))
    if not MIN_PULSES <= len(files) <= MAX_PULSES:
        sys.exit(f"REFUSED: {len(files)} pulse files; the plan asks for {MIN_PULSES}-{MAX_PULSES}")
    r = compare(files)
    out = ROOT / "results" / "runs" / "mismatch_compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(r, indent=2))
    print(json.dumps({k: v for k, v in r.items() if k != "per_pulse"}, indent=2))


if __name__ == "__main__":
    main()
