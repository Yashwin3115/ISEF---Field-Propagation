"""Aim 2 add-on (Dec 29, 2026): does a MATCHED FILTER find spikes better than a
threshold crossing once the artifact is removed?

Idea from Dr. Shelley Fried (email, Dec 29, 2026) and Cai et al. 2011
(J Neurophysiol 106:153, Fig. 5) and 2013 (J Neural Eng 10:036009, Fig. 1):
average each cell's spikes recorded WITHOUT stimulation, then slide that
average along the artifact-subtracted trace.

SIMULATED data, exploratory (added after the Dec 5 results). Same world, seeds,
split, artifact templates and scoring as the S1 section of aim2_budget.py; the
only thing that changes is the detector. Rules fixed before running:
  detectors
    A  threshold, k = 5                      (the Dec 5 detector, unchanged)
    B  threshold + 1 ms dead time, k tuned   (the same dead time and tuning the
                                              matched filter gets, so C vs B is
                                              the fair comparison)
    C  matched filter, k tuned
  k is tuned on the 10 validation pulses: the smallest k in 3-12 with <= 2 false
  detections per electrode per second 0-3 ms after the pulse. Scored once on
  the 20 test pulses.
  Primary: F1 per test pulse, C vs B, physics template, at 5, 10, 20, 40 uV
  noise; paired t-test, one-sided, alpha 0.05, Bonferroni x4.
  Spike templates: 200 spikes per electrode from a separate stimulation-free
  recording with the same noise, found with a 5-sigma threshold and aligned on
  their trough. Electrodes with < 10 such spikes use the average shape of the
  others.
  Stress test: spikes after the pulse are 15% slower and 20% smaller than the
  template (evoked spikes need not equal spontaneous ones).
Caveat: one cell per electrode with a fixed shape, which is easier than tissue.

    python runs/aim2_matched_filter.py
"""
import sys
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "runs" / "aim2_budget.py"
sys.path.insert(0, str(ROOT / "src"))
from matched_filter import (learn_templates, matched_score, detect_matched,  # noqa: E402
                            detect_threshold_deadtime)

OUT = ROOT / "results" / "runs" / "aim2_matched_filter"
NOISES = [5e-6, 10e-6, 20e-6, 40e-6]
KS = np.arange(3.0, 12.01, 0.25)
FP_TARGET = 2.0

text = SRC.read_text()
cut = text.index("for HP, level in itertools.product(HP_LIST, LEVELS):")
argv0, sys.argv = sys.argv, [str(SRC)]
g = {"__file__": str(SRC), "__name__": "aim2_setup"}
exec(compile(text[:cut], str(SRC), "exec"), g)
sys.argv = argv0

T, V, cal = g["split"]["test"], g["split"]["validation"], g["draws"][20][0]
t_samp, t_fine, T0, T1, SUB, PHASE, WIN, POST, TS, n, n_el = (g[k] for k in (
    "t_samp", "t_fine", "T0", "T1", "SUB", "PHASE", "WIN", "POST", "TS", "n", "n_el"))
HP = g["S1_HP"]
W, names, amp_of, wf_of = g["WAVEFORMS"], g["wf_names"], g["amp_of"], g["wf_of"]
record, noise_level, detect_fast = g["record"], g["noise_level"], g["detect_fast"]
SAT, RECOVER = 3e-3, g["RECOVER"]
print("true artifact arm and seeds taken from aim2_budget.py")


def stressed_pulse(p):
    """Same spikes as pulses[p], but those after the pulse are 15% slower, 20% smaller."""
    _, truth = g["pulses"][p]
    sp = np.zeros((n_el, len(t_fine)))
    for k, _, _, tt, w in truth:
        s, a = (1.15, 0.8) if tt >= 0 else (1.0, 1.0)
        sp[k] += a * amp_of[k] * W[names[w]]((t_fine - tt) * 1e3 / s)
    return sp, truth


def templates(noise):
    r = np.random.default_rng(555)
    snips, sig = [], np.zeros(n_el)
    n_sp, L = 200, 120
    tf = (np.arange(L * SUB) + 0.5) * TS / SUB
    learned = []
    for k in range(n_el):
        t0 = r.uniform(2.5e-3, 3.5e-3, n_sp)
        x = amp_of[k] * W[names[wf_of[k]]]((tf[None] - t0[:, None]) * 1e3)
        y, _ = record(np.zeros_like(x), x, noise, SAT, SUB, 0, r, HP)
        learned.append(y)
        sig[k] = np.median(np.abs(y[:, :30])) / 0.6745
    return learn_templates(learned, sig)


def score_events(e, s, usable_i, truth):
    """TP, FP, N as in the S1 scoring (0-3 ms after the pulse, +-2 samples,
    spikes the amplifier could not record left out). Also evoked 0-1 ms."""
    hit = np.zeros((n_el, n), bool); hit[e, s] = True
    near = np.zeros((n_el, n), bool)
    tp = nt = etp = ent = 0
    for k, b, ev, lat, _ in truth:
        near[k, max(b - 2, 0):b + 3] = True
        if not (0 <= lat < 3e-3) or not usable_i[k, min(max(b, 0), n - 1)]:
            continue
        f = hit[k, max(b - 2, 0):b + 3].any()
        nt += 1; tp += f
        if ev and lat < 1e-3:
            ent += 1; etp += f
    fp = int((POST[s] & ~near[e, s]).sum())
    return tp, fp, nt, etp, ent


def f1(c):
    return 2 * c[0] / (2 * c[0] + c[1] + (c[2] - c[0]))


res = {"what": __doc__, "conditions": {}}
for stress in (False, True):
    if stress:
        for p in sorted(set(T) | set(V)):
            g["pulses"][p] = stressed_pulse(p)
    for noise in NOISES:
        d, _ = g["make_data"](HP, "none", ids=sorted(set(cal) | set(T) | set(V)), noise=noise)
        Ys, Us = np.array([d[p][0] for p in cal]), np.array([d[p][1] for p in cal])
        cnt = Us.sum(0); U = cnt > 0
        M = np.where(U, (Ys * Us).sum(0) / np.maximum(cnt, 1), 0.0)
        model, *_ = g["fit_physics"](M, U, g["Zp"], g["Rp"], g["C_GRID"], t_fine - T0, -T0, SUB, PHASE,
                                     window=WIN, offset=True, hp_hz=HP, refine=True)
        tmpl, n_own = learn = templates(noise)
        arts = {"physics template": lambda y: y - model, "per-channel average": lambda y: y - M,
                "no correction": lambda y: y}
        blank = (t_samp >= 0) & (t_samp < 1e-3)
        cond = {"electrodes_with_own_template": int(n_own), "arms": {}}
        for art, fn in arts.items():
            dets = {"A": lambda c, u, s, k: detect_fast(c, u, s, k),
                    "B": lambda c, u, s, k: detect_threshold_deadtime(c, u, s, k),
                    "C": lambda c, u, s, k: detect_matched(c, u, s, tmpl, k)}
            for nm, det in dets.items():
                def run(ids, k):
                    return np.array([score_events(*det(fn(d[p][0]), d[p][1], d[p][2], k), d[p][1], d[p][3])
                                     for p in ids])
                if nm == "A":
                    k = 5.0
                else:
                    lo, hi = -1, len(KS) - 1
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        rate = run(V, KS[mid])[:, 1].sum() / (n_el * len(V) * 3e-3)
                        lo, hi = (lo, mid) if rate <= FP_TARGET else (mid, hi)
                    k = float(KS[hi])
                c = run(T, k); tot = c.sum(0)
                cond["arms"][f"{art} | {nm}"] = {
                    "k": k, "f1_per_pulse": [float(f1(r)) for r in c], "f1": float(f1(tot)),
                    "precision": float(tot[0] / max(tot[0] + tot[1], 1)), "recall": float(tot[0] / tot[2]),
                    "recall_evoked_first_ms": float(tot[3] / tot[4]), "n_evoked_first_ms": int(tot[4]),
                    "fp_per_electrode_s": float(tot[1] / (n_el * len(T) * 3e-3))}
        a = cond["arms"]
        C, B = (np.array(a[f"physics template | {x}"]["f1_per_pulse"]) for x in "CB")
        dd = C - B; se = dd.std(ddof=1) / len(dd) ** .5
        tt = stats.ttest_rel(C, B, alternative="greater")
        h = stats.t.ppf(.975, len(dd) - 1) * se
        cond["C_vs_B_physics"] = {"mean_diff": float(dd.mean()), "ci95": [float(dd.mean() - h), float(dd.mean() + h)],
                                  "t": float(tt.statistic), "p_bonf": float(min(1, 4 * tt.pvalue)), "wins": int((dd > 0).sum())}
        key = f"{noise*1e6:g} uV" + (" stressed" if stress else "")
        res["conditions"][key] = cond
        print("\n==", key, "own templates", n_own, cond["C_vs_B_physics"])
        for q, v in a.items():
            print(f"  {q:28s} k {v['k']:5.2f} F1 {v['f1']:.3f} P {v['precision']:.3f} R {v['recall']:.3f} "
                  f"first-ms {v['recall_evoked_first_ms']:.3f} fp/s {v['fp_per_electrode_s']:.2f}", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.json").write_text(json.dumps(res, indent=1))
