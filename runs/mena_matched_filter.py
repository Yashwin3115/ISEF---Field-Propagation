"""Real-data test of the spike recovery recipe in Cai et al. 2011 / 2013
(suggested by Dr. Shelley Fried, Dec 29, 2026), on the public Mena et al. 2017
retina recordings. EXPLORATORY: these recordings were opened on Dec 5, so this
is not a blind test and changes no earlier verdict.

Recipe, for one cell at one stimulus level (51 repeats):
  1. artifact = average of the repeats that look spike-free (start: the
     quarter with the lowest match to the cell's spike), subtract it
  2. slide the cell's own spike shape along every repeat (matched filter over
     several electrodes at once); fitted size > 0.5 of the template = a spike
  3. re-average the artifact from the spike-free repeats, repeat to convergence
When (nearly) every repeat has a spike there is no spike-free average. Then
(added step, from our physics): fields are quasi-static, so the artifact is
proportional to current; the spike-free artifact of the highest level with
>= 10 spike-free repeats is scaled up by the current ratio.
CHANGED AFTER THE FIRST RUN: at first the spike-free level was chosen with the
recipe alone, which calls an all-spike level "all quiet" (it has no spike-free
repeat to average), so the scaled artifact contained spikes and every level
from 2.0 up read 0. Now it is chosen with the scaled decision itself.

Spike shapes: `templates` in Data.mat (the authors' electrical images).
Stimulating electrode 404 is never used. Rules fixed before scoring:
  electrodes for deciding: the cell's strongest, ranks 1, 3, 4, 5... (not 2)
  held-out electrode: rank 2. It never influences the decision, so the
  spike-minus-no-spike average there is an independent check: it must look
  like the cell's template there (Pearson r), against shuffled labels.
Compared with: the authors' own algorithm (activation_curves.csv, Dec 5).

    python runs/mena_matched_filter.py DIR     (DIR holds Data.mat)
"""
import sys
import json
import csv
from pathlib import Path
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "stats" / "mena_matched_filter"
STIM, CELL = 403, 17                      # 0-based: electrode 404, cell 18
LAGS = np.arange(-4, 24)                  # template shift, samples (50 us)
N_DEC = 4


def shifted(w, lag, T):
    out = np.zeros((w.shape[0], T))
    a, b = max(lag, 0), min(w.shape[1] + lag, T)
    out[:, a:b] = w[:, a - lag:b - lag]
    return out


def sizes(X, w):
    """Fitted size at the best lag, and that lag, per repeat. X: (trials, el, T)."""
    W = np.array([shifted(w, l, X.shape[2]).ravel() for l in LAGS])
    en = (W ** 2).sum(1)
    z = X.reshape(len(X), -1) @ W.T / np.sqrt(en)        # matched filter
    b = z.argmax(1)
    return z[np.arange(len(X)), b] / np.sqrt(en[b]), LAGS[b]


def classify(X, w, art=None, iters=20):
    """Returns (spike mask, size, lag, artifact)."""
    if art is not None:
        s, l = sizes(X - art, w)
        return s > 0.5, s, l, art
    s, l = sizes(X - X.mean(0), w)
    quiet = np.argsort(s)[:max(len(X) // 4, 3)]
    prev = None
    for _ in range(iters):
        art = X[quiet].mean(0)
        s, l = sizes(X - art, w)
        spk = s > 0.5
        if prev is not None and np.array_equal(spk, prev):
            break
        prev = spk
        if (~spk).sum() >= 3:
            quiet = np.flatnonzero(~spk)
    return spk, s, l, art


def main():
    d = loadmat(str(Path(sys.argv[1]) / "Data.mat"), variable_names=["TracesAll", "listAmps", "templates"])
    TR, amps = d["TracesAll"].astype(float), np.ravel(d["listAmps"])
    tm = np.ravel(d["templates"])
    ref = np.zeros((24, len(amps)))
    seen = np.zeros(24, int)
    with open(ROOT / "results/mena_comparison/mena-prediction-v1/activation_curves.csv") as f:
        for r in csv.DictReader(f):
            i = int(r["cell_index_1based"]) - 1
            ref[i, seen[i]] = float(r["p_spike"]); seen[i] += 1

    def pick(cell):
        o = np.argsort(-np.abs(tm[cell]).max(1)); o = o[o != STIM]
        return np.r_[o[0], o[2:N_DEC + 1]], o[1]
    dec, held = pick(CELL)
    w = tm[CELL][dec]
    print("deciding electrodes", dec + 1, "held-out", held + 1)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, waves = [], {}
    clean = None                           # (level, artifact on all electrodes)
    rng = np.random.default_rng(1)
    for j, I in enumerate(amps):
        X = TR[j][:, dec]
        spk, s, l, _ = classify(X, w)
        scaled = None
        if clean is not None:
            A = clean[1] * I / amps[clean[0]]
            s2, s2size, l2, _ = classify(X, w, A[dec])
            scaled = float(s2.mean())
        row = {"I": float(I), "p_recipe": float(spk.mean()), "p_scaled_artifact": scaled,
               "scaled_from": None if clean is None else float(amps[clean[0]]),
               "p_authors": float(ref[CELL, j])}
        if 3 <= spk.sum() <= len(spk) - 3:
            Y = TR[j][:, held]
            tpl = lambda m: np.mean([shifted(tm[CELL][[held]], q, 55)[0] for q in l[m]], 0)
            diff = Y[spk].mean(0) - Y[~spk].mean(0)
            t0 = tpl(spk)
            c = np.corrcoef(diff, t0)[0, 1]
            null = []
            for _ in range(2000):
                m = rng.permutation(spk)
                null.append(np.corrcoef(Y[m].mean(0) - Y[~m].mean(0), t0)[0, 1])
            row |= {"heldout_r": float(c), "heldout_size": float(diff @ t0 / (t0 @ t0)),
                    "p_perm": float((1 + np.sum(np.array(null) >= c)) / 2001),
                    "median_trough_ms": float(np.median(l[spk] + tm[CELL][dec[0]].argmin()) * .05)}
            waves[j] = (diff, t0)
        # decision: the scaled artifact once there is one, else the recipe
        fin = spk if clean is None else s2
        row["p_final"] = float(fin.mean())
        # baselines on the strongest deciding electrode
        e0 = X[:, 0]; sg = np.median(np.abs(np.diff(e0[:, 40:], axis=1))) / 0.6745 / 2 ** .5
        m = e0 - e0.mean(0)
        row["p_mean_subtraction_threshold"] = float((m[:, 7:33].min(1) < -5 * sg).mean())
        row["p_blanking_1ms_threshold"] = float((e0[:, 20:33].min(1) < -5 * sg).mean())
        if clean is not None and (~fin).sum() >= 10:      # how well does the artifact scale with current?
            obs, pr = TR[j][~fin].mean(0), clean[1] * I / amps[clean[0]]
            q = np.r_[dec, held]
            row["scaling_error"] = float(np.linalg.norm(obs[q] - pr[q]) / np.linalg.norm(obs[q]))
        if clean is not None and fin.mean() >= 0.9:       # held-out check where nearly all repeats fire
            res = TR[j][fin][:, held].mean(0) - clean[1][held] * I / amps[clean[0]]
            t0 = np.mean([shifted(tm[CELL][[held]], q, 55)[0] for q in l2[fin]], 0)
            row["heldout_r_scaled"] = float(np.corrcoef(res, t0)[0, 1])
            row["heldout_size_scaled"] = float(res @ t0 / (t0 @ t0))
        if j == 22:
            np.savez(OUT / "example_level.npz", raw=X[:, 0], art=(clean[1] * I / amps[clean[0]])[dec[0]],
                     spk=fin, I=I)
        if (~fin).sum() >= 10:
            clean = (j, TR[j][~fin].mean(0))
        row["sizes"] = s.round(3).tolist()
        rows.append(row)
        print(f"I {I:.3f} recipe {row['p_recipe']:.2f} scaled {scaled if scaled is None else round(scaled,2)} "
              f"authors {row['p_authors']:.2f}  held-out r {row.get('heldout_r', float('nan')):.3f} "
              f"size {row.get('heldout_size', float('nan')):.2f} p {row.get('p_perm')} "
              f"FINAL {row['p_final']:.2f} meanthr {row['p_mean_subtraction_threshold']:.2f} blank {row['p_blanking_1ms_threshold']:.2f} "
              f"scale err {row.get('scaling_error')} size2 {None if scaled is None else np.percentile(s2size,[5,50,95]).round(2)}")
    # false-alarm control: levels where the authors' method finds cell 18 silent, other cells
    fa = {}
    for c in range(24):
        dd, _ = pick(c)
        snr = np.linalg.norm(tm[c][dd]) / 3
        pp = [classify(TR[j][:, dd], tm[c][dd])[0].mean() for j in range(15)]
        fa[c + 1] = {"template_snr": float(snr), "spike_fraction_low_levels": float(np.mean(pp)),
                     "authors": float(ref[c, :15].mean())}
    print({k: (round(v["template_snr"], 1), round(v["spike_fraction_low_levels"], 3), round(v["authors"], 3)) for k, v in fa.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"what": __doc__, "deciding_electrodes": (dec + 1).tolist(),
        "heldout_electrode": int(held + 1), "levels": rows, "false_alarm_control": fa}, indent=1))
    np.savez(OUT / "heldout_waves.npz", **{f"{k}_{n}": v for k, q in waves.items() for n, v in zip(("diff", "tpl"), q)})


main()
