"""Plan step 30 / Part 6F (Dec 5, item 15): the blind inverse test and its
chance simulation.

One of us secretly picks the setup (which return: far wall E1_distance, top
mesh E3_return_top, ring E3_return_ring; optionally the E4 fill depths) and
saves it in a locked file. The other identifies it from the voltage readings
alone, with this rule, written down BEFORE the test:

  RULE  For each candidate layout L, chi2_L = sum over positions and both
        conditions of ((reading - prediction_L) / s_L)^2, where s_L is the
        prediction's band half-width / 1.96 combined in quadrature with the
        reading's own SE. The readings are converted to G = V sigma / I with
        the conductivity and current measured on the day. The answer is the
        L with the smallest chi2_L. The rule has no free parameter.
  PASS  With K candidate types and n trials (at least 9 per type), the test
        passes if the number of correct identifications k satisfies
        P(X >= k) <= 0.05 for X ~ Binomial(n, 1/K), i.e. it is unlikely
        to happen by guessing.

The chance simulation draws a random guesser 100,000 times to confirm the
binomial threshold. The power simulation draws synthetic readings from each
candidate's own predicted band and applies the rule, which gives the expected
accuracy if the predictions are right.

    python runs/inverse_test.py results/phantom_predictions/<tag> [--layouts E1_distance,E3_return_top,E3_return_ring]
        [--trials-per-type 9] [--readings answers.csv]   (answers.csv: trial, true_layout, guessed_layout)
OUTPUT results/inverse_test/<tag>/inverse_rule.json
"""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ["E1_distance", "E3_return_top", "E3_return_ring"]


def profile(pred, L):
    rows = pred["experiments"][L]["rows"]
    mu = np.array([[r["G_A_per_m"], r["G_B_per_m"]] for r in rows]).ravel()
    lo = np.array([[r["G_A_lo_per_m"], r["G_B_lo_per_m"]] for r in rows]).ravel()
    hi = np.array([[r["G_A_hi_per_m"], r["G_B_hi_per_m"]] for r in rows]).ravel()
    return mu, np.maximum((hi - lo) / 2 / 1.96, 1e-12)


def classify(y, y_se, cands):
    """cands: {L: (mu, s)}. Returns the L with the smallest chi2 and all chi2."""
    chi = {L: float(np.sum(((y - mu) / np.sqrt(s ** 2 + y_se ** 2)) ** 2)) for L, (mu, s) in cands.items()}
    return min(chi, key=chi.get), chi


def pass_threshold(n, K, alpha=0.05):
    """Smallest k with P(Binomial(n, 1/K) >= k) <= alpha."""
    for k in range(n + 1):
        if binom.sf(k - 1, n, 1 / K) <= alpha:
            return k
    return None


def chance_simulation(n, K, k_pass, n_sim=100_000, seed=1):
    rng = np.random.default_rng(seed)
    hits = rng.binomial(n, 1 / K, n_sim)
    return float(np.mean(hits >= k_pass))


def power_simulation(cands, n_sim=2000, reading_se_rel=0.0, seed=2):
    rng = np.random.default_rng(seed)
    acc = {}
    conf = {L: {M: 0 for M in cands} for L in cands}
    for L, (mu, s) in cands.items():
        ok = 0
        for _ in range(n_sim):
            y_se = np.abs(mu) * reading_se_rel
            y = mu + rng.normal(0, 1, mu.size) * np.sqrt(s ** 2 + y_se ** 2)
            g, _ = classify(y, y_se, cands)
            conf[L][g] += 1; ok += g == L
        acc[L] = ok / n_sim
    return acc, conf


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    def opt(name, default=None):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
    if not args:
        sys.exit(__doc__)
    pdir = Path(args[0])
    layouts = opt("--layouts", ",".join(DEFAULT)).split(",")
    per = int(opt("--trials-per-type", 9))
    pred = json.loads((pdir / "predictions.json").read_text())
    cands = {L: profile(pred, L) for L in layouts}
    K, n = len(layouts), per * len(layouts)
    k_pass = pass_threshold(n, K)
    p_chance = chance_simulation(n, K, k_pass)
    acc, conf = power_simulation(cands)
    # expected chance of passing if the predictions are right: binomial with the mean accuracy
    mean_acc = float(np.mean(list(acc.values())))
    power = float(binom.sf(k_pass - 1, n, mean_acc))
    out = {"layouts": layouts, "trials_per_type": per, "n_trials": n, "K": K, "pass_if_correct_at_least": k_pass,
           "binomial_p_at_threshold": float(binom.sf(k_pass - 1, n, 1 / K)), "chance_simulation_pass_rate": p_chance,
           "expected_accuracy_by_layout": acc, "confusion_counts": conf, "power_if_predictions_right": power,
           "rule": "smallest chi2 against each candidate's committed prediction (bands as SD = half-width/1.96, "
                   "combined with the reading SE); readings as G = V sigma / I with the day's sigma and current",
           "predictions": str(pdir)}
    ans = opt("--readings")
    if ans:
        import csv
        rows = list(csv.DictReader(open(ans)))
        k = sum(r["true_layout"] == r["guessed_layout"] for r in rows)
        out["result"] = {"n": len(rows), "correct": k, "passes": bool(len(rows) >= n and k >= k_pass),
                         "binomial_p": float(binom.sf(k - 1, len(rows), 1 / K))}
    o = ROOT / "results" / "inverse_test" / pdir.name
    o.mkdir(parents=True, exist_ok=True)
    (o / "inverse_rule.json").write_text(json.dumps(out, indent=2))
    print(f"{K} types x {per} trials = {n}: pass if >= {k_pass} correct (p = {out['binomial_p_at_threshold']:.4f}; "
          f"chance simulation {p_chance:.4f}); expected accuracy " +
          ", ".join(f"{L} {a:.2f}" for L, a in acc.items()) + f"; power {power:.3f}")
    print(f"wrote {o.relative_to(ROOT)}/inverse_rule.json")
    return out


if __name__ == "__main__":
    main()
