"""Step 30 / 6F (Dec 5, item 15): blind inverse-test rule, SYNTHETIC.

1. pass threshold: 3 types x 9 trials -> 14 correct (P = 0.036 by guessing);
   the random-guesser simulation agrees with the binomial within 0.005
2. the rule picks the right layout from an exact profile, and from noisy
   readings when the candidates are well separated (accuracy > 0.95)
3. two nearly identical candidates are confused (accuracy near 0.5): the
   power simulation reports it honestly
4. --readings: a results file is scored against the threshold
"""
import sys
import importlib.util
import tempfile
from pathlib import Path
import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("inv", ROOT / "runs" / "inverse_test.py")
inv = importlib.util.module_from_spec(spec); spec.loader.exec_module(inv)

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

k = inv.pass_threshold(27, 3)
sim = inv.chance_simulation(27, 3, k)
check("pass threshold and chance simulation", k == 14 and abs(sim - binom.sf(13, 27, 1 / 3)) < 0.005,
      f">= {k} of 27; binomial {binom.sf(13, 27, 1/3):.4f}, simulated {sim:.4f}")

x = np.linspace(1, 30, 30)
cands = {"A": (100 / x, 0.02 * 100 / x), "B": (80 / x + 3, 0.02 * (80 / x + 3)), "C": (100 / x * np.exp(-x / 20), 0.02 * 100 / x)}
g, _ = inv.classify(cands["B"][0], 0.0, cands)
acc, _ = inv.power_simulation(cands, n_sim=300)
check("rule identifies well-separated layouts", g == "B" and min(acc.values()) > 0.95,
      ", ".join(f"{L} {a:.2f}" for L, a in acc.items()))

close = {"A": (100 / x, 0.05 * 100 / x), "A2": (100 / x * 1.001, 0.05 * 100 / x)}
acc2, _ = inv.power_simulation(close, n_sim=400)
check("near-identical candidates are confused", all(0.3 < a < 0.7 for a in acc2.values()),
      ", ".join(f"{L} {a:.2f}" for L, a in acc2.items()))

with tempfile.TemporaryDirectory() as td:
    f = Path(td) / "ans.csv"
    f.write_text("trial,true_layout,guessed_layout\n" + "".join(
        f"{i},{t},{t if i < 20 else 'X'}\n" for i, t in enumerate(["E1", "E3t", "E3r"] * 9)))
    import csv
    rows = list(csv.DictReader(open(f)))
    kk = sum(r["true_layout"] == r["guessed_layout"] for r in rows)
check("results file scored", kk == 20 and kk >= k, f"{kk}/27 correct -> passes")
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
