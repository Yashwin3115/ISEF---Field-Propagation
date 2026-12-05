"""mena-prediction-v1.1 (Dec 5): the frozen v1 prediction and rules, scored on
Data.mat `Art` (stimulating electrode 404) instead of Art0.mat (electrode 316).
Spec: notes/mena_v1_1_spec.md. Refuses unless the tag mena-prediction-v1.1
exists and RULE equals the v1 prediction's rules.

    python runs/mena_compare_v1_1.py DIR        (DIR holds Data.mat)
"""
import sys, json, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mena import prediction, p1_scores, hybrid_vs_lowrank, RULE

TAG = "mena-prediction-v1.1"
PRED_TAG = "mena-prediction-v1"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    tags = subprocess.run(["git", "-C", str(ROOT), "tag", "--list", TAG], capture_output=True, text=True).stdout.split()
    if TAG not in tags:
        sys.exit(f"REFUSED: tag {TAG} does not exist.")
    pred_rules = json.loads((ROOT / "results" / "mena_predictions" / PRED_TAG / "prediction.json").read_text())["rules"]
    if pred_rules != RULE:
        sys.exit("REFUSED: the pass rules in src/mena.py differ from the tagged v1 prediction's")
    from scipy.io import loadmat
    d = loadmat(str(Path(sys.argv[1]) / "Data.mat"), variable_names=["Art", "stimElecs", "listAmps"])
    art = np.asarray(d["Art"], float)
    stim = int(np.ravel(d["stimElecs"])[0])
    P = prediction()
    if art.ndim != 3 or art.shape[1] != 512 or stim != P["stim_index"] + 1:
        sys.exit(f"Art shape {art.shape}, stimElecs {stim}: not (J, 512, T) with electrode 404; stopping")
    out = {"tag": TAG, "prediction": PRED_TAG, "data": "Data.mat Art", "Art_shape": list(art.shape), "stimElecs": stim,
           "P1": p1_scores(art, P), "4B_hybrid": hybrid_vs_lowrank(art, P)}
    o = ROOT / "results" / "mena_comparison" / TAG
    o.mkdir(parents=True, exist_ok=True)
    (o / "comparison.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"P1": {k: out["P1"][k] for k in ("median_in_band_fraction", "median_spearman", "pass")},
                      "4B": {k: out["4B_hybrid"][k] for k in ("noninferior_fraction", "median_physics_VE", "pass")}}, indent=2))


if __name__ == "__main__":
    main()
