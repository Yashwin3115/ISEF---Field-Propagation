"""Item 6 (Dec 5): compare mena-prediction-v1 with the Mena 2017 data.
DO NOT RUN before the tag mena-prediction-v1 exists (it refuses).

    python runs/mena_compare.py DIR [--observed-thresholds FILE.csv]

DIR holds Art0.mat and Data.mat from gomena/spike_separation_artifacts.
P1 (spatial pattern) and 4B (hybrid) use Art0(j, e, t). Step 9 uses the 24
EIs in Data.mat (templates) for the cell footprints, and the observed 50%
activation amplitude per cell from FILE.csv (columns: cell_index_1based,
threshold; "inf" when the cell never reached 50%), e.g. from running the
authors' Example.m. Pass rules: notes/mena_pass_criteria.md (fixed before
the tag). Output: results/mena_comparison/<tag>/comparison.json.
"""
import sys
import json
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mena import prediction, p1_scores, hybrid_vs_lowrank, step9_order, step9_score, RULE

TAG = "mena-prediction-v1"


def loadmat(path):
    try:
        from scipy.io import loadmat as lm
        return lm(str(path), squeeze_me=True)
    except NotImplementedError:                       # v7.3 (HDF5): MATLAB axis order is reversed
        import h5py
        f = h5py.File(path, "r")
        return {k: np.array(f[k]).T for k in f.keys() if not k.startswith("#")} | {"_h5": f}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    tags = subprocess.run(["git", "-C", str(ROOT), "tag", "--list", TAG], capture_output=True, text=True).stdout.split()
    if TAG not in tags:
        sys.exit(f"REFUSED: tag {TAG} does not exist. Commit the prediction and tag it first.")
    pred_rules = json.loads((ROOT / "results" / "mena_predictions" / TAG / "prediction.json").read_text())["rules"]
    if pred_rules != RULE:
        sys.exit("REFUSED: the pass rules in src/mena.py differ from the tagged prediction's")
    d = Path(sys.argv[1])
    a0 = loadmat(d / "Art0.mat")
    P = P_full = prediction()           # P_full: all 512 electrodes (step 9 uses the 512-electrode EIs)
    loader_note = None
    if "Art0" in a0:
        art = np.asarray(a0["Art0"], float)
    else:
        # Loader fix (Dec 5, after seeing only variable names and shapes, before any values were used):
        # the file holds Arts0 (J, 511, T) and els (1-based electrode numbers of those 511 rows);
        # electrode 316 (808 um from 404, outside the P1 radius) is absent. The prediction is
        # restricted to the electrodes present; the pass rules are unchanged.
        art = np.asarray(a0["Arts0"], float)
        els = np.asarray(a0["els"]).ravel().astype(int) - 1
        if art.shape[1] != len(els) or P["stim_index"] not in els:
            sys.exit(f"Arts0 shape {art.shape} / els {len(els)}: cannot map to electrodes; stopping")
        stim = int(np.flatnonzero(els == P["stim_index"])[0])
        P = {k: (v[els] if isinstance(v, np.ndarray) and len(v) == 512 else v) for k, v in P.items()} | {"stim_index": stim}
        missing = sorted(set(range(512)) - set(els.tolist()))
        loader_note = f"Arts0 {list(art.shape)} with els; electrodes absent (1-based): {[m + 1 for m in missing]}"
    if art.ndim != 3:
        sys.exit(f"Art0 shape {art.shape}: expected (J, E, T); stopping")
    out = {"tag": TAG, "Art0_shape": list(art.shape), "loader_note": loader_note,
           "P1": p1_scores(art, P), "4B_hybrid": hybrid_vs_lowrank(art, P)}
    data = loadmat(d / "Data.mat")
    ta = np.asarray(data["TracesAll"]) if "TracesAll" in data else None
    out["TracesAll_shape"] = None if ta is None else list(ta.shape)
    out["trials_per_amplitude"] = None if ta is None else int(ta.shape[1])
    out["listAmps_length"] = int(np.size(data["listAmps"])) if "listAmps" in data else None
    if "--observed-thresholds" in sys.argv:
        import csv
        rows = list(csv.DictReader(open(sys.argv[sys.argv.index("--observed-thresholds") + 1])))
        obs = np.full(len(data["templates"]), np.inf)
        for r in rows:
            obs[int(r["cell_index_1based"]) - 1] = float(r["threshold"])
        dist = step9_order(list(data["templates"]), P_full["xy_m"], P_full["stim_index"])
        out["step9"] = step9_score(dist, obs) | {"footprint_min_distance_um": (dist * 1e6).tolist()}
    o = ROOT / "results" / "mena_comparison" / TAG
    o.mkdir(parents=True, exist_ok=True)
    (o / "comparison.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
