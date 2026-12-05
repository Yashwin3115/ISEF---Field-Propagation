"""Item 6 (Dec 5): blind prediction mena-prediction-v1 (Parts 3C.1-3C.2, 4B,
plan step 9) for the Mena et al. 2017 data (stimulating electrode 404).

Reads ONLY data/mena_geometry/getElectrodeCoords.m. Writes the predicted
normalized artifact amplitude per electrode (nominal + band over the
candidate returns/references, widened by the gain spread), the fixed pass
rules (also in notes/mena_pass_criteria.md) and the step 9 rule.

    python runs/mena_predict.py [--label mena-prediction-v1]

Refuses to overwrite an existing label. Commit the output, then
`git tag mena-prediction-v1`, BEFORE runs/mena_compare.py is ever run.
"""
import sys
import json
import hashlib
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mena import (prediction, RULE, RETURNS, REFERENCES, A_STIM, GAIN_SD, RETURN_EQUIV_RADIUS,
                  STIM_ELECTRODE, COORDS_M, neighbours)

label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "mena-prediction-v1"
OUT = ROOT / "results" / "mena_predictions" / label
if OUT.exists():
    sys.exit(f"REFUSED: {OUT.relative_to(ROOT)} exists; a committed prediction is never overwritten (use a new --label)")
OUT.mkdir(parents=True)

P = prediction()
xy, i = P["xy_m"], P["stim_index"]
commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
summary = {
    "label": label, "code_commit_at_run": commit,
    "geometry_file": str(COORDS_M.relative_to(ROOT)),
    "geometry_sha256": hashlib.sha256(COORDS_M.read_bytes()).hexdigest(),
    "source": "gomena/spike_separation_artifacts @ 898e8c21759bdf81dc0dead6b8a46303936cf8bd (MIT)",
    "stimulating_electrode_1based": STIM_ELECTRODE, "stim_xy_um": (xy[i] * 1e6).tolist(),
    "normalization_neighbours_1based": (neighbours(xy, i) + 1).tolist(),
    "assumed": {"stim_disk_radius_um": A_STIM * 1e6, "gain_sd": GAIN_SD,
                "return_equivalent_radius_mm": RETURN_EQUIV_RADIUS * 1e3,
                "medium": "homogeneous conductor above an insulating plane (retina + Ames as one)",
                "returns": RETURNS, "references": list(REFERENCES)},
    "data_shapes_from_README_only": {
        "Art0": "Art0(j, e, t): J = 34 amplitudes, E = 512 electrodes, T = 55 samples",
        "TracesAll": "TracesAll(j, n_j, t, e): n_j = 51 trials (note the axis order differs from Art0: e last)",
        "templates": "24 EIs, each V(e, t)",
        "stimElecs": 404,
        "open_questions_settled": "51 trials (not 50) and J = 34 artifact amplitudes per the README; "
                                  "mena_compare.py checks the shapes on load and stops if they differ"},
    "rules": RULE,
    "P1_scored_electrodes": "distance <= 600 um, not the stimulating electrode, predicted nominal >= 0.05",
    "step9_rule": "cells ordered by the smallest distance from electrode 404 to their EI footprint "
                  "(peak-to-peak >= 10% of the cell's own maximum); nearest = predicted first to respond",
}
(OUT / "prediction.json").write_text(json.dumps(summary, indent=2, default=str))
lines = ["electrode_1based,x_um,y_um,distance_um,nominal,band_lo,band_hi," +
         ",".join(f'"{k}"' for k in P["by_return"])]
for e in range(len(xy)):
    lines.append(f"{e+1},{xy[e,0]*1e6:.1f},{xy[e,1]*1e6:.1f},{P['distance_m'][e]*1e6:.1f},{P['nominal'][e]:.5f},"
                 f"{P['band_lo'][e]:.5f},{P['band_hi'][e]:.5f}," + ",".join(f"{v[e]:.5f}" for v in P["by_return"].values()))
(OUT / "pattern.csv").write_text("\n".join(lines) + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
o = np.argsort(P["distance_m"])
d = P["distance_m"][o] * 1e6
ax[0].fill_between(d, P["band_lo"][o], P["band_hi"][o], alpha=0.3, label="band (returns x references, gains)")
ax[0].plot(d, P["nominal"][o], "k.", ms=2, label="nominal (distant ground)")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(50, 2000); ax[0].set_ylim(0.01, 3)
ax[0].set_xlabel("distance from electrode 404 (um)"); ax[0].set_ylabel("amplitude / mean of 6 neighbours")
ax[0].legend(fontsize=7)
sc = ax[1].scatter(xy[:, 0] * 1e6, xy[:, 1] * 1e6, c=np.log10(np.clip(P["nominal"], 1e-3, None)), s=12)
ax[1].plot(*(xy[i] * 1e6), "r*", ms=10); ax[1].set_aspect("equal"); fig.colorbar(sc, ax=ax[1], label="log10 nominal")
ax[1].set_title("predicted spatial artifact, stimulating electrode 404")
fig.tight_layout(); fig.savefig(OUT / "pattern.png", dpi=150)
k = {r: int(np.argmin(np.abs(P["distance_m"] - r * 1e-6))) for r in (60, 120, 300, 600)}
print("normalized amplitude (nominal [band]): " + "; ".join(
    f"{r} um {P['nominal'][j]:.3f} [{P['band_lo'][j]:.3f}, {P['band_hi'][j]:.3f}]" for r, j in k.items()))
print(f"wrote {OUT.relative_to(ROOT)}")
