"""Item 18 (Dec 5): normalized stimulus-artifact pattern on the Kolber lab's
Axion CytoView MEA 48 well (model in src/kolber.py).

For each stimulating electrode (16; quick: 3) and each candidate ground
(side wall + 8 floor pads; quick: side wall + 1 floor pad), the potentials at
the 15 recording electrodes, divided by their largest. The prediction for
each (stim, recording electrode) is the BAND (min, max) over the candidate
grounds, until the plate schematic gives the real ground.

REQUIRED input KOLBER["ground_positions"] is blank: a run without --quick and
without --draft is REFUSED. --draft writes the band over candidates under a
label containing DRAFT (not taggable). Never compared with Kolber data here.

    python runs/kolber_predict.py --quick | --draft
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from kolber import (KOLBER, SIDE, HEIGHT, PAD, GROUND_CANDIDATES, electrode_xy, solve_well,
                    normalized_pattern)

QUICK = "--quick" in sys.argv
DRAFT = "--draft" in sys.argv


def main():
    if KOLBER["ground_positions"] is None and not (QUICK or DRAFT):
        sys.exit("REFUSED: KOLBER['ground_positions'] is a required blank (from the plate schematic). "
                 "Use --quick or --draft for the band over candidate grounds (not taggable).")
    name = "kolber_quick" if QUICK else ("kolber_DRAFT" if KOLBER["ground_positions"] is None else "kolber")
    out = ROOT / "results" / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    E = electrode_xy()
    stims = [0, 1, 5] if QUICK else list(range(16))
    cands = ["side wall", "floor pad +x"] if QUICK else list(GROUND_CANDIDATES)
    res = []
    for s in stims:
        pats, Rs = {}, {}
        for g in cands:
            phi, R = solve_well(s, g, quick=QUICK)
            rec, v = normalized_pattern(phi, s)
            pats[g], Rs[g] = v, R
            print(f"stim {s:2d}, {g:13s}: R {R/1e3:6.2f} kOhm, nearest {v.max():.3f}, farthest "
                  f"{v[np.argmax(np.hypot(*(E[rec] - E[s]).T))]:.3f}  ({time.time()-t0:.0f} s)", flush=True)
        P = np.array([pats[g] for g in cands])
        d = np.hypot(*(E[rec] - E[s]).T)
        res.append({"stim": int(s), "stim_xy_um": (E[s] * 1e6).tolist(), "recording": rec.tolist(),
                    "distance_um": (d * 1e6).tolist(), "band_lo": P.min(0).tolist(), "band_hi": P.max(0).tolist(),
                    "by_ground": {g: pats[g].tolist() for g in cands},
                    "R_stim_to_ground_ohm_per_sigma1.5": Rs})
    summ = {"plate": KOLBER, "model": {"well_side_m": SIDE, "fluid_height_m": HEIGHT, "pad_side_m": PAD,
                                       "note": "round well as an equal-area square; insulating walls, floor and "
                                               "surface; recording pads draw no current"},
            "ground_candidates": {k: (None if v is None else [v[0], v[1]]) for k, v in GROUND_CANDIDATES.items()},
            "provisional": KOLBER["ground_positions"] is None,
            "taggable": KOLBER["ground_positions"] is not None and not QUICK,
            "results": res, "quick": QUICK, "runtime_s": time.time() - t0}
    (out / "kolber_pattern.json").write_text(json.dumps(summ, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for r in res:
            o = np.argsort(r["distance_um"])
            ax.fill_between(np.array(r["distance_um"])[o], np.array(r["band_lo"])[o], np.array(r["band_hi"])[o],
                            alpha=0.3, label=f"stim {r['stim']}")
        ax.set_xlabel("distance from stimulating electrode (um)"); ax.set_ylabel("artifact / largest of 15")
        ax.set_title("Kolber CytoView MEA 48: band over candidate grounds"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "kolber_band.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)
    print(f"wrote {out.relative_to(ROOT)} ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
