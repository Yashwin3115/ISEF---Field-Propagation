"""NV idea 1 (Dec 5), SIMULATED: can a magnetic camera under the chip locate
the stimulation return? Writes results/runs/nv_camera/nv_camera.json.
Answer: no (see src/nv_camera.py); this run documents the numerical check."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from nv_camera import return_visibility, source_feed_field
from nv_uses import ETA

I = 9.33e-6
PTS = np.array([[20e-6, 0, -10e-6], [200e-6, 0, -10e-6], [1e-3, 0, -10e-6], [0, 300e-6, -10e-6]])
QS = [[0, 0, 2e-3], [3e-3, 0, 1e-3], [1e-3, 2e-3, 0.3e-3]]
GRIDS = ((24, 20, 40), (48, 40, 80), (96, 60, 120))


def main(quick=False):
    grids = GRIDS[:2] if quick else GRIDS
    rows = [{"return_xyz_mm": [1e3 * v for v in q], "max_rel_q_dependent_field_by_grid": return_visibility(q, I, PTS, grids)}
            for q in (QS[:1] if quick else QS)]
    src = np.linalg.norm(source_feed_field(I, PTS), axis=1)
    out = {"label": "SIMULATED", "current_A": I, "pixels_m": PTS.tolist(), "B_pad_feed_nT": (src * 1e9).tolist(),
           "grids": [list(g) for g in grids], "rows": rows, "eta_T_per_rtHz": ETA,
           "conclusion": "B under the insulating chip is mu0 I / (2 pi rho) for every return position; the "
                         "return-dependent part falls toward 0 with quadrature refinement. A camera under the chip "
                         "cannot locate the return; it sees only wires (a non-vertical lead would show up as a wire)."}
    d = os.path.join(os.path.dirname(__file__), "..", "results", "runs", "nv_camera" + ("_quick" if quick else ""))
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "nv_camera.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main("--quick" in sys.argv)
    for r in o["rows"]:
        print(r["return_xyz_mm"], ["%.4f%%" % (100 * v) for v in r["max_rel_q_dependent_field_by_grid"]])
