"""Item 10 (Dec 5, P4): peak activating function vs height, for three source
models, to explain the ~4.1x dose error over the pad.

The dose error is the full-field threshold divided by the point-source
threshold. The research plan puts it at about 4.1x over the pad once
converged (3.7x at 2 um compartments; results/runs/aim3).

Sources, all normalised as G = phi sigma / I on an insulating plane with the
return at infinity:
  point source        G = 1 / (2 pi r)                    (closed form)
  uniform-current disk  src/phantom.uniform_disk_half_space (exact angular integral)
  Newman disk (equipotential)  src/phantom.disk_half_space  (closed form)
  solved MaxOne field  the provisional solved field (rectangular 8.75 x 12 um
                       pad, top-plate return), for reference
Disk radius: the radius of a disk with the pad's area,
a = sqrt(8.75 x 12 / pi) = 5.78 um.

Activating function along a straight line at height h through the pad centre:
f(x) = -d2G/dx2, the depolarising sign for a cathodic current. Peak = max over
x. For the point source the peak is at x = 0 and equals 1 / (2 pi h^3),
which is the test of the numerics here.

Attribution (the result may go either way): if the activating function alone set the threshold, the dose
error would be peak_point / peak_model at the same height. The REMAINDER,
4.1 / (peak_point / peak_solved), is the part the peak AF does not explain.
That part is attributed to membrane charging and spatial integration along
the axon. Item 9 (runs/af_map.py) measures the size of that effect directly:
how far the AF rule misses the cable model as height and pulse width change.
Its numbers are quoted next to the remainder when results/runs/af_map exists.

    python runs/af_peak_height.py [--quick]
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phantom import disk_half_space, uniform_disk_half_space
from maxone import CHIPS, PROVISIONAL, um

QUICK = "--quick" in sys.argv
NAME = "af_peak_height_quick" if QUICK else "af_peak_height"
OUT = ROOT / "results" / "runs" / NAME
FIG = ROOT / "figures" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

PAD = CHIPS[PROVISIONAL["chip"]]
A_DISK = float(np.sqrt(PAD["pad_x"] * PAD["pad_y"] / np.pi))
H = np.unique(np.append(np.geomspace(0.5, 50, 9 if QUICK else 25), 1.0)) * um
DOSE_ERROR = 4.1                           # research plan (converged), solved / point
DOSE_ERROR_2UM = 3.7


def G_point(x, h):
    return 1 / (2 * np.pi * np.sqrt(x ** 2 + h ** 2))


def G_newman(x, h, a=A_DISK):
    return disk_half_space(np.abs(x), h, a)


def G_uniform(x, h, a=A_DISK):
    return np.array([uniform_disk_half_space(abs(float(xx)), h, a) for xx in np.atleast_1d(x)])


def af_peak(G, h, a=A_DISK, n=61 if QUICK else 241):
    """max over x of -d2G/dx2 on a line at height h (5-point stencil)."""
    s = min(h, a) / 20
    xs = np.linspace(0, 2 * a + 4 * h, n)
    pts = np.concatenate([xs + k * s for k in (-2, -1, 0, 1, 2)])
    g = np.asarray(G(pts, h), float).reshape(5, -1)
    d2 = (-g[0] + 16 * g[1] - 30 * g[2] + 16 * g[3] - g[4]) / (12 * s ** 2)
    i = int(np.argmax(-d2))
    return float(-d2[i]), float(xs[i])


def solved_peaks(heights):
    """Peak -d2G/dx2 of the solved field along the axon direction (x), through the pad centre."""
    from aim3_setup import production_field
    F = production_field(quick=QUICK)
    out = []
    for h in heights:
        if h > 70 * um:
            out.append((None, None)); continue
        s = min(h, A_DISK) / 10
        xs = np.linspace(0, 2 * A_DISK + 4 * h, 121)
        pts = np.concatenate([xs + k * s for k in (-2, -1, 0, 1, 2)])
        P = np.column_stack([F["sx"] + pts, np.full_like(pts, F["sy"]), np.full_like(pts, h)])
        g = F["field"](P).reshape(5, -1) * F["sigma"]
        d2 = (-g[0] + 16 * g[1] - 30 * g[2] + 16 * g[3] - g[4]) / (12 * s ** 2)
        i = int(np.argmax(-d2))
        out.append((float(-d2[i]), float(xs[i])))
    return out


def run(with_solved=True):
    t0 = time.time()
    res = {"point": [af_peak(G_point, h) for h in H],
           "uniform disk": [af_peak(G_uniform, h) for h in H],
           "Newman disk": [af_peak(G_newman, h) for h in H]}
    closed = 1 / (2 * np.pi * H ** 3)
    err = float(np.max(np.abs(np.array([p for p, _ in res["point"]]) / closed - 1)))
    if with_solved:
        res["solved MaxOne"] = solved_peaks(H)
    i1 = int(np.argmin(np.abs(H - 1 * um)))
    ratios = {m: (res["point"][i1][0] / v[i1][0] if v[i1][0] else None) for m, v in res.items() if m != "point"}
    rem = {m: (DOSE_ERROR / r if r else None) for m, r in ratios.items()}
    af9 = ROOT / "results" / "runs" / ("af_map_quick" if QUICK else "af_map") / "af_map.json"
    item9 = None
    if af9.exists():
        d = json.loads(af9.read_text())
        item9 = {"file": str(af9.relative_to(ROOT)), "variant_a": d["summary"]["a"], "variant_b": d["summary"]["b"]}
    print(f"point-source numerics vs closed form 1/(2 pi h^3): max rel error {err:.1e}")
    print(f"at h = {H[i1]/um:.2f} um: peak AF ratio point / model: "
          + ", ".join(f"{m} {r:.2f}" for m, r in ratios.items() if r))
    print(f"remainder of the {DOSE_ERROR}x dose error not explained by the peak AF: "
          + ", ".join(f"{m} {v:.2f}x" for m, v in rem.items() if v))
    if item9:
        print(f"item 9: AF rule / cable model ranges {item9['variant_a']['ratio_min']:.2f}-"
              f"{item9['variant_a']['ratio_max']:.2f} (one calibration)")
    out = {"disk_radius_um": A_DISK / um, "disk_radius_basis": "area of the MaxOne pad 8.75 x 12 um",
           "heights_um": (H / um).tolist(),
           "peak_af_per_m3": {m: [p for p, _ in v] for m, v in res.items()},
           "peak_location_um": {m: [None if x is None else x / um for _, x in v] for m, v in res.items()},
           "point_closed_form_max_rel_error": err, "height_for_ratio_um": float(H[i1] / um),
           "peak_ratio_point_over_model_at_1um": ratios,
           "dose_error": {"value": DOSE_ERROR, "at_2um_compartments": DOSE_ERROR_2UM,
                          "source": "research plan (converged); results/runs/aim3"},
           "remainder_not_explained_by_peak_af": rem,
           "attribution": "remainder = dose error / peak-AF ratio, attributed to membrane charging and spatial "
                          "integration along the axon (the AF rule ignores both). remainder < 1 means the peak AF "
                          "OVERSTATES the dose error: the point source's tall, narrow AF peak (width ~h) is "
                          "averaged by the cable over its length constant, so the cable needs far less extra "
                          "current than the peak ratio suggests; item 9 quantifies how far the AF rule misses",
           "item9_af_map": item9, "runtime_s": time.time() - t0}
    (OUT / "af_peak_height.json").write_text(json.dumps(out, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
        for m, v in res.items():
            y = [np.nan if p is None else p for p, _ in v]
            ax.loglog(H / um, y, "-o" if m != "point" else "-", ms=3, label=m)
        ax.loglog(H / um, closed, "k:", lw=1, label="1/(2 pi h^3)")
        ax.axvline(1, color="0.7", lw=0.8)
        ax.set_xlabel("height above the chip (um)"); ax.set_ylabel("peak activating function, sigma/I units (1/m^3)")
        ax.legend(fontsize=7, frameon=False); ax.grid(True, which="both", color="0.93", lw=0.5)
        ax.set_title("P4: peak activating function vs height" + (" (QUICK)" if QUICK else ""), fontsize=9)
        fig.savefig(FIG / "af_peak_height.png", dpi=180); plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print(f"wrote {OUT.relative_to(ROOT)}/af_peak_height.json ({time.time()-t0:.0f} s)")
    return out


if __name__ == "__main__":
    run()
