"""Item 9 (Dec 5): how well does the ACTIVATING FUNCTION alone predict the
Aim 3 thresholds? Plan step 16d.

This study is kept SEPARATE from the 4.1x (solved field / point source)
result. It does not change that number. It asks a different question: given the
solved field, can the activating-function rule replace the cable model?

Axons: the Aim 3 production axon (src/aim3_setup.py: 1 um unmyelinated, 2 mm,
Mainen-Sejnowski 37 C, Na 8000 pS/um^2), parallel to the pad's 8.75 um side,
at heights 1, 2, 5, 10, 15 um and sideways offsets 0, 5, 10, 20 um. Pulse:
the Aim 3 biphasic voltage pulse (positive phase first) through the
interface circuit (|Z| 300 kOhm), phase widths 50, 100, 200, 400 us.

FULL threshold: the cable model with aim3-criteria-v1 (primary), the same
search as Aim 3.

ACTIVATING-FUNCTION rule (Rattay 1989): f(x, t) = d2Ve/dx2 along the axon,
with Ve = field per ampere x the pulse current. The drive of a pulse of
amplitude A is A * D, where D = max over x and t of [f_unit(x) i_unit(t)]
(the largest depolarizing value). The rule says an axon fires when A * D
reaches a fixed constant K, so the predicted threshold is K / D.
  (a) ONE calibration: K from the full threshold over the pad, 1 um high,
      200 us. That point is excluded from the map, since it fits exactly by
      construction.
  (b) recalibrated at EACH phase width: K(PW) from the over-the-pad, 1 um
      point at that width. Each calibration point is excluded.
Ratio = AF threshold / full threshold. A ratio within +-20% (shaded) counts
as "AF alone is adequate". Variant (a) also measures the effect of pulse
duration: the AF rule ignores membrane charging, which item 10 uses to
attribute the part of the 4.1x not explained by the peak AF.

    python runs/af_map.py           (~15-30 min)
    python runs/af_map.py --quick   (coarse field, 250 compartments, 2 widths)
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from aim3_setup import (production_field, profiles, make_axon, load_criteria, criterion, unit_current,
                        threshold_search, pulse_end_ms, LENGTH)
from maxone import um

QUICK = "--quick" in sys.argv
NAME = "af_map_quick" if QUICK else "af_map"
OUT = ROOT / "results" / "runs" / NAME
FIG = ROOT / "figures" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

HEIGHTS_UM = [1.0, 5.0, 15.0] if QUICK else [1.0, 2.0, 5.0, 10.0, 15.0]
OFFSETS = [0.0, 10.0] if QUICK else [0.0, 5.0, 10.0, 20.0]
PW_US = [100.0, 200.0] if QUICK else [50.0, 100.0, 200.0, 400.0]
REF = (1.0, 0.0, 200.0)                       # height, offset, PW of calibration (a)
N_COMP = 250 if QUICK else 1000
DT = 0.002 if QUICK else 0.001
BAND = 0.20


def af_drive(Phi, iu, dx_m):
    """D = max over x (interior) and t of f_unit(x) * i_unit(t), per axon column.
    f in V/m^2 per A; i in A per V of pulse amplitude -> D in V/m^2 per V."""
    f = (Phi[:-2] - 2 * Phi[1:-1] + Phi[2:]) / dx_m ** 2          # (n-2, n_axons)
    hi, lo = iu.max(), iu.min()
    return np.maximum(f.max(0) * hi, f.min(0) * lo)                 # largest depolarizing product


def run(F=None):
    t0 = time.time()
    crit = load_criteria(); cv = criterion(crit)
    F = F or production_field(quick=QUICK)
    combos = [(h, o) for h in HEIGHTS_UM for o in OFFSETS]
    Phi = np.column_stack([profiles(F, N_COMP, offsets_um=[o], z0=h * um)[0][:, 0] for h, o in combos])
    dx = LENGTH / N_COMP
    axon = make_axon(N_COMP, DT)
    rows = []
    for pw in PW_US:
        t_end = pulse_end_ms(pw * 1e-6) + cv["window_after_pulse_end_ms"]
        iu = unit_current(F, DT, t_end, phase_s=pw * 1e-6)
        th, block = threshold_search(axon, Phi, iu, DT, cv, crit, phase_s=pw * 1e-6)
        D = af_drive(Phi, iu, dx)
        for (h, o), t_, b_, d_ in zip(combos, th, block, D):
            rows.append({"height_um": h, "offset_um": o, "pw_us": pw, "full_threshold_V": float(t_),
                         "block_flag": bool(b_), "af_drive_per_V": float(d_)})
        print(f"  PW {pw:5.0f} us: {np.isfinite(th).sum()}/{len(th)} axons activated below 3 V "
              f"({time.time()-t0:.0f} s)", flush=True)
    key = lambda r: (r["height_um"], r["offset_um"], r["pw_us"])
    by = {key(r): r for r in rows}
    ref = by[REF]
    K_a = ref["full_threshold_V"] * ref["af_drive_per_V"]
    K_b = {pw: by[(REF[0], REF[1], pw)]["full_threshold_V"] * by[(REF[0], REF[1], pw)]["af_drive_per_V"]
           for pw in PW_US}
    for r in rows:
        for var, K, is_cal in (("a", K_a, key(r) == REF),
                               ("b", K_b[r["pw_us"]], (r["height_um"], r["offset_um"]) == REF[:2])):
            pred = K / r["af_drive_per_V"] if r["af_drive_per_V"] > 0 else np.inf
            ok = np.isfinite(r["full_threshold_V"]) and np.isfinite(pred)
            r[f"af_threshold_{var}_V"] = float(pred)
            r[f"ratio_{var}"] = float(pred / r["full_threshold_V"]) if ok else None
            r[f"calibration_point_{var}"] = bool(is_cal)
    summ = {}
    for var in ("a", "b"):
        rs = [r[f"ratio_{var}"] for r in rows if r[f"ratio_{var}"] is not None and not r[f"calibration_point_{var}"]]
        inside = [abs(x - 1) <= BAND for x in rs]
        summ[var] = {"n_points": len(rs), "within_20pct": int(sum(inside)),
                     "fraction_within_20pct": float(np.mean(inside)) if rs else None,
                     "ratio_min": float(min(rs)) if rs else None, "ratio_max": float(max(rs)) if rs else None,
                     "by_pw_median_ratio": {str(pw): float(np.median([r[f"ratio_{var}"] for r in rows
                                                                      if r["pw_us"] == pw and r[f"ratio_{var}"] is not None
                                                                      and not r[f"calibration_point_{var}"]] or [np.nan]))
                                            for pw in PW_US}}
        print(f"  variant ({var}): {summ[var]['within_20pct']}/{summ[var]['n_points']} points within +-20%; "
              f"ratio {summ[var]['ratio_min']:.2f}-{summ[var]['ratio_max']:.2f}; median by PW "
              + ", ".join(f"{k} us {v:.2f}" for k, v in summ[var]["by_pw_median_ratio"].items()), flush=True)
    out = {"question": "can the activating function alone predict the cable-model threshold? (plan 16d)",
           "separate_from": "the 4.1x solved/point dose ratio (results/runs/aim3*); not changed here",
           "criterion": crit["version"] + " primary", "heights_um": HEIGHTS_UM, "offsets_um": OFFSETS,
           "pulse_widths_us": PW_US, "calibration_a": {"height_um": REF[0], "offset_um": REF[1], "pw_us": REF[2],
                                                      "K": K_a},
           "calibration_b": {str(k): v for k, v in K_b.items()}, "band": BAND, "compartments": N_COMP, "dt_ms": DT,
           "rule": "threshold = K / max_x,t [d2Ve/dx2 per A x i(t) per V]", "rows": rows, "summary": summ,
           "quick": QUICK, "runtime_s": time.time() - t0}
    (OUT / "af_map.json").write_text(json.dumps(out, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
        for ax, var in zip(axs, ("a", "b")):
            ax.axhspan(1 - BAND, 1 + BAND, color="0.9", lw=0, label="+-20%")
            for j, pw in enumerate(PW_US):
                for k, o in enumerate(OFFSETS):
                    pts = [(r["height_um"], r[f"ratio_{var}"]) for r in rows if r["pw_us"] == pw and r["offset_um"] == o
                           and r[f"ratio_{var}"] is not None and not r[f"calibration_point_{var}"]]
                    if pts:
                        x, y = zip(*pts)
                        ax.plot(x, y, marker="osd^"[k % 4], color=f"C{j}", lw=1, ms=4,
                                label=f"{pw:.0f} us, offset {o:.0f} um" if var == "a" else None)
            ax.axhline(1, color="0.5", lw=0.8); ax.set_xscale("log"); ax.set_xlabel("height above the chip (um)")
            ax.set_title("(a) one calibration (1 um, over the pad, 200 us)" if var == "a"
                         else "(b) recalibrated at each phase width", fontsize=9)
            ax.grid(True, color="0.93", lw=0.5)
        axs[0].set_ylabel("AF-rule threshold / cable-model threshold"); axs[0].legend(fontsize=6, frameon=False, ncol=2)
        fig.suptitle("Activating-function rule vs cable model" + (" (QUICK)" if QUICK else ""), fontsize=10)
        fig.savefig(FIG / "af_ratio.png", dpi=180); plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print(f"wrote {OUT.relative_to(ROOT)}/af_map.json ({time.time()-t0:.0f} s)")
    return out


if __name__ == "__main__":
    run()
