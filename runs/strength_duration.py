"""Item 7 (Dec 5): strength-duration curve of the Aim 3 mammalian axon.

Axon: the Aim 3 production axon (src/aim3_setup.py): straight, unmyelinated,
1 um, 2 mm, Mainen-Sejnowski channels at 37 C, Na 8000 pS/um^2, 1 um above
the MaxOne pad, sideways offsets 0 (over the pad), 10 and 20 um. Field: the
solved provisional MaxOne field (top-plate return).

Stimulus: a MONOPHASIC CATHODIC RECTANGULAR CURRENT pulse from an ideal
current source, starting at 0.1 ms. This is the classical strength-duration
protocol, so the interface circuit is left out on purpose. The voltage-mode
biphasic thresholds stay in the Aim 3 runs. Pulse widths: 10 log-spaced from
20 to 1000 us.

Criterion: aim3-criteria-v1 primary (notes/aim3_criteria.json): 0 mV at the
compartments 500 um either side of the pad, within 2 ms after the pulse ends.
Search: bisection, 14 halvings, starting from a bracket doubled until the
axon fires. Numerics: dt 1 us, 2 um compartments (the Aim 3 production
values).

Weiss fit (Weiss 1901): I_th = I_rh (1 + chronaxie / PW), equivalently the
threshold charge Q = I_th PW = I_rh (PW + chronaxie), a straight line in PW.
The fit is least squares on 1/PW with relative weights (each threshold
weighted 1/I_th), so every pulse width counts equally. The direct
definition is also reported: rheobase taken as the 1000 us threshold
(Lapicque), and chronaxie as the PW at which I_th = 2 x that, interpolated
in log-log.

Published comparison: Ranck 1975 (Brain Research 98:417-440, "Which elements
are excited in electrical stimulation of mammalian central nervous system: a
review") gives chronaxies of about 50-100 us for CNS myelinated fibres and
says there are no current-duration data for central fine or unmyelinated
fibres. Cell bodies and dendrites are reported in the ms range. The model
axon is unmyelinated, so the comparison is a plausibility bracket, not a
test.

    python runs/strength_duration.py            (~5-15 min)
    python runs/strength_duration.py --quick    (coarse field, 250 compartments, 5 widths)
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from aim3_setup import (production_field, profiles, make_axon, load_criteria, criterion, check_sites,
                        T_PULSE_MS, OFFSETS_UM, Z0, LENGTH, GNA)
from neuron import thresholds
from maxone import um

QUICK = "--quick" in sys.argv
NAME = "strength_duration_quick" if QUICK else "strength_duration"
OUT = ROOT / "results" / "runs" / NAME
FIG = ROOT / "figures" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

PW_US = np.geomspace(20, 1000, 5 if QUICK else 10)
DT_MS = 0.002 if QUICK else 0.001
N_COMP = 250 if QUICK else 1000
ITER = 10 if QUICK else 14
PUBLISHED = {"source": "Ranck JB Jr. (1975) Brain Res 98:417-440, doi 10.1016/0006-8993(75)90364-9",
             "myelinated_CNS_chronaxie_us": [50, 100],
             "unmyelinated": "no current-duration data for central fine or unmyelinated fibres (Ranck 1975)",
             "cell_bodies_dendrites": "ms range (intracellular data; not directly comparable)"}


def weiss_fit(pw_s, ith):
    """I = a + b / PW with relative weights; returns rheobase a, chronaxie b/a, R^2."""
    pw_s, ith = np.asarray(pw_s, float), np.asarray(ith, float)
    w = 1 / ith
    A = np.column_stack([np.ones_like(pw_s), 1 / pw_s]) * w[:, None]
    (a, b), *_ = np.linalg.lstsq(A, ith * w, rcond=None)
    pred = a + b / pw_s
    r2 = 1 - np.sum(((ith - pred) / ith) ** 2) / np.sum(((ith - np.mean(ith)) / ith) ** 2)
    return float(a), float(b / a), float(r2)


def lapicque(pw_s, ith):
    """Rheobase = threshold at the longest PW; chronaxie = PW where I = 2 x rheobase (log-log interp)."""
    rh = float(ith[-1])
    lp, li = np.log(pw_s), np.log(ith)
    target = np.log(2 * rh)
    if not (li.min() <= target <= li.max()):
        return rh, None
    k = np.flatnonzero((li[:-1] >= target) & (li[1:] <= target))[0]
    f = (target - li[k]) / (li[k + 1] - li[k])
    return rh, float(np.exp(lp[k] + f * (lp[k + 1] - lp[k])))


def run(F=None):
    t0 = time.time()
    crit = load_criteria(); cv = criterion(crit)
    F = F or production_field(quick=QUICK)
    Phi, _ = profiles(F, N_COMP)                      # V per A along each axon
    axon = make_axon(N_COMP, DT_MS)
    sites = check_sites(N_COMP, cv)
    rows = []
    for pw in PW_US:
        until = T_PULSE_MS + pw * 1e-3 + cv["window_after_pulse_end_ms"]
        steps = int(np.ceil(until / DT_MS)) + 1
        t = (np.arange(steps) + 0.5) * DT_MS
        iu = -((t >= T_PULSE_MS) & (t < T_PULSE_MS + pw * 1e-3)).astype(float)   # cathodic, 1 A per unit
        amp = 1e-6
        th = np.full(Phi.shape[1], np.nan)
        while np.isnan(th).any() and amp < 1e-2:
            got = thresholds(axon, Phi, iu, steps * DT_MS, sites, amp_max_V=amp, iterations=ITER,
                             fire_level_mV=cv["level_mV"], fire_until_ms=until)
            th = np.where(np.isnan(th), got, th)
            amp *= 2
        rows.append({"pw_us": float(pw), "threshold_uA": (th * 1e6).tolist()})
        print(f"  PW {pw:7.1f} us: " + ", ".join(f"{o:.0f} um {v*1e6:8.3f} uA" for o, v in zip(OFFSETS_UM, th)),
              flush=True)
    pw_s = PW_US * 1e-6
    fits = {}
    for j, off in enumerate(OFFSETS_UM):
        ith = np.array([r["threshold_uA"][j] for r in rows]) * 1e-6
        if np.isnan(ith).any():
            fits[str(off)] = None; continue
        rh, ch, r2 = weiss_fit(pw_s, ith)
        rl, cl = lapicque(pw_s, ith)
        fits[str(off)] = {"weiss_rheobase_uA": rh * 1e6, "weiss_chronaxie_us": ch * 1e6, "weiss_R2_relative": r2,
                          "lapicque_rheobase_uA": rl * 1e6,
                          "lapicque_chronaxie_us": None if cl is None else cl * 1e6,
                          "charge_at_20us_nC": float(ith[0] * pw_s[0] * 1e9),
                          "within_myelinated_CNS_range_50_100us": bool(50 <= ch * 1e6 <= 100)}
        print(f"  offset {off:4.0f} um: Weiss rheobase {rh*1e6:.3f} uA, chronaxie {ch*1e6:.1f} us (R2 {r2:.4f}); "
              f"Lapicque chronaxie {cl*1e6 if cl else float('nan'):.1f} us", flush=True)
    out = {"axon": {"model": "Mainen-Sejnowski 37 C", "gna_pS_um2": GNA, "diameter_um": 1.0,
                    "length_mm": LENGTH * 1e3, "height_um": Z0 / um, "offsets_um": OFFSETS_UM,
                    "compartments": N_COMP, "dt_ms": DT_MS},
           "stimulus": "monophasic cathodic rectangular current, ideal current source, onset 0.1 ms",
           "field": "solved provisional MaxOne field (top-plate return)" + (" -- QUICK grid" if QUICK else ""),
           "criterion": crit["version"] + " primary", "bisection_halvings": ITER,
           "rows": rows, "fits": fits, "published": PUBLISHED, "runtime_s": time.time() - t0}
    (OUT / "strength_duration.json").write_text(json.dumps(out, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
        pwf = np.geomspace(PW_US[0], PW_US[-1], 200)
        for j, off in enumerate(OFFSETS_UM):
            th = [r["threshold_uA"][j] for r in rows]
            l, = ax.loglog(PW_US, th, "o", label=f"offset {off:.0f} um")
            f = fits[str(off)]
            if f:
                ax.loglog(pwf, f["weiss_rheobase_uA"] * (1 + f["weiss_chronaxie_us"] / pwf), "-", color=l.get_color(),
                          lw=1, label=f"Weiss: chronaxie {f['weiss_chronaxie_us']:.0f} us")
        ax.axvspan(50, 100, color="0.9", lw=0, label="CNS myelinated chronaxie (Ranck 1975)")
        ax.set_xlabel("pulse width (us)"); ax.set_ylabel("threshold current (uA)")
        ax.set_title("Strength-duration, MS axon 37 C, 1 um above the pad" + (" (QUICK)" if QUICK else ""), fontsize=9)
        ax.legend(fontsize=7, frameon=False); ax.grid(True, which="both", color="0.93", lw=0.5)
        fig.savefig(FIG / "strength_duration.png", dpi=180); plt.close(fig)
    except Exception as e:                       # figure is optional
        print("figure skipped:", e)
    print(f"wrote {OUT.relative_to(ROOT)}/strength_duration.json ({time.time()-t0:.0f} s)")
    return out


if __name__ == "__main__":
    run()
