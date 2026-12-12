"""Aim 3 main model from Dec 12, 2026: the axon WITH an axon initial segment.

Replaces the uniform 2 mm axon as the headline Aim 3 model (decision by
Yashwin, Dec 11 evening). The earlier runs are unchanged and still reproduce
(runs/aim3_activation.py, runs/aim3_numerics.py: 126 mV over the pad, 4.1x).

AXON (src/aim3_setup.make_ais_axon). 1 um, 1 mm, 1 um above the chip, sealed
soma end, Mainen-Sejnowski 37 C: hillock 0-5 um Na 8000, AIS 5-45 um
Na 30000, axon Na 8000. Same field, pulse and criterion as before
(production field, MaxOne provisional settings, |Z| 300 kOhm, biphasic
200 us/phase; aim3-criteria-v1 primary: spike reaches 500 um down the axon
within 2 ms of the pulse end; 1.5x block check).

PAD POSITION. Pad centre 26 um from the soma end = under the middle of the
AIS, placed BETWEEN two 2 um compartments, the same alignment the 4.1x run
used (pad between the two middle compartments of the 2 mm axon).

1. Headline thresholds at sideways offsets 0-30 um, AIS axon and the same
   axon without the AIS (plain), solved field and point source.
2. The new "4.1x": full / point threshold ratio over the pad, with the
   compartments refined 2 -> 1 -> 0.5 um (dt 1 us) and the time step refined
   1 -> 0.5 -> 0.25 us (2 um), observed order and GCI as in
   runs/aim3_numerics.py. Also for the plain axon (dx only), to show what
   the AIS itself changes.

    python runs/aim3_ais_main.py          (~30-60 min)
    python runs/aim3_ais_main.py --quick  (testing only)

OUTPUT results/runs/aim3_ais_main/summary.json
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from aim3_setup import (load_criteria, criterion, production_field, unit_current, pulse_end_ms,
                        make_ais_axon, ais_profiles, ais_check_site, AIS_START_UM, AIS_END_UM)
from neuron import thresholds

QUICK = "--quick" in sys.argv
NAME = "aim3_ais_main_quick" if QUICK else "aim3_ais_main"
OUT = ROOT / "results" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True)

S_PAD = 26.0
OFFSETS = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0]
DT0, N0 = 0.001, (250 if QUICK else 500)
NS = [N0, 2 * N0, 4 * N0]
DTS = [DT0, DT0 / 2, DT0 / 4]
ITER = 12 if QUICK else 16
t0 = time.time()

crit = load_criteria()
cv = criterion(crit)
UNTIL = pulse_end_ms() + cv["window_after_pulse_end_ms"]
T_END = UNTIL
F = production_field(quick=QUICK)
print(f"field ready ({time.time()-t0:.0f} s)", flush=True)

_axons = {}


def axon(n, dt, ais):
    key = (n, dt, ais)
    if key not in _axons:
        _axons[key] = make_ais_axon(n, dt, ais_um=(AIS_START_UM, AIS_END_UM) if ais else None)[0]
    return _axons[key]


def thr(n, dt, ais, model, offsets, block_check=False):
    full, point = ais_profiles(F, n, S_PAD, offsets)
    Phi = full if model == "full" else point
    iu = unit_current(F, dt, T_END)
    ax = axon(n, dt, ais)
    site = ais_check_site(n, S_PAD, cv)
    th = thresholds(ax, Phi, iu, T_END, site, amp_max_V=3.0, iterations=ITER,
                    fire_level_mV=cv["level_mV"], fire_until_ms=UNTIL)
    block = None
    if block_check:
        amps = np.where(np.isfinite(th), 1.5 * th, 0.0)
        def Ve(st):
            if st >= len(iu) or (iu[st] == 0 and (st == 0 or iu[st - 1] == 0)):
                return None
            return Phi * 1e3 * (amps * iu[st])[None, :]
        fired = ax.run(T_END, Ve_fn=Ve, n_axons=Phi.shape[1], fire_check=site, fire_level_mV=cv["level_mV"],
                       fire_until_ms=UNTIL)["fired"]
        block = (np.isfinite(th) & ~fired).tolist()
    return th * 1e3, block


def order_gci(c, m, f):
    e21, e32 = f - m, m - c
    if not np.all(np.isfinite([c, m, f])) or e21 == 0 or e32 == 0 or np.sign(e21) != np.sign(e32):
        spread = (np.nanmax([c, m, f]) - np.nanmin([c, m, f])) / abs(f) if np.isfinite(f) else np.nan
        return None, float(spread), False
    p = np.log(abs(e32 / e21)) / np.log(2.0)
    gci = 1.25 * abs(e21 / f) / (2 ** p - 1) if p > 0 else np.nan
    return float(p), float(gci), True


res = {"settings": {"s_pad_um": S_PAD, "offsets_um": OFFSETS, "AIS_um": [AIS_START_UM, AIS_END_UM],
                    "compartments": NS, "dt_ms": DTS, "bisection_iterations": ITER,
                    "criterion": crit["version"] + " primary", "quick": QUICK}}

# 1. headline thresholds (production dx 2 um, dt 1 us)
head = {}
for ais in (True, False):
    for model in ("full", "point"):
        th, block = thr(N0, DT0, ais, model, OFFSETS, block_check=True)
        head[f"{'AIS' if ais else 'plain'} | {model}"] = {"threshold_mV": th.tolist(), "block_at_1p5x": block}
        print(f"  headline {'AIS' if ais else 'plain'} {model}: {np.round(th, 1)} ({time.time()-t0:.0f} s)",
              flush=True)
res["headline"] = head

# 2. refinement of the over-pad ratio
ref = {}
for ais, labels in ((True, ("dx", "dt")), (False, ("dx",))):
    for label in labels:
        runs = [(n, DT0) for n in NS] if label == "dx" else [(N0, d) for d in DTS]
        vals = {}
        for model in ("full", "point"):
            vals[model] = [float(thr(n, dt, ais, model, [0.0])[0][0]) for n, dt in runs]
            p, g, mono = order_gci(*vals[model])
            print(f"  {'AIS' if ais else 'plain'} {label} {model}: {np.round(vals[model], 2)} mV "
                  f"(order {p}, GCI {g:.3g}) ({time.time()-t0:.0f} s)", flush=True)
            ref[f"{'AIS' if ais else 'plain'} | {label} | {model}"] = {"values_mV": vals[model], "observed_order": p,
                                                                       "gci_rel": g, "monotone": mono}
        ratio = [a / b for a, b in zip(vals["full"], vals["point"])]
        ref[f"{'AIS' if ais else 'plain'} | {label} | ratio full/point"] = ratio
        print(f"  {'AIS' if ais else 'plain'} {label} ratio: {np.round(ratio, 2)}", flush=True)
res["refinement_over_pad"] = ref
(OUT / "summary.json").write_text(json.dumps(res, indent=2))
print(f"total {time.time()-t0:.0f} s; wrote {OUT.relative_to(ROOT)}/summary.json")
