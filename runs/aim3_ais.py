"""Aim 3 add-on (Dec 12): the axon initial segment (AIS).

QUESTION. The 4.1x result (solved disk field vs point-source formula) used a
plain, uniform axon (Na 8000 pS/um^2 everywhere). Real neurons usually fire
first at the AIS, a short segment next to the soma with many more sodium
channels. How does the threshold change with the distance from the
stimulating pad to the AIS, and does the AIS change the 4.1x ratio?

AXON. Straight, unmyelinated, 1 um diameter, 1 mm long, 1 um above the chip,
starting at a sealed soma end (same build as runs/aim3_maps.py; no soma
compartment). Mainen-Sejnowski 37 C channels (src/neuron.py).
  uniform     Na 8000 everywhere (the membrane behind the 4.1x result)
  AIS base    AIS 5-45 um from the soma end at Na 30000, rest Na 8000
              (40 um long; Na 30000 = Mainen & Sejnowski 1996 AIS density,
              the same as runs/aim3_maps.py)
  AIS short   AIS 5-25 um (20 um long)
  AIS distal  AIS 30-70 um (40 um long, 30 um from the soma: the retinal
              ganglion cell sodium-channel band of Jeng et al. 2011)
Literature: Grubb & Burrone 2010 (Nature 465:1070), cultured hippocampal
neurons, AIS ends ~34 um from the soma; Jeng, Tang, Molnar, Desai & Fried 2011
(J Neural Eng 8:036022), band 40 um long, proximal edge 30 um from the soma,
the lowest-threshold site for electric stimulation; Mainen, Joerges,
Huguenard & Sejnowski 1995 (Neuron 15:1427) / Mainen & Sejnowski 1996
(Nature 382:363, ModelDB 2488) for the densities.

STIMULUS AND CRITERION. Production field (src/aim3_setup.py: MaxOne
provisional settings, top-plate return, |Z| 300 kOhm, biphasic 200 us/phase
from 0.1 ms). The pad centre sits at position s along the axon (s = 0 is the
soma end) and at sideways offsets 0, 10, 20 um. Threshold = lowest amplitude
that fires under the v1 primary criterion (notes/aim3_criteria.json): 0 mV
reached 500 um down the axon from the compartment nearest the pad, within
2 ms of the pulse end; 1.5x threshold block check. Each threshold with the
solved field and with the point source I / (2 pi sigma r).

POINT-SOURCE CAVEAT. With the pad right under the axon (offset 0, 1 um up),
the point formula is nearly singular, so its threshold jumps (19-34 mV, and
a few outliers) with how the 2 um compartments line up with the pad. The
full/point ratios at offset 0 in summary.json are therefore NOT a new
version of the 4.1x number (that one is dx-converged, runs/aim3_numerics.py);
compare AIS and uniform at the same position instead. At 10 and 20 um
sideways the point values are smooth.

INITIATION SITE. At 1.05x the solved-field threshold, the compartment where
the membrane first crosses 0 mV.

Old results are untouched: this script only reads the shared set-up and
writes results/runs/aim3_ais/ and figures/runs/aim3_ais/.

    python runs/aim3_ais.py           (~10-20 min)
    python runs/aim3_ais.py --quick   (coarse grid; testing only)
"""
import sys
import json
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from aim3_setup import load_criteria, criterion, production_field, unit_current, pulse_end_ms, Z0, RA, D_AXON_CM
from neuron import Axon, MainenMembrane, SegmentedMembrane, settle, straight_axon_points, thresholds
from maxone import um, mm

QUICK = "--quick" in sys.argv
NAME = "aim3_ais_quick" if QUICK else "aim3_ais"
OUT = ROOT / "results" / "runs" / NAME
FIG = ROOT / "figures" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

DT = 0.001
L_AX, N_AX = 1 * mm, 500                       # 2 um compartments
DX = L_AX / N_AX
NA_AXON, NA_AIS = 8000.0, 30000.0
VARIANTS = {"uniform": None, "AIS base (5-45 um)": (5, 45),
            "AIS short (5-25 um)": (5, 25), "AIS distal (30-70 um)": (30, 70)}
S_PAD_UM = ([-20, 0, 25, 50, 100, 200] if QUICK else
            [-40, -20, -10, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 150, 200, 300])
OFFSETS_UM = [0.0, 10.0, 20.0]
t0 = time.perf_counter()

PLOT_ONLY = "--plot" in sys.argv      # redraw the figure from an existing summary.json
crit = load_criteria()
cv = criterion(crit)
search = crit["threshold_search"]
UNTIL = pulse_end_ms() + cv["window_after_pulse_end_ms"]
T_END = UNTIL
CHECK_STEPS = int(round(cv["check_distance_um"] * um / DX))

if PLOT_ONLY:
    results = json.loads((OUT / "summary.json").read_text())
    VARIANTS = {k: (tuple(v) if v else None) for k, v in results["settings"]["variants_um_from_soma"].items()}
F = None if PLOT_ONLY else production_field(quick=QUICK)
if not PLOT_ONLY:
    sx, sy, sigma = F["sx"], F["sy"], F["sigma"]
    iu = unit_current(F, DT, T_END)
    print(f"field ready: {F['unknowns']:,} unknowns ({time.perf_counter()-t0:.0f} s)", flush=True)

    s_mid = (np.arange(N_AX) + 0.5) * DX


    def build(variant):
        seg = VARIANTS[variant]
        if seg is None:
            ax = Axon(n=N_AX, dx_cm=DX * 100, d_cm=D_AXON_CM, Ra_ohm_cm=RA, dt_ms=DT,
                      membrane=MainenMembrane(NA_AXON))
            return ax, 0.0
        g = np.full(N_AX, NA_AXON)
        g[(s_mid >= seg[0] * um) & (s_mid < seg[1] * um)] = NA_AIS
        ax = Axon(n=N_AX, dx_cm=DX * 100, d_cm=D_AXON_CM, Ra_ohm_cm=RA, dt_ms=DT, membrane=SegmentedMembrane(g))
        return ax, settle(ax, 20.0)


    def axon_points(s_pad_um, y_um):
        """Axon along +x; soma end placed so the pad centre is s_pad along it, y sideways."""
        start = np.array([sx - s_pad_um * um, sy + y_um * um, Z0])
        return straight_axon_points(start, np.array([1.0, 0.0]), L_AX, N_AX, start=True)[0]


    def point_field(pts):
        rr = np.sqrt((pts[:, 0] - sx) ** 2 + (pts[:, 1] - sy) ** 2 + pts[:, 2] ** 2)
        return 1 / (2 * np.pi * sigma * rr)


    def site(s_pad_um):
        near = int(np.clip(np.floor(s_pad_um * um / DX), 0, N_AX - 1))
        return [near + CHECK_STEPS]


    def run_amp(ax, Phi, amps, record=None, sites=None):
        def Ve(st):
            if st >= len(iu) or (iu[st] == 0 and (st == 0 or iu[st - 1] == 0)):
                return None
            return Phi * 1e3 * (amps * iu[st])[None, :]
        return ax.run(T_END, Ve_fn=Ve, n_axons=Phi.shape[1], record=record, fire_check=sites,
                      fire_level_mV=cv["level_mV"], fire_until_ms=UNTIL)


    def initiation_um(ax, Phi, amps):
        """Position (um from the soma end) where V first crosses 0 mV, per axon."""
        ok = np.isfinite(amps)
        out = np.full(len(amps), np.nan)
        if not ok.any():
            return out
        tr = run_amp(ax, Phi[:, ok], amps[ok], record=list(range(N_AX)))["traces"]   # (steps, n, axons)
        above = tr > cv["level_mV"]
        first_t = np.where(above.any(0), above.argmax(0), 10 ** 9)                   # (n, axons)
        out[ok] = s_mid[first_t.argmin(0)] / um
        return out


    results = {"settings": {"axon": "1 um, 1 mm, soma end sealed, Mainen-Sejnowski 37 C",
                            "Na_axon_pS_um2": NA_AXON, "Na_AIS_pS_um2": NA_AIS,
                            "variants_um_from_soma": {k: v for k, v in VARIANTS.items()},
                            "pad_positions_along_axon_um": S_PAD_UM, "offsets_um": OFFSETS_UM,
                            "z0_um": Z0 / um, "criterion": "aim3-criteria-v1 primary", "unknowns": F["unknowns"],
                            "quick": QUICK},
               "variants": {}}

    for var in VARIANTS:
        ax, drift = build(var)
        rows = []
        for s in S_PAD_UM:
            P = [axon_points(s, y) for y in OFFSETS_UM]
            sites = site(s)
            out = {}
            for model, fn in (("full", F["field"]), ("point", point_field)):
                Phi = np.column_stack([fn(p) for p in P])
                th = thresholds(ax, Phi, iu, T_END, sites, amp_max_V=search["amplitude_range_V"][1],
                                iterations=search["iterations"], fire_level_mV=cv["level_mV"], fire_until_ms=UNTIL)
                amps = np.where(np.isfinite(th), 1.5 * th, 0.0)
                block = np.isfinite(th) & ~run_amp(ax, Phi, amps, sites=sites)["fired"]
                out[model] = (th, block, Phi)
            init = initiation_um(ax, out["full"][2], 1.05 * out["full"][0])
            seg = VARIANTS[var]
            for k, y in enumerate(OFFSETS_UM):
                if seg is None:
                    d_ais = np.nan
                else:
                    dx_ = max(seg[0] - s, 0.0, s - seg[1])
                    d_ais = float(np.sqrt(dx_ ** 2 + y ** 2 + (Z0 / um) ** 2))
                tf, tp = out["full"][0][k], out["point"][0][k]
                rows.append({"s_pad_um": s, "offset_um": y, "pad_to_AIS_um": d_ais,
                             "full_mV": float(tf * 1e3), "point_mV": float(tp * 1e3),
                             "ratio_full_over_point": float(tf / tp),
                             "block_full": bool(out["full"][1][k]), "block_point": bool(out["point"][1][k]),
                             "initiation_um_from_soma": float(init[k])})
        results["variants"][var] = {"settle_drift_mV_per_ms": drift, "rows": rows}
        print(f"{var}: done ({time.perf_counter()-t0:.0f} s)", flush=True)

    # ------------------------------------------------------------------ summary
    def get(var, s, y, key):
        for r in results["variants"][var]["rows"]:
            if r["s_pad_um"] == s and r["offset_um"] == y:
                return r[key]

    summary = {}
    uni = "uniform"
    for var in VARIANTS:
        rows = [r for r in results["variants"][var]["rows"] if r["offset_um"] == 0.0]
        best = min(rows, key=lambda r: r["full_mV"] if np.isfinite(r["full_mV"]) else 1e9)
        far = [r for r in rows if r["s_pad_um"] >= 200]
        summary[var] = {"lowest_full_mV": best["full_mV"], "at_s_pad_um": best["s_pad_um"],
                        "initiation_there_um": best["initiation_um_from_soma"],
                        "ratio_there": best["ratio_full_over_point"],
                        "full_mV_far_shaft_200_300um": [r["full_mV"] for r in far],
                        "uniform_full_mV_same_position": get(uni, best["s_pad_um"], 0.0, "full_mV"),
                        "ratio_range_offset0": [min(r["ratio_full_over_point"] for r in rows),
                                                max(r["ratio_full_over_point"] for r in rows)],
                        "any_block": any(r["block_full"] or r["block_point"] for r in results["variants"][var]["rows"])}
    results["summary"] = summary
    (OUT / "summary.json").write_text(json.dumps(results, indent=2, default=float))

    print("\npad directly over the axon (offset 0), solved field:")
    for var, sm in summary.items():
        print(f"  {var:24s} lowest {sm['lowest_full_mV']:6.1f} mV at s = {sm['at_s_pad_um']:4.0f} um "
              f"(uniform there {sm['uniform_full_mV_same_position']:6.1f}); fires first at "
              f"{sm['initiation_there_um']:5.1f} um; full/point {sm['ratio_there']:.2f} "
              f"(range {sm['ratio_range_offset0'][0]:.2f}-{sm['ratio_range_offset0'][1]:.2f}); block {sm['any_block']}")

# ------------------------------------------------------------------ figure
cols = {"uniform": "0.45", "AIS base (5-45 um)": "#2a78d6", "AIS short (5-25 um)": "#1baf7a",
        "AIS distal (30-70 um)": "#eb6834"}
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
for var in VARIANTS:
    rows = [r for r in results["variants"][var]["rows"] if r["offset_um"] == 0.0]
    s = [r["s_pad_um"] for r in rows]
    axs[0].plot(s, [r["full_mV"] for r in rows], color=cols[var], marker="o", ms=3, label=var)
    axs[2].plot(s, [r["initiation_um_from_soma"] for r in rows], color=cols[var], marker="o", ms=3, label=var)
xx = np.arange(len(OFFSETS_UM))
bw = 0.8 / len(VARIANTS)
for j, var in enumerate(VARIANTS):
    v = [r["full_mV"] for y in OFFSETS_UM for r in results["variants"][var]["rows"]
         if r["offset_um"] == y and r["s_pad_um"] == 40]
    axs[1].bar(xx + (j - (len(VARIANTS) - 1) / 2) * bw, v, bw, color=cols[var], label=var)
axs[0].axvspan(5, 45, color="#2a78d6", alpha=0.08)
axs[0].set_xlim(-45, 160); axs[0].set_ylim(80, 160)
axs[0].set_xlabel("pad position along the axon (um from soma end)"); axs[0].set_ylabel("threshold (mV)")
axs[0].set_title("pad right under the axon: threshold vs position\n(shaded: base AIS)", fontsize=9)
axs[0].legend(frameon=False, fontsize=8)
axs[1].set_yscale("log"); axs[1].set_xticks(xx)
axs[1].set_xticklabels([f"{y:.0f} um" for y in OFFSETS_UM])
axs[1].set_xlabel("sideways distance from the pad (pad 40 um from the soma end)")
axs[1].set_ylabel("threshold (mV)")
axs[1].set_title("distance matters far more than the AIS", fontsize=9)
axs[2].plot([-40, 300], [-40, 300], color="0.8", lw=0.8)
axs[2].set_xlim(-45, 160); axs[2].set_ylim(-5, 160)
axs[2].set_xlabel("pad position along the axon (um from soma end)")
axs[2].set_ylabel("first spike site (um from soma end)")
axs[2].set_title("where it fires first (1.05x threshold)", fontsize=9)
fig.suptitle("Aim 3 add-on: axon initial segment, solved disk field (simulation, MaxOne provisional settings)"
             + (" -- QUICK" if QUICK else ""))
fig.savefig(FIG / "ais_threshold.png", dpi=180)
print(f"\ntotal {time.perf_counter()-t0:.0f} s; wrote {OUT.relative_to(ROOT)}/ and {FIG.relative_to(ROOT)}/")
