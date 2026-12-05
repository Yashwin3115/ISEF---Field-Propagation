"""Hub #1: numerical trust in the neuron model, as a reportable result.

Run after aim3-criteria-v1 is tagged (uses notes/aim3_criteria.json).

1. Convergence table. Threshold of the representative axons
   (src/aim3_setup.py: over the pad, 10 um, 20 um; solved field AND point
   source) at time steps dt, dt/2, dt/4 (1, 0.5, 0.25 us) and compartment
   lengths dx, dx/2, dx/4 (2, 1, 0.5 um). Observed order p from the three
   values (constant ratio 2) and the GCI on the finest one (Roache, safety
   factor 1.25; if the three are not monotone, the spread is reported instead).
2. Independent cross-check: the same cable (production dt and dx) integrated
   as one stiff ODE system with scipy.integrate.solve_ivp, method BDF
   (variable order, variable step), tight tolerances (rtol = atol = 1e-7).
   Thresholds compared (a) with the production integrator at dt = 1 us and
   (b) with its dt -> 0 limit (first-order Richardson extrapolation from the
   0.5 and 0.25 us values). Target: (b) < 1%; (a) includes the production
   dt error. Radau (implicit Runge-Kutta, order 5) runs beside BDF at the
   over-the-pad axon by default (Dec 5, item 8; --no-radau skips it).
   Tolerance sweep (Dec 5, item 8): the over-the-pad BDF threshold at
   rtol = atol = 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, to show that the 1e-7 value
   has converged in the tolerance.
3. The production integrator, named: fixed-step operator splitting --
   exponential-Euler gating, implicit (backward-Euler) ionic currents per
   compartment, implicit (backward-Euler) axial and field coupling with one
   sparse LU factorisation; first order in time.

Bisection here uses 16 iterations (resolution 3 V / 2^16 = 0.05 mV), finer than
the 11 of the reporting criterion, so that the resolution is far below the
differences being measured. The criterion (level, site, window) is the v1
primary one.

    python runs/aim3_numerics.py           (~1 h)
    python runs/aim3_numerics.py --no-radau   (skips Radau, saves hours)
    python runs/aim3_numerics.py --quick   (testing only)

OUTPUT results/runs/aim3_numerics/summary.json, table.csv;
       figures/runs/aim3_numerics/convergence.png
"""
import sys
import json
import time
import subprocess
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags, bmat, identity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from aim3_setup import (load_criteria, production_field, unit_current, current_fn, profiles, make_axon,
                        criterion, check_sites, pulse_end_ms, OFFSETS_UM, LENGTH, GNA, D_AXON_CM, RA)
from neuron import thresholds, MainenMembrane
from maxone import um

QUICK = "--quick" in sys.argv
NAME = "aim3_numerics_quick" if QUICK else "aim3_numerics"
OUT = ROOT / "results" / "runs" / NAME
FIG = ROOT / "figures" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
DT0, N0 = 0.001, (250 if QUICK else 1000)          # production: 1 us, 2 um compartments
DTS = [DT0, DT0 / 2, DT0 / 4]
NS = [N0, 2 * N0, 4 * N0]
ITER = 12 if QUICK else 16
t0 = time.time()
crit = load_criteria()
cv = criterion(crit, "primary")
UNTIL = pulse_end_ms() + cv["window_after_pulse_end_ms"]
T_END = UNTIL
commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
F = production_field(quick=QUICK)
print(f"field solved ({time.time()-t0:.0f} s); criterion {crit['version']}: {cv['level_mV']:g} mV at "
      f"{cv['check_distance_um']:g} um, until {UNTIL:g} ms")


def thr(n, dt, model):
    full, point = profiles(F, n)
    Phi = full if model == "full" else point
    iu = unit_current(F, dt, T_END)
    th = thresholds(make_axon(n, dt), Phi, iu, T_END, check_sites(n, cv), amp_max_V=3.0, iterations=ITER,
                    fire_level_mV=cv["level_mV"], fire_until_ms=UNTIL)
    return th * 1e3


def order_gci(c, m, f):
    """Three values coarse -> fine at ratio 2. Returns (p, GCI_rel, monotone)."""
    e21, e32 = f - m, m - c
    if not np.all(np.isfinite([c, m, f])) or e21 == 0 or e32 == 0 or np.sign(e21) != np.sign(e32):
        spread = (np.nanmax([c, m, f]) - np.nanmin([c, m, f])) / abs(f) if np.isfinite(f) else np.nan
        return np.nan, float(spread), False
    p = np.log(abs(e32 / e21)) / np.log(2.0)
    gci = 1.25 * abs(e21 / f) / (2 ** p - 1) if p > 0 else np.nan
    return float(p), float(gci), True


table = {}
for model in ("full", "point"):
    for label, runs in (("dt", [(N0, d) for d in DTS]), ("dx", [(n, DT0) for n in NS])):
        vals = []
        for n, dt in runs:
            t1 = time.time()
            vals.append(thr(n, dt, model))
            print(f"  {model:5s} {label}: n {n}, dt {dt*1e3:g} us -> {np.round(vals[-1], 3)} mV ({time.time()-t1:.0f} s)",
                  flush=True)
        V = np.array(vals)                     # (3 levels, 3 offsets)
        for j, off in enumerate(OFFSETS_UM):
            p, g, mono = order_gci(*V[:, j])
            table[(model, label, off)] = {"values_mV": V[:, j].tolist(), "observed_order": p, "gci_rel": g,
                                          "monotone": mono,
                                          "change_production_to_finest_rel": float(V[2, j] / V[0, j] - 1)
                                          if np.all(np.isfinite(V[[0, 2], j])) else None}

# ------------------------------------------------------------ independent stiff-ODE cross-check
mem = MainenMembrane(gna_pS_um2=GNA)
n = N0
dx_cm = LENGTH / n * 100
k = D_AXON_CM / (4 * RA * dx_cm ** 2) * 1e3
lap = diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1]).tolil()
lap[0, 0] = -1; lap[n - 1, n - 1] = -1
lap = lap.tocsr()
I_n = identity(n, format="csr")
JS = bmat([[lap + I_n, I_n, I_n, I_n], [I_n, I_n, None, None], [I_n, None, I_n, None], [I_n, None, None, I_n]]).tocsc()
i_of_t = current_fn(F)
sites = check_sites(n, cv)
V_rest = mem.V_rest
g_rest = [float(g) for g in mem.init_gates(V_rest)]
edges = [0.1, 0.1 + (pulse_end_ms() - 0.1) / 2, pulse_end_ms()]


def fires_ode(Phi_col, amp_V, method, tol=1e-7):
    Ve_unit = Phi_col * 1e3 * amp_V                      # mV per ampere of the unit current
    lapVe = k * (lap @ Ve_unit)

    def rhs(t, y):
        V, m, h, nn = y[:n], y[n:2 * n], y[2 * n:3 * n], y[3 * n:]
        minf, mtau, hinf, htau = mem._na(V)
        ninf, ntau = mem._kv(V)
        Iion = (mem.gna * m ** 3 * h * (V - mem.ENa) + mem.gkv * nn * (V - mem.EK) + mem.gl * (V - mem.El))
        dV = (-Iion + k * (lap @ V) + lapVe * i_of_t(t)) / mem.C
        return np.concatenate([dV, (minf - m) / mtau, (hinf - h) / htau, (ninf - nn) / ntau])

    def ev(t, y):
        return np.max(y[sites]) - cv["level_mV"]
    ev.terminal, ev.direction = True, 1
    y = np.concatenate([np.full(n, V_rest)] + [np.full(n, g) for g in g_rest])
    bounds = [0.0] + edges + [UNTIL]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        sol = solve_ivp(rhs, (a, b), y, method=method, rtol=tol, atol=tol, jac_sparsity=JS, events=ev,
                        first_step=1e-5, max_step=0.02)
        if sol.status == 1:                            # event: the criterion is met
            return True
        if sol.status < 0:
            raise RuntimeError(f"{method} failed: {sol.message}")
        y = sol.y[:, -1]
    return False


cross = {}
methods = ["BDF"] + ([] if "--no-radau" in sys.argv else ["Radau"])
TOLS = [1e-5, 1e-7] if QUICK else [1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
ODE_ITER = 4 if QUICK else 7                       # bracket +-3% -> resolution 0.05%
full0, point0 = profiles(F, n)
prod_all = {"full": [table[("full", "dt", o)]["values_mV"][0] for o in OFFSETS_UM]}
for method in methods:
    for j, off in enumerate(OFFSETS_UM):
        if method == "Radau" and j > 0:
            continue
        T = prod_all["full"][j]
        v = table[("full", "dt", off)]["values_mV"]
        T0 = 2 * v[2] - v[1]                       # dt -> 0, first order
        if not np.isfinite(T):
            continue
        t1 = time.time()
        lo, hi = 0.97 * T * 1e-3, 1.03 * T * 1e-3
        f_lo, f_hi = fires_ode(full0[:, j], lo, method), fires_ode(full0[:, j], hi, method)
        widen = 0
        while (f_lo or not f_hi) and widen < 4:
            lo, hi = (lo * 0.9, hi) if f_lo else (lo, hi * 1.1)
            f_lo, f_hi = fires_ode(full0[:, j], lo, method), fires_ode(full0[:, j], hi, method)
            widen += 1
        for _ in range(ODE_ITER):
            mid = 0.5 * (lo + hi)
            if fires_ode(full0[:, j], mid, method):
                hi = mid
            else:
                lo = mid
        th = 0.5 * (lo + hi) * 1e3
        cross[f"{method} | {off:g} um"] = {"threshold_mV": th, "bracket_mV": [lo * 1e3, hi * 1e3],
                                           "production_mV": T, "difference_rel": th / T - 1,
                                           "production_dt0_extrapolated_mV": T0,
                                           "difference_vs_dt0_rel": th / T0 - 1,
                                           "seconds": time.time() - t1}
        print(f"  {method}: offset {off:g} um -> {th:.3f} mV (production {T:.3f}; {(th/T-1)*100:+.2f}%), "
              f"vs dt->0 {T0:.3f}: {(th/T0-1)*100:+.2f}%; {time.time()-t1:.0f} s", flush=True)


def ode_threshold(Phi_col, T_mV, method, tol):
    """Bisection of the ODE threshold around T_mV (bracket +-3%, widened if needed)."""
    lo, hi = 0.97 * T_mV * 1e-3, 1.03 * T_mV * 1e-3
    f_lo, f_hi = fires_ode(Phi_col, lo, method, tol), fires_ode(Phi_col, hi, method, tol)
    widen = 0
    while (f_lo or not f_hi) and widen < 4:
        lo, hi = (lo * 0.9, hi) if f_lo else (lo, hi * 1.1)
        f_lo, f_hi = fires_ode(Phi_col, lo, method, tol), fires_ode(Phi_col, hi, method, tol)
        widen += 1
    for _ in range(ODE_ITER):
        mid = 0.5 * (lo + hi)
        if fires_ode(Phi_col, mid, method, tol):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi) * 1e3, [lo * 1e3, hi * 1e3]


# tolerance sweep (item 8): BDF, over the pad
tol_sweep = {}
if np.isfinite(prod_all["full"][0]):
    prev = None
    for tol in TOLS:
        t1 = time.time()
        th, br = ode_threshold(full0[:, 0], prod_all["full"][0], "BDF", tol)
        tol_sweep[f"{tol:.0e}"] = {"rtol": tol, "atol": tol, "threshold_mV": th, "bracket_mV": br,
                                   "change_from_previous_rel": None if prev is None else th / prev - 1,
                                   "seconds": time.time() - t1}
        print(f"  BDF tolerance {tol:.0e}: {th:.4f} mV" + ("" if prev is None else f" ({(th/prev-1)*100:+.3f}%)")
              + f"; {time.time()-t1:.0f} s", flush=True)
        prev = th

# ------------------------------------------------------------ write
rows = []
for (model, label, off), v in table.items():
    rows.append({"field": model, "refined": label, "offset_um": off, **{f"T{i}_mV": v["values_mV"][i] for i in range(3)},
                 "observed_order": v["observed_order"], "gci_rel": v["gci_rel"], "monotone": v["monotone"],
                 "change_production_to_finest_rel": v["change_production_to_finest_rel"]})
keys = list(rows[0])
with open(OUT / "table.csv", "w") as fh:
    fh.write(",".join(keys) + "\n")
    for r in rows:
        fh.write(",".join("" if r[c] is None else (f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c])) for c in keys) + "\n")
ratio = {}
for label in ("dt", "dx"):
    f_ = [table[("full", label, 0.0)]["values_mV"][i] for i in range(3)]
    p_ = [table[("point", label, 0.0)]["values_mV"][i] for i in range(3)]
    ratio[label] = [a / b for a, b in zip(f_, p_)]
summary = {"commit": commit, "criteria_version": crit["version"], "quick": QUICK,
           "production_integrator": "fixed-step operator splitting (src/neuron.py Axon.run): exponential-Euler "
                                    "gating; implicit (backward-Euler) ionic currents per compartment; implicit "
                                    "(backward-Euler) axial + field coupling, one sparse LU factorisation reused; "
                                    "first order in time; dt 1 us, compartments 2 um",
           "dt_ms": DTS, "compartments": NS, "compartment_um": [LENGTH / n_ / um for n_ in NS],
           "bisection_iterations": ITER, "offsets_um": OFFSETS_UM,
           "convergence": {f"{m} | {l} | {o:g} um": v for (m, l, o), v in table.items()},
           "dose_ratio_over_pad_full_over_point_by_refinement": ratio,
           "ode_cross_check": cross,
           "ode_tolerance_sweep_BDF_over_pad": tol_sweep,
           "bisection_resolution_rel": 0.06 / 2 ** (4 if QUICK else 7),
           "ode_settings": {"methods": methods, "tolerance_sweep": TOLS, "bisection_iterations": ODE_ITER, "rtol": 1e-7, "atol": 1e-7, "max_step_ms": 0.02, "segments_split_at_pulse_edges_ms": edges}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, label, xs, xl in ((axs[0], "dt", [d * 1e3 for d in DTS], "time step (µs)"),
                          (axs[1], "dx", [LENGTH / n_ / um for n_ in NS], "compartment length (µm)")):
    for model, ls in (("full", "-"), ("point", "--")):
        for j, off in enumerate(OFFSETS_UM):
            v = np.array(table[(model, label, off)]["values_mV"])
            ax.plot(xs, v / v[-1] - 1, ls, marker="o", ms=4, color=f"C{j}",
                    label=f"{'solved field' if model == 'full' else 'point source'}, {off:g} µm")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel(xl); ax.set_ylabel("threshold / finest − 1")
    ax.invert_xaxis(); ax.grid(True, color="0.93", lw=0.5)
axs[1].legend(frameon=False, fontsize=7)
fig.suptitle("Aim 3 threshold convergence (production: 1 µs, 2 µm)" + (" -- QUICK" if QUICK else ""), fontsize=10)
fig.savefig(FIG / "convergence.png", dpi=170)

def fmt(v, kind):
    if v is None or not np.isfinite(v):
        return "n/a"
    return {"order": f"{v:.2f}", "pct": f"{v*100:.2f}%", "spct": f"{v*100:+.2f}%"}[kind]
print(f"\n{'case':34s} {'production':>10} {'x/2':>10} {'x/4':>10} {'order':>6} {'GCI':>7}  prod->finest")
for (model, label, off), v in table.items():
    a, b, c = v["values_mV"]
    name = f"{model} field, {label}, {off:g} um"
    print(f"{name:34s} {a:10.3f} {b:10.3f} {c:10.3f} {fmt(v['observed_order'], 'order'):>6} "
          f"{fmt(v['gci_rel'], 'pct'):>7}  {fmt(v['change_production_to_finest_rel'], 'spct')}")
print("dose ratio over the pad (solved / point) by refinement: " +
      "; ".join(f"{l}: " + ", ".join(f"{x:.2f}" for x in v) for l, v in ratio.items()))
print(f"\ntotal {time.time()-t0:.0f} s; wrote {OUT.relative_to(ROOT)}/")
