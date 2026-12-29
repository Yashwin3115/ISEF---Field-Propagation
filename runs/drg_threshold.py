"""Aim 3 with human sensory neuron channels: at what setting on the Kolber lab's
Axion plate do RealDRG axons fire? (membrane and pad: src/drg.py)

SETUP modelled: 50 um pad, voltage-controlled biphasic, cathodic first,
200 us/phase, settings 200/400/600/800/1000 mV (Dr. Fofie, Dec 3), 37 C.
Straight unmyelinated axon parallel to the plate, passing over the pad.
FIRES = a spike (above 0 mV) reaches 500 um from the pad, as in
aim3-criteria-v1, but within WINDOW_MS of pulse onset instead of 2 ms after the
pulse: these axons conduct at ~0.2-0.5 m/s, so 500 um takes up to ~3 ms.

1. NOMINAL axon: firing threshold against sideways distance and height, and the
   same axon with the old cortical (Mainen, Na 8000) channels.
2. ENSEMBLE: N simulated cultures with the unknowns drawn at random (Latin
   hypercube, fixed seed). A culture is kept only if its axon behaves like the
   real one: conducts at 37 C at 0.1-1.0 m/s, and stops conducting without
   Nav1.7 (RealDRG firing is silenced by 15 nM TTX, bioRxiv 2024.11.18.623405).
   For each kept culture: the share of axons passing within 50 um of the
   pad centre that fire at each lab setting. No Kolber data is used anywhere.

    python runs/drg_threshold.py [--quick]     (~10 min on 4 cores)
OUTPUT results/runs/drg_threshold/summary.json
"""
import sys
import json
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from drg import DRGMembrane, densities_from_currents, disk_field, pad_waveform, TARGETS, RESTING_MV
from neuron import Axon, MainenMembrane

QUICK = "--quick" in sys.argv
OUT = ROOT / "results" / "runs" / ("drg_threshold_quick" if QUICK else "drg_threshold")
SETTINGS = [200, 400, 600, 800, 1000]                       # mV, the lab's
WINDOW_MS = 6.0
HALF_UM = 750.0
NOMINAL = dict(na=5.0, k=1.0, q10=2.5, Ra=100.0, d=0.5, C_nF=50.0, Rs=3e3, sigma=1.5)
RANGES = dict(na=(2, 10, "log"), k=(0.5, 2, "log"), q10=(2, 3, "lin"), Ra=(70, 200, "log"),
              C_nF=(10, 200, "log"), Rs=(0, 10e3, "lin"), sigma=(1.2, 1.8, "lin"))
DIAMS = [0.3, 0.5, 1.0]
CROSS_OFF, CROSS_Z = [5, 15, 25, 35, 45], [1.0, 3.0, 10.0]   # axons passing within 50 um of the pad centre
N_ENS = 8 if QUICK else 240
SEED = 20261228


def make_axon(p, dx=5.0, dt=0.005, ttx=False, mainen=False):
    n = int(2 * HALF_UM / dx)
    m = MainenMembrane(8000.0) if mainen else DRGMembrane(na_scale=p["na"], k_scale=p["k"], q10=p["q10"], ttx=ttx)
    return Axon(n, dx * 1e-4, p["d"] * 1e-4, Ra_ohm_cm=p["Ra"], dt_ms=dt, membrane=m)


def geometry(ax, offsets, heights):
    x = (np.arange(ax.n) - (ax.n - 1) / 2) * ax.dx * 1e4
    return np.column_stack([disk_field(np.hypot(x, o) * 1e-6, z * 1e-6) for z in heights for o in offsets])


def fires(ax, P, amps_mV, p, cathodic=True):
    """P (n, m) x amplitudes -> bool (m, len(amps)); every pair is one column."""
    w = pad_waveform(ax.dt, WINDOW_MS, C_nF=p["C_nF"], R_series=p["Rs"],
                     R_sol=1 / (4 * p["sigma"] * 25e-6), cathodic_first=cathodic)
    amps = np.asarray(amps_mV, float)
    amps = np.broadcast_to(amps, (P.shape[1], amps.shape[-1]))
    Phi = np.repeat(P, amps.shape[1], axis=1) * amps.ravel()[None, :]
    k, mid = int(round(500 / (ax.dx * 1e4))), ax.n // 2
    # the pulse is over long before the end, so the field is dropped once negligible
    r = ax.run(WINDOW_MS, Ve_fn=lambda s: Phi * w[s] if abs(w[s]) > 1e-5 else None,
               n_axons=Phi.shape[1], fire_check=[mid - k, mid + k])
    return r["fired"].reshape(P.shape[1], -1)


def threshold_map(ax, P, p, lo=40.0, hi=3000.0, n=14, refine=2, cathodic=True):
    """Lowest amplitude (mV) that fires, searched on a grid from below. A plain
    bisection fails here: very strong pulses BLOCK the spike."""
    grid = np.tile(np.geomspace(lo, hi, n), (P.shape[1], 1))
    for _ in range(refine + 1):
        f = fires(ax, P, grid, p, cathodic)
        any_, i = f.any(1), f.argmax(1)
        up = grid[np.arange(len(i)), i]
        dn = np.where(i > 0, grid[np.arange(len(i)), np.maximum(i - 1, 0)], up * 0.8)
        th = np.where(any_, up, np.nan)
        grid = np.linspace(dn, up, 8, axis=1)
    return th


def velocity(ax, amp=600.0):
    """Conduction velocity (m/s) after a current injection at one end; None if it fails."""
    n = ax.n
    inj = np.zeros((n, 1)); inj[: int(50e-4 / ax.dx)] = amp
    a, b = int(0.4 * n), int(0.8 * n)
    r = ax.run(12.0, I_inj_fn=lambda s: inj if s * ax.dt < 0.5 else 0.0, record=[a, b])
    tr = r["traces"][:, :, 0]
    if not (tr > 0).any(0).all():
        return None
    dt = (np.argmax(tr[:, 1] > 0) - np.argmax(tr[:, 0] > 0)) * ax.dt
    return float((b - a) * ax.dx * 10 / dt) if dt > 0 else None


def nominal_job(a):
    label, over, kw = a
    p = {**NOMINAL, **over}
    ax = make_axon(p, **{k: v for k, v in kw.items() if k != "cathodic"})
    off, zs = [0, 10, 20, 25, 30, 40, 60], [1.0, 3.0, 10.0]
    th = threshold_map(ax, geometry(ax, off, zs), p, cathodic=kw.get("cathodic", True))
    return label, {"threshold_mV": [[None if np.isnan(v) else round(float(v), 1) for v in row]
                                    for row in th.reshape(3, -1)], "offsets_um": off, "heights_um": zs,
                   "velocity_m_per_s": velocity(ax)}


def ensemble_job(p):
    v, silenced, fr = {}, True, {}
    for d in DIAMS:
        q = {**p, "d": d}
        ax = make_axon(q)
        v[d] = velocity(ax)
        if d == 0.5:
            silenced = velocity(make_axon(q, ttx=True)) is None
            if v[d] is None or not 0.1 <= v[d] <= 1.0 or not silenced:
                return {**p, "kept": False, "velocity": v[d], "ttx_silences": silenced}
        elif v[d] is None:
            fr[d] = np.zeros((15, 5), bool)
            continue
        fr[d] = fires(ax, geometry(ax, CROSS_OFF, CROSS_Z), SETTINGS, q)
    f = np.concatenate([fr[d] for d in DIAMS])
    return {**p, "kept": True, "velocity": v, "ttx_silences": silenced, "share_firing": f.mean(0).tolist(),
            "share_by_diameter": {d: fr[d].mean(0).tolist() for d in DIAMS}}


def sample():
    u = qmc.LatinHypercube(len(RANGES), seed=SEED).random(N_ENS)
    out = []
    for row in u:
        out.append({k: float(a * (b / a) ** x if s == "log" else a + (b - a) * x)
                    for x, (k, (a, b, s)) in zip(row, RANGES.items())})
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    F = {"dt": 0.0025} if not QUICK else {}
    jobs = [("nominal", {}, F), ("cortical channels (old model), same axon", {}, {"mainen": True, **F})]
    if not QUICK:
        jobs += [("numerics: dt 0.005", {}, {}), ("numerics: dx 2.5", {}, {"dx": 2.5}),
                 ("anodic first", {}, {"cathodic": False}), ("Na x3.5", {"na": 3.5}, {}), ("Na x8", {"na": 8.0}, {}),
                 ("Q10 2", {"q10": 2.0}, {}), ("Q10 3", {"q10": 3.0}, {}), ("diameter 0.3", {"d": 0.3}, {}),
                 ("diameter 1.0", {"d": 1.0}, {}), ("no lead resistance", {"Rs": 0.0}, {}),
                 ("lead 10 kOhm", {"Rs": 10e3}, {}), ("C 10 nF", {"C_nF": 10.0}, {}), ("C 200 nF", {"C_nF": 200.0}, {})]
    with Pool() as pool:
        nom = dict(pool.map(nominal_job, jobs, chunksize=1))
        print(f"nominal maps done ({time.time()-t0:.0f} s)", flush=True)
        ens = pool.map(ensemble_job, sample(), chunksize=1)
    kept = [e for e in ens if e["kept"]]
    S = np.array([e["share_firing"] for e in kept])
    first = [next((a for a, s in zip(SETTINGS, row) if s >= 0.10), None) for row in S]
    res = {"densities_mS_cm2": densities_from_currents(**TARGETS), "targets_pA_pF": TARGETS, "rest_mV": RESTING_MV,
           "nominal_parameters": NOMINAL, "ranges": RANGES, "seed": SEED, "settings_mV": SETTINGS,
           "nominal": nom, "n_sampled": len(ens), "n_kept": len(kept),
           "share_firing_median": np.median(S, 0).tolist(), "share_firing_p5": np.percentile(S, 5, 0).tolist(),
           "share_firing_p95": np.percentile(S, 95, 0).tolist(),
           "first_setting_with_10pct": {str(a): first.count(a) for a in SETTINGS + [None]},
           "velocity_0p5um_range": [min(e["velocity"][0.5] for e in kept), max(e["velocity"][0.5] for e in kept)],
           "ensemble": ens, "quick": QUICK, "runtime_s": time.time() - t0}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    for k, v in nom.items():
        print(k, "| v", v["velocity_m_per_s"], "\n  ", v["threshold_mV"])
    print({k: v for k, v in res.items() if k not in ("ensemble", "nominal", "ranges")})


if __name__ == "__main__":
    main()
