"""Aim 3, whole neuron: which part of a real cell does one pulse fire first?

CELL. NeuroMorpho.Org "Buccino_Hierlemann_Cell2": rat cortical neuron (E18,
18-24 days in vitro) grown on a 26,400-electrode, 17.5 um pitch CMOS array,
traced from confocal images with soma, dendrites and axon (Buccino et al. 2022,
bioRxiv 10.1101/2022.08.03.502468). Its axon leaves a basal dendrite about
45 um from the soma centre. Set-up, heights and channels: src/neuron3d.py.

STIMULUS AND CRITERION as in the other Aim 3 runs (src/aim3_setup.py,
notes/aim3_criteria.json): solved MaxOne field, top-plate return, |Z| 300 kOhm,
biphasic 200 us/phase, positive first; a spike must reach the compartment
500 um further along the axon within 2 ms of the pulse end.

PARTS
  sites     threshold + starting point with the pad centred under the initial
            segment, soma, dendrites and axon
  checks    the same after changing one thing at a time (time step, compartment
            length, soma rings, gap to the chip, sodium in soma and dendrites, ...)
  map       every electrode of the 17.5 um grid around the cell
  movie     full V(node, t) for the board picture

    python runs/aim3_neuron3d.py sites|checks|map|movie     (4 processes)

Post-hoc: the published measurements it is compared with (Radivojevic et al.
2016) were read before this was run, and no parameter was fitted to them.
"""
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from aim3_setup import load_criteria, criterion, production_field, unit_current, pulse_end_ms
from neuron3d import (Cell, Simulator, read_swc, NAMES, SOMA, DEND, AXON, AIS)

OUT = ROOT / "results" / "runs" / "aim3_neuron3d"
SWC = ROOT / "data" / "neuromorpho" / "Buccino_Hierlemann_Cell2.swc"
CACHE = OUT / "field_cache.pkl"
OUT.mkdir(parents=True, exist_ok=True)
CV = criterion(load_criteria())
UNTIL = pulse_end_ms() + CV["window_after_pulse_end_ms"]
DT, PITCH_UM = 0.002, 17.5
SECS, SOMA_R = read_swc(SWC)
_F = {}


def field():
    if not _F:
        if not CACHE.exists():
            CACHE.write_bytes(pickle.dumps(production_field(), protocol=4))
        _F.update(pickle.loads(CACHE.read_bytes()))
    return _F


def phi(q):
    F = field()
    return F["field"](q + np.array([F["sx"], F["sy"], 0.0]))


def phi_point(q):
    return 1 / (2 * np.pi * field()["sigma"] * np.sqrt((q ** 2).sum(1)))


REF = Cell(SECS, SOMA_R)
CHAIN = REF.axon_path_to(0)


def pads():
    """Pad centres (um from the soma centre) under each part."""
    out = {"axon initial segment": REF.pos[REF.kind == AIS, :2].mean(0), "soma": np.zeros(2)}
    d = np.flatnonzero(REF.kind == DEND)
    ax = REF.pos[(REF.kind == AXON) | (REF.kind == AIS), :2]
    clear = np.array([np.hypot(*(ax - REF.pos[i, :2]).T).min() for i in d])     # distance to any axon
    for want in (30, 60, 100):
        dist = np.hypot(*REF.pos[d, :2].T)
        near = np.abs(dist - want) < 5
        i = d[near][np.argmax(clear[near])]                                    # least axon nearby
        out[f"dendrite, {want} um from soma"] = REF.pos[i, :2]
    m = np.flatnonzero(np.isin(REF.section, CHAIN) & REF.is_membrane)
    for want in (100, 200, 300, 400):
        out[f"axon, {want} um along"] = REF.pos[m[np.argmin(np.abs(REF.path[m] - want))], :2]
    return {k: [float(v[0]), float(v[1])] for k, v in out.items()}


def one(job):
    """job: dict with name, pad, and optional changes. Returns a result row."""
    xy, dt = np.array(job["pad"]), job.get("dt", DT)
    cell = Cell(SECS, SOMA_R, pad_xy_um=xy, **job.get("cell", {}))
    sim = Simulator(cell, density=job.get("density"), dt_ms=dt)
    p = cell.potential(phi_point if job.get("point") else phi, xy)
    iu = unit_current(field(), dt, UNTIL)
    m = np.flatnonzero(np.isin(cell.section, CHAIN) & cell.is_membrane)
    near = cell.path[m][np.argmin(np.hypot(*(cell.pos[m, :2] - xy).T))]
    want = near + CV["check_distance_um"]
    chk = [m[np.argmin(np.abs(cell.path[m] - want))]]
    th, ok = sim.threshold(p, iu, UNTIL, chk, UNTIL, **job.get("search", {}))
    d_all = np.hypot(*(cell.pos[:, :2] - xy).T)
    under = [k for k in (SOMA, AIS, DEND, AXON) if (d_all[cell.kind == k] - (cell.r[cell.kind == k])).min() < 5]
    row = {"name": job["name"], "pad_um": xy.tolist(), "threshold_mV": th * 1e3, "fires_at_1p5x": ok,
           "parts_within_5um": [NAMES[k] for k in under], "check_path_um": float(cell.path[chk[0]]),
           "check_short": bool(want > cell.path[m].max()), "nodes": cell.n}
    if np.isfinite(th):
        o = sim.origin(p, iu, 1.05 * th, UNTIL)
        i = o["node"]
        row["origin"] = {"part": NAMES[int(cell.kind[i])], "xy_um": cell.pos[i, :2].tolist(), "t_ms": o["t_ms"],
                         "path_um": float(cell.path[i]), "distance_from_pad_um": float(d_all[i])}
        row["first_ms_by_part"] = {NAMES[k]: float(o["first_ms"][cell.kind == k].min()) for k in (SOMA, AIS, DEND, AXON)}
        row["soma_peak_mV"] = float(o["V"][o["times"] > pulse_end_ms() + 0.02][:, cell.kind == SOMA].mean(1).max())
        if job.get("keep"):
            row["_movie"] = {"V": o["V"][4::5].astype(np.float32), "t_ms": o["times"][4::5], "pos": cell.pos, "r": cell.r,
                             "kind": cell.kind, "edges": cell.edges, "first_ms": o["first_ms"], "pad": xy,
                             "phi_mV": p * 1e3 * 1.05 * th * np.abs(iu).max(), "iu": iu}
    return row


def show(r):
    o = r.get("origin")
    print(f"{r['name']:58s} {r['threshold_mV']:8.1f} mV" + (f"  starts in {o['part']} ({o['distance_from_pad_um']:.0f} um from pad, "
          f"{o['t_ms']:.3f} ms); soma peak {r['soma_peak_mV']:.0f}" if o else "  no spike up to 3 V"), flush=True)


def run(jobs, name, quiet=False):
    t0, rows = time.time(), []
    field()
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, jobs):
            rows.append(r)
            if not quiet:
                show(r)
    (OUT / f"{name}.json").write_text(json.dumps(rows, indent=1))
    print(f"{name}: {len(rows)} rows, {time.time() - t0:.0f} s")
    return rows


if __name__ == "__main__":
    what = sys.argv[1]
    P = pads()
    MAIN = ["axon initial segment", "soma", "dendrite, 60 um from soma", "axon, 200 um along"]
    if what == "sites":
        run([{"name": k, "pad": v} for k, v in P.items()], "sites")
    if what == "checks":
        def na(x, y=None):
            y = x if y is None else y
            return {SOMA: (x, 200.0), DEND: (y, 200.0)}
        variants = {
            "time step halved (1 us)": {"dt": 0.001},
            "compartments halved": {"cell": {"h_near": 1.0, "h_far": 5.0}},
            "soma rings doubled": {"cell": {"n_soma": 32}},
            "time step quartered (0.5 us)": {"dt": 0.0005},
            "gap to chip 0.1 um": {"cell": {"gap_um": 0.1}},
            "gap to chip 2 um": {"cell": {"gap_um": 2.0}},
            "gap to chip 5 um": {"cell": {"gap_um": 5.0}},
            "soma+dendrite sodium 10x (200), Kv 200": {"density": na(200.0)},
            "soma+dendrite sodium 40x (800), Kv 200": {"density": na(800.0)},
            "same channels everywhere (8000/2000)": {"density": {k: (8000.0, 2000.0) for k in (SOMA, DEND, AXON, AIS)}},
            "no initial segment boost": {"density": {AIS: (8000.0, 2000.0)}},
            "point-source formula": {"point": True},
        }
        run([{"name": f"{v} | {k}", "pad": P[k], **c} for v, c in variants.items() for k in MAIN], "checks")
        run([{"name": f"soma+dendrite sodium {x:.0f}, Kv 200 | {k}", "pad": P[k], "density": na(x, x)}
             for x in (400.0, 600.0) for k in ("soma", "dendrite, 60 um from soma")], "checks_sodium")
    if what == "map":
        # one electrode is centred under the soma
        gx, gy = np.arange(-15, 9) * PITCH_UM, np.arange(-16, 10) * PITCH_UM
        run([{"name": f"electrode ({x:.1f}, {y:.1f})", "pad": [x, y], "search": {"width": 12, "rounds": 2}}
             for y in gy for x in gx], "map", quiet=True)
    if what == "movie":
        rows = [one({"name": k, "pad": P[k], "keep": True}) for k in ("axon initial segment", "soma")]
        for r, tag in zip(rows, ("ais", "soma")):
            np.savez_compressed(OUT / f"movie_{tag}.npz", **r.pop("_movie"), threshold_mV=r["threshold_mV"])
            show(r)
