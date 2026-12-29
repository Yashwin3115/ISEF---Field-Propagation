"""Cross-check of src/neuron3d.py against the NEURON simulator (v9, Yale).

NEURON gets the same reconstructed sections and heights but builds its own
compartments, uses the ORIGINAL channel files of Mainen & Sejnowski
(ModelDB 2488: na.mod, kv.mod) and its own `extracellular` mechanism and solver.
Only the outside potential (our solved field) and the pulse are shared.

Compile the two .mod files with nrnivmodl first, then
    python runs/aim3_neuron3d_crosscheck.py /path/to/folder/with/compiled/mods
Output results/runs/aim3_neuron3d/crosscheck.json
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "runs")]
import aim3_neuron3d as A
from neuron3d import NAMES, SOMA, DEND, AXON, AIS, DENSITY, AIS_UM, GAP_UM

MODS = sys.argv[1]
DT = 0.0025


def build_and_search(job):
    name, xy = job
    # the project's src/neuron.py has the same module name as the simulator
    ours = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "neuron" or k.startswith("neuron.")}
    keep = sys.path[:]
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT / "src"]
    from neuron import h, load_mechanisms
    load_mechanisms(MODS)
    sys.path[:] = keep
    h.load_file("stdrun.hoc")
    h.celsius = 37
    t0 = time.time()
    xy = np.array(xy)
    n_r, R = A.Cell.__init__.__defaults__[6], A.SOMA_R
    hub = h.Section(name="hub"); hub.L = 0.01; hub.diam = 1.0
    parts, segs, pts = [], [], []

    def dress(sec, kind):
        sec.Ra, sec.cm = 150, 0.75
        for m in ("pas", "na", "kv", "extracellular"):
            sec.insert(m)
        sec.g_pas, sec.e_pas = 1 / 30000, -70
        sec.gbar_na, sec.gbar_kv = DENSITY[kind]
        sec.ena, sec.ek = 60, -90
        parts.append(sec)

    hub.Ra, hub.cm = 150, 0.75
    hub.insert("extracellular"); hub.insert("pas"); hub.g_pas = 1 / 30000; hub.e_pas = -70
    segs.append(hub(0.5)); pts.append([[0, 0, GAP_UM + R]])
    rings = []
    for q in range(n_r):
        z = -R + (q + 0.5) * 2 * R / n_r
        s = h.Section(name=f"ring{q}")
        d = (32 * R ** 3 / n_r ** 2) ** (1 / 3)
        s.diam, s.L = d, n_r * d * d / (8 * R)
        dress(s, SOMA); s.connect(hub(0.5), 0); rings.append(s)
        th = (np.arange(24) + .5) * 2 * np.pi / 24
        rr = np.sqrt(R * R - z * z)
        segs.append(s(0.5)); pts.append(np.column_stack([rr * np.cos(th), rr * np.sin(th), np.full(24, GAP_UM + R + z)]))
    last, base = {}, {}
    chain = set(A.CHAIN)
    along = []                                              # (path, segment) on the main axon
    for m, sc in enumerate(A.SECS):
        p = sc["parent"]
        s0 = base[p] if p != -1 and A.SECS[p]["kind"] == sc["kind"] else 0.0
        L = sc["s"][-1]
        edges = [0.0] + [v - s0 for v in AIS_UM if sc["kind"] == AXON and 0 < v - s0 < L] + [L]
        parent_seg = hub(0.5) if p == -1 else last[p](1)
        for a, b in zip(edges[:-1], edges[1:]):
            k = AIS if sc["kind"] == AXON and AIS_UM[0] <= s0 + 0.5 * (a + b) < AIS_UM[1] else sc["kind"]
            sec = h.Section(name=f"s{m}_{a:.0f}")
            sec.L = b - a
            mid_d = np.hypot(*(np.column_stack([np.interp(np.linspace(a, b, 50), sc["s"], sc["xy"][:, c]) for c in (0, 1)]) - xy).T).min()
            sec.nseg = max(1, int(np.ceil((b - a) / (2.0 if mid_d < 100 else 8.0))))
            for g in sec:
                g.diam = 2 * max(np.interp(a + g.x * (b - a), sc["s"], sc["r"]), 0.15)
            sec.connect(parent_seg, 0)
            dress(sec, k)
            for g in sec:
                v = a + g.x * (b - a)
                rm = max(np.interp(v, sc["s"], sc["r"]), 0.15)
                segs.append(g); pts.append([[np.interp(v, sc["s"], sc["xy"][:, 0]), np.interp(v, sc["s"], sc["xy"][:, 1]), GAP_UM + rm]])
                if m in chain and sc["kind"] == AXON:
                    along.append((s0 + v, g, np.hypot(pts[-1][0][0] - xy[0], pts[-1][0][1] - xy[1])))
            last[m] = sec; parent_seg = sec(1)
        base[m] = s0 + L
    h.vshift_na = -5
    pot = np.array([A.phi((np.asarray(q, float) - [xy[0], xy[1], 0]) * 1e-6).mean() for q in pts]) * 1e3
    pv = h.PtrVector(len(segs))
    for i, g in enumerate(segs):
        pv.pset(i, g._ref_e_extracellular)
    unit = h.Vector(pot); vec = h.Vector(len(segs)); zero = h.Vector(len(segs))
    near = min(along, key=lambda q: q[2])[0]
    chk = min(along, key=lambda q: abs(q[0] - near - 500))[1]
    iu = A.unit_current(A.field(), DT, A.UNTIL)
    h.steps_per_ms, h.dt = 1 / 0.02, 0.02
    h.finitialize(-70)
    zero.fill(0); pv.scatter(zero)
    for _ in range(3000):
        h.fadvance()
    h.dt = DT
    for _ in range(400):
        h.fadvance()
    st = h.SaveState(); st.save()

    def fires(amp):
        st.restore()
        h.dt = DT
        for i in iu:
            vec.copy(unit).mul(amp * i); pv.scatter(vec)
            h.fadvance()
            if chk.v > 0:
                return True
        return False
    lo, hi = np.log(0.01), np.log(3.0)
    if not fires(3.0):
        return {"name": name, "neuron_mV": None, "segments": len(segs), "s": time.time() - t0}
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if fires(np.exp(mid)):
            hi = mid
        else:
            lo = mid
    return {"name": name, "neuron_mV": float(np.exp(hi) * 1e3), "segments": len(segs), "s": time.time() - t0}


if __name__ == "__main__":
    P = A.pads()
    jobs = [(k, P[k]) for k in ("axon initial segment", "soma", "dendrite, 60 um from soma", "axon, 200 um along")]
    A.field()
    ours = {r["name"]: r["threshold_mV"] for r in json.loads((A.OUT / "sites.json").read_text())}
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(build_and_search, jobs))
    for r in rows:
        r["ours_mV"] = ours[r["name"]]
        print(r, flush=True)
    (A.OUT / "crosscheck.json").write_text(json.dumps(rows, indent=1))
