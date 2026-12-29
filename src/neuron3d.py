"""Aim 3, whole neuron: a branched 3D cell (soma, dendrites, axon) in the solved field.

src/neuron.py handles one straight cable. This file extends the same equations
and the same time stepping to a branched cell read from an SWC reconstruction:

    A_i C dV_i/dt = - A_i I_ion(V_i) + sum_j g_ij [ (V_j + Ve_j) - (V_i + Ve_i) ]

    V    membrane potential (inside minus outside), Ve potential outside, mV
    A_i  membrane area of compartment i, g_ij axial conductance between
         neighbours (half a compartment of each, in series)

Branch points are nodes with no membrane (A = 0), so current is conserved
there exactly. On an unbranched uniform cable the equations reduce to those in
src/neuron.py (tests/test_neuron3d.py checks that, and an independent NEURON
build of the same cell).

SOMA. A sphere whose inside is one voltage, but whose OUTSIDE is not: with the
pad right below it, the field differs a lot between its bottom and its top.
Its membrane is split into N_SOMA horizontal rings of equal area, each seeing
the field averaged around that ring, all joined to one centre node through the
fluid inside the cell.

HEIGHT ABOVE THE CHIP. The confocal z values of a cultured cell (z step 0.4 um,
scatter of several um along a neurite) are too coarse for a field that changes
over a few um. As in a cell lying on the chip, every part is placed GAP above
it: centre height = GAP + radius. For a 1 um axon that is the 1 um used in all
the earlier Aim 3 runs. x and y are kept as reconstructed.

CHANNELS. Mainen & Sejnowski 1996 (Nature 382:363, ModelDB 2488), 37 C, as in
src/neuron.py, densities in pS/um^2:
    axon initial segment  Na 30000  Kv 2000
    axon                  Na 8000   Kv 2000   (the project's axon)
    soma                  Na 20     Kv 200
    dendrites             Na 20     Kv 0
Left out: their Ca, KCa and Km currents (at most 3 pS/um^2, slow; nothing here
runs longer than 3 ms) and dendritic spines.
"""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from neuron import MainenMembrane

SOMA, AXON, DEND, AIS, JUNCTION = 1, 2, 3, 5, 0
NAMES = {SOMA: "soma", AXON: "axon", DEND: "dendrite", AIS: "axon initial segment"}
DENSITY = {SOMA: (20.0, 200.0), DEND: (20.0, 0.0), AXON: (8000.0, 2000.0), AIS: (30000.0, 2000.0)}
RA_OHM_CM = 150.0
GAP_UM = 0.5
N_SOMA = 16
AIS_UM = (5.0, 45.0)            # from the start of the axon, as in aim3_setup.py


# ------------------------------------------------------------------ morphology
def read_swc(path):
    """Unbranched sections of an SWC file: list of dicts with kind, xy (um),
    r (um), s (path from the section start, um), parent section (-1 = soma),
    plus the soma centre and radius. Types 3 and 4 are both dendrites."""
    a = np.loadtxt(path)
    ids = {int(v): k for k, v in enumerate(a[:, 0])}
    par = np.array([ids.get(int(p), -1) for p in a[:, 6]])
    kind = a[:, 1].astype(int)
    kind[kind == 4] = DEND
    kids = [[] for _ in a]
    for k, p in enumerate(par):
        if p >= 0:
            kids[p].append(k)
    soma_c, soma_r = a[0, 2:4], a[0, 5]
    sections = []
    stack = [(c, k, -1) for k in np.flatnonzero(kind == SOMA) for c in kids[k] if kind[c] != SOMA]
    while stack:
        first, before, parent = stack.pop()
        idx = [first] if parent == -1 else [before, first]      # soma children start at their own point
        k = first
        while len(kids[k]) == 1 and kind[kids[k][0]] == kind[first]:
            k = kids[k][0]
            idx.append(k)
        xy, r = a[idx, 2:4], a[idx, 5].copy()
        if parent != -1:
            r[0] = r[1]                                         # keep the parent's radius out of the child
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a[idx, 2:5], axis=0), axis=1))]
        me = parent
        if s[-1] > 1e-6:
            keep = np.r_[True, np.diff(s) > 1e-9]
            sections.append({"kind": kind[first], "xy": xy[keep] - soma_c, "r": r[keep], "s": s[keep],
                             "parent": parent})
            me = len(sections) - 1
        stack += [(c, k, me) for c in kids[k]]
    return sections, float(soma_r)


def straight_sections(length_um, r_um, kind=AXON):
    """A single straight cable along +x (for the checks against src/neuron.py)."""
    s = np.linspace(0, length_um, 11)
    return [{"kind": kind, "xy": np.column_stack([s, 0 * s]), "r": np.full(11, r_um), "s": s, "parent": -1}]


class Cell:
    """Compartments of a neuron for one pad position.

    pad_xy_um: compartments are h_near long within r_near of the pad and grow
    to h_far away from it (None: h_near everywhere)."""

    def __init__(self, sections, soma_r_um, pad_xy_um=None, h_near=2.0, h_far=10.0, r_near=100.0,
                 ais_um=AIS_UM, gap_um=GAP_UM, n_soma=N_SOMA, r_min_um=0.15):
        P, R, area, kind, sec_of, path = [], [], [], [], [], []
        I, J, G = [], [], []

        def node(x, y, z, r, a, k, sec, s):
            P.append((x, y, z)); R.append(r); area.append(a); kind.append(k); sec_of.append(sec); path.append(s)
            return len(P) - 1

        def link(i, j, half_res):                                # half_res: sum of L / (pi r^2), 1/um
            I.append(i); J.append(j); G.append(1.0 / (RA_OHM_CM * half_res * 1e4) * 1e3)   # mS

        self.soma_nodes, hub = [], None
        if soma_r_um:
            zc = gap_um + soma_r_um
            hub = node(0, 0, zc, soma_r_um, 0.0, JUNCTION, -1, 0.0)
            for q in range(n_soma):
                zz = -soma_r_um + (q + 0.5) * 2 * soma_r_um / n_soma        # equal-area rings
                i = node(0, 0, zc + zz, np.sqrt(soma_r_um ** 2 - zz ** 2),
                         4 * np.pi * soma_r_um ** 2 / n_soma, SOMA, -1, 0.0)
                self.soma_nodes.append(i)
                link(hub, i, n_soma / (4 * np.pi * soma_r_um))              # spreading resistance, shared
        ends, base = {}, {}
        for m, sc in enumerate(sections):
            s, x, y = sc["s"], sc["xy"][:, 0], sc["xy"][:, 1]
            r = np.maximum(sc["r"], r_min_um)
            p = sc["parent"]
            s0 = base[p] if p != -1 and sections[p]["kind"] == sc["kind"] else 0.0
            # cut points
            cuts = [0.0]
            marks = []
            if sc["kind"] == AXON and ais_um is not None:
                marks = [v - s0 for v in ais_um if 0 < v - s0 < s[-1]]
            stops = marks + [s[-1]]
            for stop in stops:
                a0 = cuts[-1]
                pos, c = a0, [a0]
                while pos < stop - 1e-9:
                    if pad_xy_um is None:
                        h = h_near
                    else:
                        d = np.hypot(np.interp(pos, s, x) - pad_xy_um[0], np.interp(pos, s, y) - pad_xy_um[1])
                        h = h_near if d < r_near else min(h_far, h_near + (d - r_near) * 0.1)
                    pos += h
                    c.append(pos)
                c = np.array(c)
                c = a0 + (c - a0) * (stop - a0) / (c[-1] - a0)               # fit whole compartments
                cuts += list(c[1:])
            if p == -1:
                prev = hub
            else:
                prev = ends[p]
            prev_half = 0.0
            fine = np.r_[0, np.cumsum(np.diff(s) / (np.pi * 0.25 * (r[1:] + r[:-1]) ** 2))]
            surf = np.r_[0, np.cumsum(np.diff(s) * np.pi * (r[1:] + r[:-1]))]
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                mid = 0.5 * (c0 + c1)
                rm = np.interp(mid, s, r)
                k = sc["kind"]
                if k == AXON and ais_um is not None and ais_um[0] <= s0 + mid < ais_um[1]:
                    k = AIS
                i = node(np.interp(mid, s, x), np.interp(mid, s, y), gap_um + rm, rm,
                         np.interp(c1, s, surf) - np.interp(c0, s, surf), k, m, s0 + mid)
                ra = np.interp(mid, s, fine) - np.interp(c0, s, fine)
                if prev is not None:
                    link(prev, i, prev_half + ra)
                prev, prev_half = i, np.interp(c1, s, fine) - np.interp(mid, s, fine)
            rm = r[-1]
            e = node(x[-1], y[-1], gap_um + rm, rm, 0.0, JUNCTION, m, s0 + s[-1])
            link(prev, e, prev_half)
            ends[m], base[m] = e, s0 + s[-1]
        self.pos = np.array(P); self.r = np.array(R); self.area = np.array(area) * 1e-8       # cm^2
        self.kind = np.array(kind); self.section = np.array(sec_of); self.path = np.array(path)
        self.sections, self.n = sections, len(P)
        n = self.n
        I, J, G = np.array(I), np.array(J), np.array(G)
        W = coo_matrix((np.r_[G, G], (np.r_[I, J], np.r_[J, I])), shape=(n, n)).tocsr()
        self.lap = (W - diags([np.asarray(W.sum(1)).ravel()], [0])).tocsc()
        self.edges = np.column_stack([I, J])
        self.is_membrane = self.area > 0

    def potential(self, phi, pad_xy_um):
        """Outside potential (V per A) at every node. phi(points in m relative
        to the pad centre) is the field; soma rings are averaged around the ring."""
        q = self.pos.copy()
        q[:, 0] -= pad_xy_um[0]; q[:, 1] -= pad_xy_um[1]
        out = phi(q * 1e-6)
        if self.soma_nodes:
            th = (np.arange(24) + 0.5) * 2 * np.pi / 24
            for i in self.soma_nodes:
                ring = np.column_stack([q[i, 0] + self.r[i] * np.cos(th), q[i, 1] + self.r[i] * np.sin(th),
                                        np.full(24, q[i, 2])])
                out[i] = phi(ring * 1e-6).mean()
            # the hub is inside the cell: V is defined against this reference
        return out

    def axon_path_to(self, min_len_um):
        """Sections from the axon start to the farthest axon tip."""
        ax = [m for m, s in enumerate(self.sections) if s["kind"] == AXON]
        tip = max(ax, key=lambda m: self.path[self.section == m].max())
        chain = [tip]
        while self.sections[chain[-1]]["parent"] != -1 and self.sections[self.sections[chain[-1]]["parent"]]["kind"] == AXON:
            chain.append(self.sections[chain[-1]]["parent"])
        return chain[::-1]


class CellMembrane(MainenMembrane):
    """Mainen-Sejnowski channels with Na and Kv densities per compartment."""

    def __init__(self, kind, density=None):
        d = {**DENSITY, **(density or {}), JUNCTION: (0.0, 0.0)}
        na = np.array([d[k][0] for k in kind]); kv = np.array([d[k][1] for k in kind])
        rest = {}
        for a, b in set(zip(na, kv)):
            try:
                rest[(a, b)] = MainenMembrane(a, b).V_rest
            except ValueError:                       # no stable rest on its own; the rest of the cell holds it
                rest[(a, b)] = -70.0
        super().__init__(20.0, 0.0)
        self.gna, self.gkv = (na * 0.1 * self.tadj)[:, None], (kv * 0.1 * self.tadj)[:, None]
        self.V_rest = np.array([rest[(a, b)] for a, b in zip(na, kv)])[:, None]


class Simulator:
    """Same three-step splitting as neuron.Axon.run, on a Cell."""

    def __init__(self, cell, density=None, dt_ms=0.002, settle_ms=60.0):
        self.cell, self.mem = cell, CellMembrane(cell.kind, density)
        self.V0, self.g0 = self.mem.V_rest.copy(), self.mem.init_gates(self.mem.V_rest)
        for dt, T in ((0.02, settle_ms), (dt_ms, 1.0)):          # settle to rest: coarse, then at dt
            self._factor(dt)
            V, g = self._advance(self.V0, self.g0, int(round(T / dt)))
            self.drift = float(np.abs(V - self.V0).max())
            self.V0, self.g0 = V, g

    def _factor(self, dt):
        self.dt = dt
        self.cap = (self.cell.area * self.mem.C / dt)[:, None]
        self.lu = splu((diags([self.cap.ravel()], [0]) - self.cell.lap).tocsc())

    def _step(self, V, g, drive):
        self.mem.update_gates(V, g, self.dt)
        G, GE = self.mem.conductances(g)
        Cdt = self.mem.C / self.dt
        V = (Cdt * V + GE) / (Cdt + G)
        rhs = self.cap * V
        if drive is not None:
            rhs = rhs + drive
        V = self.lu.solve(rhs)
        return V

    def _advance(self, V, g, steps):
        V, g = V.copy(), [x.copy() for x in g]
        for _ in range(steps):
            V = self._step(V, g, None)
        return V, g

    def run(self, phi, i_unit, amps_V, t_end_ms, check=None, level_mV=0.0, until_ms=None, record_every=0):
        """phi: V per A at every node; i_unit: A per step for a 1 V pulse;
        amps_V: amplitudes run side by side. Returns fired flags (V > level at any
        check node by until_ms) and, if record_every, V (time, node, amp)."""
        amps = np.atleast_1d(np.asarray(amps_V, float))
        V = np.repeat(self.V0, len(amps), 1)
        g = [np.repeat(x, len(amps), 1) for x in self.g0]
        push = (self.cell.lap @ (phi * 1e3))[:, None] * amps[None, :]
        fired = np.zeros(len(amps), bool)
        out, times = [], []
        for s in range(int(round(t_end_ms / self.dt))):
            iu = i_unit[s] if s < len(i_unit) else 0.0
            V = self._step(V, g, push * iu if iu else None)
            t = (s + 1) * self.dt
            if check is not None and (until_ms is None or t <= until_ms + 1e-12):
                fired |= (V[check] > level_mV).any(0)
            if record_every and (s + 1) % record_every == 0:
                out.append(V.astype(np.float32)); times.append(t)
        return {"fired": fired, "V": np.array(out), "t_ms": np.array(times), "V_end": V}

    def threshold(self, phi, i_unit, t_end_ms, check, until_ms, lo=0.01, hi=3.0, width=8, rounds=3):
        """Lowest amplitude (V) that fires the check nodes, searched on a log
        scale: `width` amplitudes at once, `rounds` times (final step under 1%).
        Returns (threshold or nan, fired at 1.5x)."""
        a, b = np.log(lo), np.log(hi)
        grid = np.linspace(a, b, width)
        for k in range(rounds):
            f = self.run(phi, i_unit, np.exp(grid), t_end_ms, check, until_ms=until_ms)["fired"]
            if not f.any():
                return (np.nan, False) if k == 0 else (float(np.exp(b)), None)
            j = int(np.argmax(f))
            b = grid[j]
            if j:
                a = grid[j - 1]
            grid = np.linspace(a, b, width + 1)[1:]
        th = float(np.exp(b))
        ok = self.run(phi, i_unit, [1.5 * th], t_end_ms, check, until_ms=until_ms)["fired"][0]
        return th, bool(ok)

    def origin(self, phi, i_unit, amp_V, t_end_ms, gain_mV=50.0, record_every=1):
        """Where the spike starts. A strong pulse pushes the membrane above 0 mV
        by itself, spike or not, so 0 mV is not a fair test close to the pad. The
        cell is therefore run twice side by side, as is and with its sodium
        channels blocked during the pulse; the spike starts at the first membrane
        compartment that is more than gain_mV above its sodium-blocked twin.
        Returns {"node", "t_ms", "first_ms" (per node, inf = never), "V", "V_blocked"}."""
        full = self.mem.gna
        self.mem.gna = np.hstack([full, 0 * full])
        try:
            r = self.run(phi, i_unit, [amp_V, amp_V], t_end_ms, record_every=record_every)
        finally:
            self.mem.gna = full
        up = (r["V"][:, :, 0] - r["V"][:, :, 1]) > gain_mV
        first = np.where(up.any(0), r["t_ms"][up.argmax(0)], np.inf)
        first[~self.cell.is_membrane] = np.inf
        # among compartments crossing in the same step take the one furthest ahead
        k0 = int(up.any(1).argmax())
        lead = np.where(np.isfinite(first) & (first <= first.min()), r["V"][k0, :, 0] - r["V"][k0, :, 1], -np.inf)
        return {"node": int(lead.argmax()), "t_ms": float(first.min()), "first_ms": first,
                "V": r["V"][:, :, 0], "V_blocked": r["V"][:, :, 1], "times": r["t_ms"]}
