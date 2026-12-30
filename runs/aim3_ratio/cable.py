"""Fast copy of the repo's axon model (src/neuron.py + aim3_setup.make_ais_axon): same
Mainen-Sejnowski 37 C channels and time stepping, but uneven compartments (small near the pad)
and compiled, so thousands of neurons can be run.  Units mV, ms, uA/cm2, mS/cm2, uF/cm2, cm."""
import sys, numpy as np, numba as nb
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO/"src"))
from neuron import MainenMembrane
VMIN, VMAX, DV = -400.0, 600.0, 0.05
M0 = MainenMembrane(8000.0)

def tables(dt):
    V = np.arange(VMIN, VMAX+DV, DV)
    mi, mt, hi, ht = M0._na(V); ni, nt = M0._kv(V)
    T = [mi, np.exp(-dt/mt), hi, np.exp(-dt/ht), ni, np.exp(-dt/nt)]
    return np.ascontiguousarray(np.stack(T, 1))
_T = {}
def T(dt):
    if dt not in _T: _T[dt] = tables(dt)
    return _T[dt]

def grid(s_pad_um, L=1000.0, fine=0.25, half=15.0, grow=1.08, dmax=3.0, ends=()):
    """cell edges (um) with fine cells around the pad and moderate ones over the AIS."""
    def h_at(s):
        d = max(0.0, abs(s-s_pad_um)-half); h = fine + d*(grow-1)
        return min(h, dmax)
    e = [s_pad_um]
    while e[-1] < L: e.append(e[-1]+h_at(e[-1]))
    r = np.array(e); r = s_pad_um + (r-s_pad_um)*(L-s_pad_um)/(r[-1]-s_pad_um)
    e = [s_pad_um]
    while e[-1] > 0: e.append(e[-1]-h_at(e[-1]))
    l = np.array(e); l = s_pad_um - (s_pad_um-l)*s_pad_um/(s_pad_um-l[-1])
    return np.concatenate([l[::-1], r[1:]])

@nb.njit(cache=True, fastmath=True)
def _run(V, m, h, n, gna, gk, C, dt, lo, up, dg, cp, drive, iu, amp, chk, lev, nsteps, tab, stop, vmax_at):
    N = V.size; Cdt = C/dt; fired = False; NT = tab.shape[0]-2; d = np.empty(N)
    tfire = -1.0
    for s in range(nsteps):
        a = amp*iu[s] if s < iu.size else 0.0
        for i in range(N):
            x = (V[i]-VMIN)/DV
            if x < 0: x = 0.0
            if x > NT: x = float(NT)
            j = int(x); f = x-j
            if j > NT: j = NT
            t = tab[j]; u = tab[j+1]
            q = t[0]+f*(u[0]-t[0]); m[i] = q+(m[i]-q)*(t[1]+f*(u[1]-t[1]))
            q = t[2]+f*(u[2]-t[2]); h[i] = q+(h[i]-q)*(t[3]+f*(u[3]-t[3]))
            q = t[4]+f*(u[4]-t[4]); n[i] = q+(n[i]-q)*(t[5]+f*(u[5]-t[5]))
            G1 = gna[i]*m[i]*m[i]*m[i]*h[i]; G2 = gk*n[i]; gl = 1/30.0
            d[i] = Cdt*(Cdt*V[i]+G1*60.0-G2*90.0-gl*70.0)/(Cdt+G1+G2+gl) + a*drive[i]
        d[0] = d[0]/dg[0]
        for i in range(1, N):
            d[i] = (d[i]-lo[i]*d[i-1])/(dg[i]-lo[i]*cp[i-1])
        V[N-1] = d[N-1]
        for i in range(N-2, -1, -1): V[i] = d[i]-cp[i]*V[i+1]
        for i in range(N):
            if V[i] > vmax_at[i]: vmax_at[i] = V[i]
        if stop and s > 700 and s % 50 == 0:        # response has died out: stop early
            mx = -1e9
            for i in range(N):
                if V[i] > mx: mx = V[i]
            if mx < -62.0: return fired, tfire
        if V[chk] > lev:
            if not fired: tfire = (s+1)*dt
            fired = True
            if stop: return fired, tfire
    return fired, tfire

class Neuron:
    def __init__(self, d_um=1.0, Ra=150.0, Cm=0.75, gax=8000.0, gais=30000.0, ais=(5.0, 45.0), s_pad=26.0,
                 dt=0.001, L=1000.0, edges=None, **g):
        e = grid(s_pad, L, **g) if edges is None else edges
        self.e, self.s, w = e, (e[1:]+e[:-1])/2, np.diff(e)*1e-4
        N = self.N = len(w); self.dt, self.C = dt, Cm; c = np.diff(self.s)*1e-4
        K = d_um*1e-4/(4*Ra)*1e3
        self.r = np.r_[K/(c*w[:-1]), 0]; self.l = np.r_[0, K/(c*w[1:])]
        self.gna = np.full(N, gax)
        if ais is not None:                      # exact overlap of each cell with the AIS
            ov = np.clip(np.minimum(e[1:], ais[1])-np.maximum(e[:-1], ais[0]), 0, None)/np.diff(e)
            self.gna = gax+(gais-gax)*ov
        self.gna = self.gna*0.1*M0.tadj; self.gk = M0.gkv
        self.lo, self.up = -self.l, -self.r; self.dg = Cm/dt + self.l + self.r
        cp = np.zeros(N); cp[0] = self.up[0]/self.dg[0]
        for i in range(1, N): cp[i] = self.up[i]/(self.dg[i]-self.lo[i]*cp[i-1])
        self.cp = cp; self.chk = int(np.searchsorted(self.s, s_pad+500.0)); self.V0 = None
        self.settle()
    def settle(self, t=40.0):
        V = np.full(self.N, -70.0); mi, _, hi, _ = M0._na(V); ni, _ = M0._kv(V)
        st = [V, mi, hi, ni]; vm = np.full(self.N, -1e9)
        z = np.zeros(self.N)
        f, _ = _run(*st, self.gna, self.gk, self.C, self.dt, self.lo, self.up, self.dg, self.cp, z, np.zeros(1), 0.0,
                 self.chk, 0.0, int(t/self.dt), T(self.dt), False, vm)
        self.st = st; self.rest = V.copy()
        v1 = V.copy(); s2 = [a.copy() for a in st]; vm[:] = -1e9
        _run(*s2, self.gna, self.gk, self.C, self.dt, self.lo, self.up, self.dg, self.cp, z, np.zeros(1), 0.0,
                 self.chk, 0.0, int(20/self.dt), T(self.dt), False, vm)
        self.spont = bool(vm.max() > -20); self.drift = float(np.abs(s2[0]-v1).max())
    def drive(self, phi):
        """axial push from the field (phi V/A along the axon -> mV per A)"""
        p = np.asarray(phi)*1e3; D = np.diff(p); o = np.zeros(self.N)
        o[:-1] += self.r[:-1]*D; o[1:] -= self.l[1:]*D
        return o
    def fires(self, dr, iu, amp, t_end, lev=0.0, stop=True):
        st = [a.copy() for a in self.st]; vm = np.full(self.N, -1e9)
        f, t = _run(*st, self.gna, self.gk, self.C, self.dt, self.lo, self.up, self.dg, self.cp, dr, iu, amp, self.chk,
                    lev, int(round(t_end/self.dt)), T(self.dt), stop, vm)
        self.vm = vm; self.t = t
        return f
    def threshold(self, phi, iu, t_end, hi=3.0, rel=0.002, start=0.1):
        """volts; NaN if 'hi' does not fire. Brackets from below so the LOWEST threshold is found."""
        dr = self.drive(phi); a, b = 0.0, start/16
        while not self.fires(dr, iu, b, t_end):
            a, b = b, b*1.4
            if b > hi*1.4: return np.nan
        while b-a > rel*b:
            c = (a+b)/2
            if self.fires(dr, iu, c, t_end): b = c
            else: a = c
        return b if b <= hi else np.nan
