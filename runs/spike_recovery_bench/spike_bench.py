"""Shared pieces of the many-cell spike recovery benchmark (Dec 30, 2026;
EXPLORATORY). Real artifacts and real noise (Mena et al. 2017 retina data),
known spikes added on top, so the right answer is known.

Units: samples are 50 us; voltages are in the data file's own units.
Rules fixed before the first scoring run:
  - only repeats where the authors' algorithm finds no spike of any cell
    are used, so a known spike is never added to one that may hold a spike;
  - only the 22 currents up to 1.51 uA, where enough such repeats exist;
  - added spikes differ from the shape the detectors know: 0.7 to 1.0 of its
    height (the real cell 18 gave 0.69 to 0.91), 5% SD in duration, and a
    sub-sample time jitter of 0.05 ms SD;
  - a detection is right only within 0.5 ms of the true time; at the wrong
    time it counts as one false alarm and one miss;
  - electrodes: the cell's 4 strongest, never the stimulating one.
"""
import numpy as np

STIM = 403                                  # electrode 404
NLEV = 22
T = 55
LAGS = np.arange(-4, 24)
TOL = 10


def shifted(w, lag, n=T):
    out = np.zeros((w.shape[0], n))
    a, b = max(lag, 0), min(w.shape[1] + lag, n)
    out[:, a:b] = w[:, a - lag:b - lag]
    return out


class Shape:
    """A cell's known spike on its deciding electrodes, at every allowed lag."""
    def __init__(self, w):                  # w: (4 electrodes, 71)
        self.w = w
        self.trough = int(w[0].argmin())
        self.W = np.array([shifted(w, l).ravel() for l in LAGS])
        self.en = (self.W ** 2).sum(1)
        self.half = 0.5 * w[0].min()        # half the known peak (negative)

    def matched(self, R):
        """R: (n, 4, T) artifact-subtracted. Returns (spike?, trough sample, size)."""
        z = R.reshape(len(R), -1) @ self.W.T / np.sqrt(self.en)
        b = z.argmax(1)
        s = z[np.arange(len(R)), b] / np.sqrt(self.en[b])
        return s > 0.5, LAGS[b] + self.trough, s

    def halfheight(self, R):
        """Simple detector: deepest point on the strongest electrode past half height."""
        lo, hi = LAGS[0] + self.trough, LAGS[-1] + self.trough + 1
        seg = R[:, 0, lo:hi]
        return seg.min(1) < self.half, seg.argmin(1) + lo, seg.min(1)


def make_spike(w, t_trough, size, stretch):
    """The known shape with a changed height, duration and (real-valued) time."""
    k = int(w[0].argmin())
    src = (np.arange(T) - t_trough) / stretch + k
    x = np.arange(w.shape[1])
    return size * np.array([np.interp(src, x, r, left=0, right=0) for r in w])


def coords():
    """x, y of the 512 electrodes, from the authors' getElectrodeCoords.m via positions.npy."""
    return np.load("positions.npy")


def move(tpl, P, to):
    """The whole spike shape (512, 71) moved so its strongest electrode is `to`."""
    frm = int(np.abs(tpl).max(1).argmax())
    v = P[to] - P[frm]
    D = np.linalg.norm(P[:, None] - (P[None] + v), axis=2)     # target e <- source s
    s = D.argmin(1)
    out = tpl[s].copy()
    out[D[np.arange(len(P)), s] > 5] = 0
    return out


def pick(tpl, n=4):
    o = np.argsort(-np.abs(tpl).max(1))
    return o[o != STIM][:n]


def curve(rng, amps):
    """Chance of firing at each current: 50% point between 0.58 and 1.01 uA,
    10-90% range about as wide as real cell 18 (1.2 to 1.8 uA)."""
    mid = amps[rng.integers(11, 18)]
    return 1 / (1 + (mid / amps[:NLEV]) ** 11)


def score(found, t, truth, t_true):
    ok = found & truth & (np.abs(t - t_true) <= TOL)
    return np.array([ok.sum(), (found & ~ok).sum(), (truth & ~ok).sum(),
                     (~truth).sum(), (found & ~truth).sum()], float), np.abs(t - t_true)[ok] * .05


def f1(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)


# --- artifact estimates from N calibration pulses at each current -------------

def quiet_only(X, sh, iters=20):
    """Fried / Cai recipe: average the pulses that show no spike, repeat."""
    s = sh.matched(X - X.mean(0))[2]
    q = np.argsort(s)[:max(len(X) // 4, 2)]
    prev = None
    for _ in range(iters):
        spk = sh.matched(X - X[q].mean(0))[0]
        if prev is not None and np.array_equal(spk, prev):
            break
        prev = spk
        if (~spk).sum() >= 2:
            q = np.flatnonzero(~spk)
    return X[q].mean(0), (~spk).sum()


def artifacts(cal, amps, sh, scale=True):
    """Our estimate, current by current. cal: list of (N, 4, T). Spike-free pulses
    are found with the last spike-free artifact scaled by current; with fewer than
    2 of them the scaled artifact itself is used."""
    ref, out = None, []
    for X, I in zip(cal, amps):
        if ref is None:
            a, n = quiet_only(X, sh)
            if n >= 2:
                ref = (a, I)
            out.append(a); continue
        g = ref[0] * (I / ref[1] if scale else 1.0)
        q = ~sh.matched(X - g)[0]
        if q.sum() >= 2:
            a = X[q].mean(0); ref = (a, I)
        else:
            a = g
        out.append(a)
    return out
