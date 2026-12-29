"""Matched-filter spike detection (Fried's suggestion; Cai et al. 2011, 2013).

A spike of known shape w in white noise of SD sigma is best detected by
    z(t) = sum_j x(t + j) w(j) / (sigma sqrt(sum_j w(j)^2)),
which has SD 1 when no spike is present. Samples the amplifier could not
record are left out of both sums. The best fit is subtracted and the search
repeats, so a spike's own side lobes are not counted as further spikes. As
in Cai 2011 (large vs small peaks), a match counts only if its fitted size
is plausible: 0.5 to 1.5 times the template.
"""
import numpy as np

PRE, POST_S = 8, 20                 # template: 0.4 ms before to 1 ms after the trough
DEAD = 20                           # 1 ms at 20 kHz


def learn_templates(snippets, sigma, k=5.0, min_spikes=10):
    """snippets: per electrode (n_spikes, n_samples), one spontaneous spike each.
    Returns ((n_el, L) templates in volts, number with their own template)."""
    L = PRE + POST_S
    out = np.full((len(snippets), L), np.nan)
    size = np.zeros(len(snippets))
    for e, y in enumerate(snippets):
        tr = np.argmin(y, 1)
        ok = (y[np.arange(len(y)), tr] < -k * sigma[e]) & (tr >= PRE) & (tr + POST_S <= y.shape[1])
        size[e] = np.median(-y.min(1))
        if ok.sum() >= min_spikes:
            out[e] = np.mean([y[i, tr[i] - PRE:tr[i] + POST_S] for i in np.flatnonzero(ok)], 0)
    own = np.isfinite(out[:, 0])
    if own.any():
        shape = np.mean(out[own] / -out[own].min(1, keepdims=True), 0)
        out[~own] = shape * size[~own, None]
    return out, int(own.sum())


def matched_score(x, usable, sigma, w):
    """z and fitted size for every trough position. x, usable: (n_el, n)."""
    n_el, n = x.shape
    L = w.shape[1]
    X = np.pad(np.where(usable, x, 0.0), ((0, 0), (PRE, L)))
    U = np.pad(usable.astype(float), ((0, 0), (PRE, L)))
    num = np.zeros((n_el, n)); en = np.zeros((n_el, n))
    for j in range(L):
        num += X[:, j:j + n] * w[:, [j]]
        en += U[:, j:j + n] * w[:, [j]] ** 2
    full = np.sum(w ** 2, 1, keepdims=True)
    good = en > 0.5 * full
    en = np.where(good, en, 1.0)
    z = np.where(good, num / (np.sqrt(en) * sigma[:, None]), -np.inf)
    return z, np.where(good, num / en, 0.0)


def detect_matched(x, usable, sigma, w, k, size_range=(0.5, 1.5), max_iter=6):
    """(electrode, trough sample) of matched spikes."""
    x = x.copy()
    n_el, n = x.shape
    L = w.shape[1]
    allowed = np.ones((n_el, n), bool)
    E, S = [], []
    live = np.arange(n_el)
    for _ in range(max_iter):
        z, a = matched_score(x[live], usable[live], sigma[live], w[live])
        z = np.where(allowed[live] & (a >= size_range[0]) & (a <= size_range[1]), z, -np.inf)
        s = np.argmax(z, 1)
        r = np.arange(len(live))
        hit = z[r, s] > k
        if not hit.any():
            break
        for i in np.flatnonzero(hit):
            e, t = live[i], s[i]
            E.append(e); S.append(t)
            lo, hi = max(t - PRE, 0), min(t - PRE + L, n)
            x[e, lo:hi] -= a[i, t] * w[e, lo - (t - PRE):hi - (t - PRE)]
            allowed[e, max(t - DEAD // 2, 0):t + DEAD // 2 + 1] = False
        live = live[hit]
    return np.array(E, int), np.array(S, int)


def detect_threshold_deadtime(x, usable, sigma, k):
    """Threshold crossings, deepest first, with a 1 ms dead time."""
    from recovery import detect_fast
    e, s = detect_fast(x, usable, sigma, k)
    order = np.argsort(x[e, s] / sigma[e]) if len(e) else np.zeros(0, int)
    taken = {}
    E, S = [], []
    for i in order:
        if all(abs(s[i] - q) > DEAD for q in taken.get(e[i], [])):
            taken.setdefault(e[i], []).append(s[i]); E.append(e[i]); S.append(s[i])
    return np.array(E, int), np.array(S, int)
