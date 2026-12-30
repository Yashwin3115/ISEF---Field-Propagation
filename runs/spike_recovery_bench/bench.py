"""N-calibration-pulse benchmark. python bench.py own|near|onstim"""
import paths
import sys, json
from multiprocessing import Pool

import numpy as np
import spike_bench as b
from scipy.io import loadmat
TR = np.load('TR.npy').astype(float); TM = np.load('T.npy').astype(float); P = b.coords()
CL = np.load('clean.npy'); amps = np.ravel(loadmat(paths.MENA, variable_names=['listAmps'])['listAmps'])
NEAR = [402, 404, 395, 411, 396, 412]
NS = [3, 5, 10, 20]
M = ['tmpl+half', 'tmpl+mf', 'quiet+mf', 'carry+mf', 'scaled+mf', 'scaled+half', 'perfect+mf']
KIND = sys.argv[1]
REP = {'own': 10, 'near': 3, 'onstim': 10}[KIND]

def one(a):
    c, place = a
    tpl = TM[c] if place is None else b.move(TM[c], P, place)
    el = b.pick(tpl) if place != b.STIM else np.argsort(-np.abs(tpl).max(1))[:4]
    sh = b.Shape(tpl[el]); rng = np.random.default_rng([c, 0 if place is None else place + 1])
    cnt = np.zeros((len(NS), len(M), b.NLEV, 5)); err = []; ps = np.zeros((REP, b.NLEV)); byp = np.zeros((len(NS), len(M), 5, 5))
    for r in range(REP):
        p = b.curve(rng, amps); lat = rng.uniform(9, 22)       # trough 0.45 to 1.1 ms after recording start
        X, tr, tt = [], [], []
        for j in range(b.NLEV):
            Y = TR[j][CL[j]][:, el]; Y = Y[rng.permutation(len(Y))].copy()
            f = rng.random(len(Y)) < p[j]; t = lat + rng.normal(0, 1, len(Y))
            for i in np.flatnonzero(f):
                Y[i] += b.make_spike(tpl[el], t[i], rng.uniform(.7, 1.), 1 + .05 * rng.normal())
            X.append(Y); tr.append(f); tt.append(t)
        base = [TR[j][CL[j]][:, el].mean(0) for j in range(b.NLEV)]     # true artifact (not available in real life)
        for n, N in enumerate(NS):
            cal = [x[:N] for x in X]
            A = {'tmpl': [x.mean(0) for x in cal], 'quiet': [b.quiet_only(x, sh)[0] for x in cal],
                 'scaled': b.artifacts(cal, amps, sh), 'carry': b.artifacts(cal, amps, sh, False), 'perfect': base}
            for j in range(b.NLEV):
                for m, name in enumerate(M):
                    e, d = name.split('+'); R = X[j][20:] - A[e][j]     # same test pulses for every N
                    s, t, _ = (sh.matched if d == 'mf' else sh.halfheight)(R)
                    k, er = b.score(s, t, tr[j][20:], tt[j][20:])
                    cnt[n, m, j] += k; byp[n, m, min(int(p[j] * 5), 4)] += k
                    if name == 'scaled+mf' and N == 10: err += er.tolist()
    return cnt, byp, err

if __name__ == '__main__':
    jobs = [(c, None) for c in range(24)] if KIND == 'own' else [(c, e) for c in range(24) for e in (NEAR if KIND == 'near' else [b.STIM])]
    with Pool(4) as q: res = q.map(one, jobs, chunksize=1)
    C = np.array([r[0] for r in res]); B = np.array([r[1] for r in res])
    np.savez(f'out/bench_{KIND}.npz', cnt=C, byp=B, cell=[j[0] for j in jobs], err=np.concatenate([r[2] for r in res]), M=M, NS=NS, amps=amps[:22])
    tot = C.sum((0, 3)); print(KIND, 'F1 rows N', NS)
    for m, n in enumerate(M):
        k = tot[:, m]; print(f'{n:12s}', b.f1(k).round(3), 'prec', (k[:, 0] / (k[:, 0] + k[:, 1])).round(3), 'rec', (k[:, 0] / (k[:, 0] + k[:, 2])).round(3), 'false/quiet pulse', (k[:, 4] / k[:, 3]).round(4))
    print('N=10 F1 by firing chance 0-.2..1'); [print(f'{n:12s}', b.f1(B.sum(0)[2, m]).round(2)) for m, n in enumerate(M)]
