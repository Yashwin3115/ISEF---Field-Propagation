import json,numpy as np
D=[r for k in range(4) for r in json.load(open(f'filt_{k}.json'))]; print(len(D),'nan',sum(not np.isfinite(r['sim']) for r in D)); D=[r for r in D if np.isfinite(r['sim'])]
def s(D,l):
    if not D: return
    v=np.array([r['volt']/r['sim']-1 for r in D]); f=np.array([r['filt']/r['sim']-1 for r in D]); print(f"{l:28s} n={len(D):3d} voltage med|e| {np.median(abs(v)):.3f} bias {np.median(v):+.3f} max {abs(v).max():.2f} | filter {np.median(abs(f)):.3f} {np.median(f):+.3f} {abs(f).max():.2f} | filter closer {np.mean(abs(f)<abs(v)):.2f}")
s(D,'all')
for d in (.2,1.): s([r for r in D if r['d']==d],f'd {d}')
for w,q in (('small',lambda a:a<6),('wide',lambda a:a>6)):
    s([r for r in D if q(r['a'])],w)
    for d in (.2,1.):
        for T in (.05,.2,1.): s([r for r in D if q(r['a']) and r['T']==T and r['d']==d],f'{w} d{d} T{T}')
W=[r for r in D if r['a']>6]
for l,S in (('all',D),('wide',W),('ratio>1.1',[r for r in D if r['sim']>1.1])):
    b=np.mean([r['volt']*.97<=r['sim']<=r['filt']*1.03 for r in S]); print(l,len(S),'sim at or below filter (3%)',np.mean([r['sim']<=r['filt']*1.03 for r in S]),'inside the pair (3%)',b)
for r in sorted(W,key=lambda r:(r['a'],r['z'],r['d'],r['T'])): print(r['a'],r['z'],r['d'],r['T'],*(round(r[k],2) for k in ('volt','sim','filt')))
