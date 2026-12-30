"""Does the leftover-size rule predict F1 when the template error is REAL (scaling / carrying between measured currents,
stimulating electrode)? Also the per-current F1 of every method there, and real scaling errors."""
import paths
import sys,json; 
import numpy as np, spike_bench as b
from jump import *
g=[];F=[];er=[];rt=[]
for c in range(24):
    tpl=b.move(TM[c],P,403);el=np.argsort(-np.abs(tpl).max(1))[:4];sh=b.Shape(tpl[el]);rng=np.random.default_rng([c,31]);pk=-tpl[el[0]].min()
    for r in range(3,21):
        q=TR[r][CL[r]][:,el];A=q[rng.permutation(len(q))[:10]].mean(0)
        for t in range(r+1,22):
            Y=TR[t][CL[t]][:,el].copy();T0=Y.mean(0);f=rng.random(len(Y))<.5;tt=rng.uniform(9,22)+rng.normal(0,1,len(Y))
            for i in np.flatnonzero(f): Y[i]+=b.make_spike(tpl[el],tt[i],rng.uniform(.7,1),1+.05*rng.normal())
            for m,k in enumerate((amps[t]/amps[r],1.,0.)):
                R=T0-k*A;g.append(max(sh.matched(np.array([R,-R]))[2]));F.append(float(b.f1(b.score(*sh.matched(Y-k*A)[:2],f,tt)[0])));er.append((m,seg(r)==seg(t),np.linalg.norm(R[0])/np.linalg.norm(T0[0]),amps[t]/amps[r]));rt.append(np.abs(T0[0]).max()/pk)
g=np.array(g);F=np.array(F);er=np.array(er);out={}
print('real errors: leftover size bins -> F1');
for lo,hi in zip([0,.1,.2,.3,.5,1],[.1,.2,.3,.5,1,99]):
    m=(g>=lo)&(g<hi);out[f'{lo}-{hi}']=dict(n=int(m.sum()),median=float(np.median(F[m])),p5=float(np.percentile(F[m],5)));print(lo,hi,out[f'{lo}-{hi}'])
for m,n in enumerate(('scaled','unscaled','none')):
    for s in(1,0):
        q=(er[:,0]==m)&(er[:,1]==s);e=np.percentile(er[q,2],[25,50,75]).round(3).tolist();out[f'{n} error same_range={s}']=e;print(n,'same range' if s else 'across 1.1',e)
np.savez('out/rule.npz',g=g,F=F,er=er,rt=rt);json.dump(out,open('out/rule.json','w'),indent=1)
z=np.load('out/bench_onstim.npz');K=z['cnt'].sum(0)[2]
print('on-stim N=10 F1 by current');[print(f'{n:12s}',b.f1(K[i]).round(2)) for i,n in enumerate(z['M'])]
v=np.load('out/map.npz')['var'];np.set_printoptions(precision=4,suppress=True);print(v.T)
