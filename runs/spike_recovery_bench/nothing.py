"""Baseline: no artifact removal at all. Same pulses as jump.py style; injected chance 0.5; real cell 18."""
import paths
import sys,json; 
import numpy as np, spike_bench as b
from jump import *
from multiprocessing import Pool
def go(a):
    c,e=a; tpl=b.move(TM[c],P,e) if e>=0 else TM[c]; el=b.pick(tpl) if e!=b.STIM else np.argsort(-np.abs(tpl).max(1))[:4]; sh=b.Shape(tpl[el]); rng=np.random.default_rng([c,e+1,11]); K=np.zeros((2,22,5));ra=np.zeros((22,2))
    for t in range(22):
        Y=TR[t][CL[t]][:,el].copy();A=Y.mean(0);lo=sh.trough-4
        ra[t]=np.abs(A[0]).max()/-tpl[el[0]].min(), abs(sh.matched(A[None])[2][0])
        f=rng.random(len(Y))<.5;tt=rng.uniform(9,22)+rng.normal(0,1,len(Y))
        for i in np.flatnonzero(f): Y[i]+=b.make_spike(tpl[el],tt[i],rng.uniform(.7,1),1+.05*rng.normal())
        for m,d in enumerate((sh.matched,sh.halfheight)):
            s,l,_=d(Y);K[m,t]=b.score(s,l,f,tt)[0]
    return K,ra
if __name__=='__main__':
    out={}
    with Pool(4) as p:
        for kind,pl in(('own',[-1]),('near',NEAR),('onstim',[403])):
            r=p.map(go,[(c,e) for c in range(24) for e in pl]);K=np.array([x[0] for x in r]).sum(0);ra=np.array([x[1] for x in r])
            out[kind]=dict(matched=b.f1(K[0]).round(3).tolist(),half=b.f1(K[1]).round(3).tolist(),all_matched=float(b.f1(K[0].sum(0))),all_half=float(b.f1(K[1].sum(0))),artifact_over_spike_median=np.median(ra[:,:,0],0).round(2).tolist(),artifact_fitted_size_max=np.max(ra[:,:,1],0).round(2).tolist())
            print(kind,out[kind])
    t0=TM[17];el=b.pick(t0);sh=b.Shape(t0[el]);tr=int(t0[el[0]].argmin());q=[]
    for t in range(29):
        f=S[17,t]>1;q.append([b.score(*d(TR[t][:,el])[:2],f,S[17,t]+tr-12)[0] for d in(sh.matched,sh.halfheight)])
    q=np.array(q);out['cell18']=dict(all_matched=float(b.f1(q[:,0].sum(0))),all_half=float(b.f1(q[:,1].sum(0))),matched=b.f1(q[15:,0]).round(3).tolist(),counts=q[:,0].sum(0).tolist());print(out['cell18'])
    json.dump(out,open('out/nothing.json','w'),indent=1)
