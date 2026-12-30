"""One calibration current, then a jump up. Does scaling the artifact with current help? N = 10 calibration pulses.
Injected spikes (firing chance 0.5) beside / on the stimulating electrode, and real cell 18. Post hoc (Dec 30)."""
import paths
import sys,json; 
import numpy as np, spike_bench as b
from multiprocessing import Pool
from scipy.io import loadmat
from scipy.stats import wilcoxon
amps=np.ravel(loadmat(paths.MENA,variable_names=['listAmps'])['listAmps'])
TR=np.load('TR.npy').astype(float);TM=np.load('T.npy').astype(float);P=b.coords();CL=np.load('clean.npy');S=loadmat('authors_real.mat')['S']
NEAR=[402,404,395,411,396,412]
def seg(j): return 0 if j<3 else 1 if j<18 else 2       # hardware ranges (authors' breakpoints)
def one(a):
    c,e=a; tpl=b.move(TM[c],P,e); el=b.pick(tpl) if e!=b.STIM else np.argsort(-np.abs(tpl).max(1))[:4]; sh=b.Shape(tpl[el]); rng=np.random.default_rng([c,e,9])
    K=np.zeros((22,22,2,5))
    for r in range(3,22):
        q=TR[r][CL[r]][:,el]; A=q[rng.permutation(len(q))[:10]].mean(0)
        for t in range(r+1,22):
            Y=TR[t][CL[t]][:,el].copy();f=rng.random(len(Y))<.5;tt=rng.uniform(9,22)+rng.normal(0,1,len(Y))
            for i in np.flatnonzero(f): Y[i]+=b.make_spike(tpl[el],tt[i],rng.uniform(.7,1),1+.05*rng.normal())
            for m,g in enumerate((amps[t]/amps[r],1.)):
                s,l,_=sh.matched(Y-g*A);K[r,t,m]=b.score(s,l,f,tt)[0]
    return K
if __name__=='__main__':
    out={}
    ed=[1.0,1.25,1.5,2,2.5,3.5,6]
    R=amps[:22][None]/amps[:22][:,None]
    same=np.array([[seg(i)==seg(j) for j in range(22)] for i in range(22)]);up=np.array([[3<=i<j for j in range(22)] for i in range(22)])
    with Pool(4) as p:
        for kind,pl in(('near',NEAR),('onstim',[403])):
            res=np.array(p.map(one,[(c,e) for c in range(24) for e in pl],chunksize=1)).reshape(24,len(pl),22,22,2,5).sum(1)
            for nm,mask in(('same hardware range',same&up),('across the 1.1 uA range change',~same&up)):
                rows=[]
                for lo,hi in zip(ed,ed[1:]):
                    M=mask&(R>=lo)&(R<hi)
                    if not M.any(): continue
                    k=res[:,M].sum(1);F=b.f1(k);d=F[:,0]-F[:,1]
                    rows.append(dict(jump=f'{lo}-{hi}x',scaled=round(float(b.f1(k.sum(0))[0]),3),unscaled=round(float(b.f1(k.sum(0))[1]),3),shapes_better=int((d>0).sum()),shapes_worse=int((d<0).sum()),p=float(wilcoxon(d).pvalue) if (d!=0).any() else 1.))
                out[f'{kind}, {nm}']=rows; print(kind,nm);[print('  ',r) for r in rows]
    t0=TM[17];el=b.pick(t0);sh=b.Shape(t0[el]);tr=int(t0[el[0]].argmin());rows=[]
    for r in range(3,16):
        A=TR[r][:10][:,el].mean(0)
        for t in range(19,29):
            f=S[17,t]>1
            for m,g in enumerate((amps[t]/amps[r],1.)):
                s,l,_=sh.matched(TR[t][:,el]-g*A);k=b.score(s,l,f,S[17,t]+tr-12)[0];rows.append((amps[t]/amps[r],m,*k))
    rows=np.array(rows);out['real cell 18, across the range change']=[]
    for lo,hi in zip([1.25,2,3,4,6],[2,3,4,6,10.]):
        q=[(rows[:,0]>=lo)&(rows[:,0]<hi)&(rows[:,1]==m) for m in(0,1)]
        x=dict(jump=f'{lo}-{hi}x',scaled=round(float(b.f1(rows[q[0],2:].sum(0))),3),unscaled=round(float(b.f1(rows[q[1],2:].sum(0))),3));out['real cell 18, across the range change'].append(x);print(x)
    json.dump(out,open('out/jump.json','w'),indent=1)
