"""Real artifacts from the stimulating electrode, enlarged: does scaling with current help once the artifact is big?
Same hardware range, one calibration current (10 pulses), jumps of 1.05x to 3.6x. Known spikes, firing chance 0.5. Post hoc."""
import paths
import sys,json; 
from jump import *
GAIN=[1,2,3,5,10,20,50]
def go(c):
    tpl=b.move(TM[c],P,403);el=np.argsort(-np.abs(tpl).max(1))[:4];sh=b.Shape(tpl[el]);rng=np.random.default_rng([c,51]);pk=-tpl[el[0]].min()
    K=np.zeros((7,2,5));rt=np.zeros(7);n=0
    for r in range(4,18):
        q=TR[r][CL[r]][:,el];A=q[rng.permutation(len(q))[:10]].mean(0)
        for t in range(r+1,18):
            Y=TR[t][CL[t]][:,el];T0=Y.mean(0);N=Y-T0;f=rng.random(len(Y))<.5;tt=rng.uniform(9,22)+rng.normal(0,1,len(Y));Z=np.zeros_like(Y)
            for i in np.flatnonzero(f): Z[i]=b.make_spike(tpl[el],tt[i],rng.uniform(.7,1),1+.05*rng.normal())
            for g,G in enumerate(GAIN):
                rt[g]+=G*np.abs(T0[0]).max()/pk
                for m,k in enumerate((amps[t]/amps[r],1.)): K[g,m]+=b.score(*sh.matched(N+Z+G*(T0-k*A))[:2],f,tt)[0]
            n+=1
    return K,rt/n
if __name__=='__main__':
    with Pool(4) as p:r=p.map(go,range(24))
    K=np.array([x[0] for x in r]);R=np.array([x[1] for x in r]);F=b.f1(K);out=[]
    for g,G in enumerate(GAIN):
        d=F[:,g,0]-F[:,g,1];o=dict(gain=G,median_ratio=round(float(np.median(R[:,g])),1),scaled=round(float(b.f1(K[:,g].sum(0))[0]),3),unscaled=round(float(b.f1(K[:,g].sum(0))[1]),3),better=int((d>0).sum()),worse=int((d<0).sum()),p=float(wilcoxon(d).pvalue));out.append(o);print(o)
    json.dump(out,open('out/enlarge.json','w'),indent=1)
