"""When can a spike be recovered? HYBRID: real spike shapes (24 cells), real noise, and the artifact shape
measured on the stimulating electrode and its neighbours (2 currents: 1.01 and 1.51 uA), enlarged or shrunk.
Firing chance 0.5. Detector: matched filter, fitted size > 0.5. Rule being tested:
  leftover artifact matters only through the size it is fitted as:  g = error x ratio x overlap;  safe if |g| < 0.2."""
import paths
import sys,json; 
import numpy as np, spike_bench as b
from multiprocessing import Pool
TR=np.load('TR.npy').astype(float);TM=np.load('T.npy').astype(float);P=b.coords();CL=np.load('clean.npy')
RAT=np.array([1,3,10,30,100,300,1000,3000.]);EPS=np.array([1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1])
NOI=np.array([1,2,3,4,6,8.]);NC=np.array([1,2,3,5,10,20,50]);LOST=np.arange(0,31,3);LAT=np.arange(8,32,3)
def one(c):
    tpl=b.move(TM[c],P,403);el=np.argsort(-np.abs(tpl).max(1))[:4];w=tpl[el];sh=b.Shape(w);pk=-w[0].min();rng=np.random.default_rng([77,c])
    BG=np.concatenate([TR[j][CL[j]][:,el]-TR[j][CL[j]][:,el].mean(0) for j in range(3)])          # real noise
    BG=BG-0; n=len(BG)
    arts=[TR[j][CL[j]][:,el].mean(0) for j in(17,21)];arts=[a/np.abs(a[0]).max() for a in arts]
    def spikes(lat=None):
        f=rng.random(n)<.5;t=(rng.uniform(9,22) if lat is None else lat)+rng.normal(0,1,n);Y=np.zeros((n,4,55))
        for i in np.flatnonzero(f): Y[i]=b.make_spike(w,t[i],rng.uniform(.7,1),1+.05*rng.normal())
        return Y,f,t
    M1=np.zeros((2,len(RAT),len(EPS),5));G=np.zeros((2,len(RAT),len(EPS)))
    for a in range(2):
        for i,R in enumerate(RAT):
            for k,e in enumerate(EPS):
                Y,f,t=spikes();sg=rng.choice([-1,1],n)[:,None,None]            # leftover = +-error x artifact
                r=e*R*pk*arts[a];M1[a,i,k]=b.score(*sh.matched(Y+BG+sg*r)[:2],f,t)[0];G[a,i,k]=np.abs(sh.matched(np.array([r,-r]))[2]).max()
    M2=np.zeros((len(NOI),len(NC),5))
    for i,s in enumerate(NOI):
        for k,N in enumerate(NC):
            for r in range(3):
                Y,f,t=spikes();A=s*BG[rng.integers(0,n,N)].mean(0);M2[i,k]+=b.score(*sh.matched(Y+s*BG-A)[:2],f,t)[0]
    M3=np.zeros((2,len(LOST),len(LAT),5))
    for q,s in enumerate((1,4.)):
        for i,L in enumerate(LOST):
            mk=np.ones((4,55));mk[:,:L]=0;W=sh.W*mk.ravel();en=(W**2).sum(1);ok=en>.2*sh.en.max()
            for k,la in enumerate(LAT):
                Y,f,t=spikes(la);X=((Y+s*BG)*mk).reshape(n,-1);z=np.where(ok,X@W.T/np.sqrt(np.where(ok,en,1)),-np.inf);j=z.argmax(1);sz=z[np.arange(n),j]/np.sqrt(np.where(ok,en,1)[j])
                M3[q,i,k]=b.score((sz>.5)&np.isfinite(sz),b.LAGS[j]+sh.trough,f,t)[0]
    # measured pulse-to-pulse change of the artifact on the stimulating electrode (electrode el[0])
    var=[]
    for j in range(10,22):
        X=TR[j][CL[j]][:,b.STIM];m=X.mean(0);h=(X-m)@m/(m@m);nn=TR[0][CL[0]][:,b.STIM];h0=(nn-nn.mean(0))@m/(m@m);var.append((h.std(),h0.std()))
    return M1,G,M2,M3,var
if __name__=='__main__':
    with Pool(4) as p: r=p.map(one,range(24))
    M1,G,M2,M3=[np.array([x[i] for x in r]) for i in range(4)];v=np.array(r[0][4])
    np.savez('out/map.npz',M1=M1,G=G,M2=M2,M3=M3,RAT=RAT,EPS=EPS,NOI=NOI,NC=NC,LOST=LOST,LAT=LAT,var=v)
    np.set_printoptions(linewidth=200,precision=2,suppress=True)
    print('ratio rows, error cols',EPS*100,'%');print(b.f1(M1.sum((0,1))));print('G median');print(np.median(G,(0,1)))
    print('noise rows, N cols');print(b.f1(M2.sum(0)));print('lost(ms) rows, latency cols',LAT*.05);print(b.f1(M3.sum(0))[0]);print(b.f1(M3.sum(0))[1])
    F=b.f1(M1).ravel();g=G.ravel()
    for lo,hi in zip([0,.05,.1,.2,.3,.5,1,2],[.05,.1,.2,.3,.5,1,2,1e9]):
        m=(g>=lo)&(g<hi);print(f'g {lo}-{hi}: n {m.sum()} F1 median {np.median(F[m]):.3f} p5 {np.percentile(F[m],5):.3f} min {F[m].min():.3f}')
    print('gain sd, noise-only sd (pulse to pulse)');print(v.T)
    cr=[];
    for c in range(24):
        for a in range(2): cr.append(.2/(G[c,a,2,5]/(RAT[2]*EPS[5])))
    print('allowed error x ratio for g=.2: median, 5-95%',np.median(cr),np.percentile(cr,[5,95]),'at ratio 1100 allowed %',np.median(cr)/1100*100)
