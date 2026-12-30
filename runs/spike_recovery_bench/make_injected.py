"""Datasets with added spikes for the authors' algorithm (and ours) to sort. Same pulses for both."""
import paths
import sys; 
import numpy as np, spike_bench as b
from scipy.io import savemat, loadmat
TR=np.load('TR.npy').astype(float);TM=np.load('T.npy').astype(float);P=b.coords();CL=np.load('clean.npy')
amps=np.ravel(loadmat(paths.MENA,variable_names=['listAmps'])['listAmps'])
NEAR=[402,404,395,411,396,412]
def build(name,put,seed):          # put: list of (slot, template)
    rng=np.random.default_rng(seed);tm=TM.copy()
    for s,t in put: tm[s]=t
    X=np.full((22,51,512,55),np.nan);truth=np.zeros((24,22,51),bool);tt=np.zeros((24,22,51));nt=CL[:22].sum(1);pp=np.zeros((24,22))
    lat=rng.uniform(9,22,24)
    for s,t in put: pp[s]=b.curve(rng,amps)
    for j in range(22):
        Y=TR[j][CL[j]].copy();n=len(Y)
        for s,t in put:
            f=rng.random(n)<pp[s,j];ts=lat[s]+rng.normal(0,1,n);truth[s,j,:n]=f;tt[s,j,:n]=ts
            k=int(np.abs(t).max(1).argmax());tr=int(t[k].argmin())
            use=np.flatnonzero(np.abs(t).max(1)>0)
            for i in np.flatnonzero(f):
                z,st=rng.uniform(.7,1.),1+.05*rng.normal();src=(np.arange(55)-ts[i])/st+tr
                lo=np.clip(np.floor(src).astype(int),0,69);w=np.clip(src-lo,0,1);ok=(src>=0)&(src<=70)
                Y[i][use]+=z*(t[use][:,lo]*(1-w)+t[use][:,lo+1]*w)*ok
        X[j,:n]=Y
    cells=np.empty((1,24),object)
    for c in range(24): cells[0,c]=tm[c].astype('f8')
    bp=np.empty((1,1),object);bp[0,0]=np.array([[0,3,18,22]],float)
    savemat(f'inj/{name}.mat',dict(TracesAll=X,listAmps=amps[:22,None],templates=cells,stimElecs=404.,breakpoints=bp),do_compression=False)
    np.savez(f'inj/{name}_truth.npz',truth=truth,tt=tt,nt=nt,pp=pp,slots=[s for s,_ in put],tm=np.array([t for _,t in put]))
if sys.argv[1]=='own':
    for r in range(3): build(f'own{r}',[(c,TM[c]) for c in range(24)],100+r)
else:
    c=int(sys.argv[1]);r=np.random.default_rng(500+c);slot=3 if c in(17,18) else c
    build(f'near{c}',[(slot,b.move(TM[c],P,int(r.choice(NEAR))))],600+c)
