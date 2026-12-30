# (1) does a FIXED falloff + real noise reproduce the "slope steepens with current" result?  (2) best possible rank/in-band  (3) anisotropy
import os,sys,numpy as np
from scipy import stats
from scipy.io import loadmat
H=os.path.expanduser('~/w/');np.set_printoptions(precision=2,suppress=True,linewidth=200)
sys.path.insert(0,H+'repo/src');from mena import prediction,neighbours,RULE
P=prediction();i=P['stim_index'];D=P['distance_m']*1e6;xy=P['xy_m']*1e6;nb=neighbours(P['xy_m'],i)
sel=np.flatnonzero((D>1)&(D<=600)&(P['nominal']>=.05));print(len(sel))
z=np.load(H+'an/art.npz');A,amps=z['A'],z['amps'];lo=np.load(H+'an/slope_low.npz')['b'];hi=np.load(H+'an/slope_hig.npz')['b']
T=np.asarray(loadmat(H+'mena/Data.mat',variable_names=['TracesAll'])['TracesAll'],float)
def old(Am):
    Aa=abs(Am);t=np.argmax(Aa[nb].mean(0));v=Aa[:,t][sel]/Aa[nb,t].mean()
    ok=v>0;return stats.linregress(np.log10(D[sel][ok]),np.log10(v[ok])).slope,stats.spearmanr(-D[sel],v).statistic
obs=np.array([old(A[j]) for j in range(1,29)])
# synthetic: one smooth law for every current (tissue-layer fit, no constant), pad spread 25%, real noise
n=np.arange(1,400)[:,None]
def law(r,k=-.782,h=112.7):
    f=lambda r:1/r+2*(k**n/np.sqrt(r**2+(2*n*h)**2)).sum(0)
    return f(np.maximum(r,20))/f(np.array([63.]))
rng=np.random.default_rng(1);w=lo[nb].mean(0);w=w/w[6]   # time course of the nearest pads
res=T-T.mean(1,keepdims=True);sims=[];one=[]
for s in range(40):
    g=np.exp(rng.normal(0,.25,512));o=[];o1=[]
    for j in range(1,29):
        e=res[j,rng.integers(0,51,51)].mean(0)-res[0,rng.integers(0,51,51)].mean(0)
        c=A[j,D>1500].mean(0)                       # the shared offset measured far away
        amp=79.*(amps[j]-amps[0])
        o.append(old(amp*np.outer(law(D)*g,w)+e+c));o1.append(old(amp*np.outer(63/np.maximum(D,20)*g,w)+e+c))
    sims.append(o);one.append(o1)
sims=np.array(sims);one=np.array(one)
print('amps',amps[1:].ravel());print('OLD slope, measured  ',obs[:,0]);print('OLD slope, fixed law ',sims[...,0].mean(0));print('OLD slope, 1/r truth ',one[...,0].mean(0))
print('medians',np.median(obs[:,0]),np.median(sims[...,0].mean(0)),np.median(one[...,0].mean(0)))
print('OLD rho measured',obs[:,1],'\nrho fixed law',sims[...,1].mean(0),'\nrho 1/r',one[...,1].mean(0))
print('median rho',np.median(obs[:,1]),np.median(sims[...,1],axis=1).mean(),np.median(one[...,1],axis=1).mean())
for nm,b in (('low',lo),('high',hi)): print(nm,'rho of distance with clean slope map',stats.spearmanr(-D[sel],b[sel,6]).statistic)
# best any distance rule can do on band +-10%
v=lo[sel,6]/lo[nb,6].mean();o=np.argsort(D[sel]);vv=v[o]
sm=np.array([np.median(v[np.argsort(abs(np.log(D[sel]/r)))[:15]]) for r in D[sel]]);print('in +-10% of best running-median law',np.mean(abs(v/sm-1)<.1),' +-30%',np.mean(abs(v/sm-1)<.3))
near=(D[sel]<300);y=np.log(np.clip(v[near]/sm[near],.05,None));th=np.arctan2(*(xy[sel][near]-xy[i]).T)
X=np.c_[np.ones(near.sum()),np.cos(th),np.sin(th),np.cos(2*th),np.sin(2*th)];c,*_=np.linalg.lstsq(X,y,rcond=None);print('direction terms',c,'R2',1-((y-X@c)**2).sum()/((y-y.mean())**2).sum())
np.savez(H+'an/slopesim.npz',amps=amps[1:].ravel(),obs=obs,sim=sims,one=one)
