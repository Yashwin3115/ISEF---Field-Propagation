"""HYBRID test with real mouse brain spike shapes (Someck et al. 2023, Commun Biol 6:950; zenodo 8286842; 20 kHz):
does recovery depend on the shape? Each unit's 4 biggest channels, height set to 80 (data units, like the retina cells), on real
retina noise, with leftover artifact = the measured stimulating-electrode shape. Heights are equalised on purpose, so this tests shape only.
Channel layout differs from our array. Groups are my own simple ones (main peak up or down; early positive peak), not the paper's."""
import paths
import sys,json; 
import numpy as np, spike_bench as b
from multiprocessing import Pool
from scipy.io import loadmat
from scipy.stats import spearmanr
TR=np.load('TR.npy').astype(float);CL=np.load('clean.npy')
s=loadmat(paths.SOMECK,simplify_cells=True)['s'];MEAN=s['mean'];REG=s['region']
ELS=[403,402,404,395]
BG=np.concatenate([TR[j][CL[j]][:,ELS]-TR[j][CL[j]][:,ELS].mean(0) for j in range(3)]);art=TR[17][CL[17]][:,ELS].mean(0);art=art/np.abs(art[0]).max()
EX=[0,.25,.5,1.,2.,4.]                         # error x ratio
def one(i):
    m=np.asarray(MEAN[i],float)
    if m.ndim!=2 or m.shape[1]!=32 or not np.isfinite(m).all(): return None
    m=m-m[:,:5].mean(1,keepdims=True);o=np.argsort(-np.abs(m).max(1))[:4]
    if len(o)<4 or np.abs(m).max()==0: return None
    m=m[o]; m[:,-8:]*=np.linspace(1,0,8);k=int(np.abs(m[0]).argmax());a=m[0]/np.abs(m[0,k])
    if k<4 or k>24: return None
    w=np.zeros((4,71));src=np.arange(71)+k-10;ok=(src>=0)&(src<32);w[:,ok]=m[:,src[ok]];w*=80/np.abs(m[0,k])
    sh=b.Shape(w);sh.trough=10
    up=a[k]>0;early=a[:k].max() if (k>0 and not up) else 0.
    h=np.abs(a)>=.5;l=k
    while l>0 and h[l-1] and a[l-1]*a[k]>0:l-=1
    r=k
    while r<31 and h[r+1] and a[r+1]*a[k]>0:r+=1
    width=(r-l+1)*.05; rng=np.random.default_rng(i);n=len(BG);g=np.abs(sh.matched(np.array([80*art,-80*art]))[2]).max()
    F=[];tim=[]
    for e in EX:
        f=rng.random(n)<.5;t=rng.uniform(9,22)+rng.normal(0,1,n);Y=BG+e*80*art*rng.choice([-1,1],n)[:,None,None]
        for q in np.flatnonzero(f):
            st=1+.05*rng.normal();x=(np.arange(55)-t[q])/st+10;Y[q]+=rng.uniform(.7,1)*np.array([np.interp(x,np.arange(71),v,left=0,right=0) for v in w])
        c,_=b.score(*sh.matched(Y)[:2],f,t);F.append(b.f1(c))
    return [i,REG[i],2 if up else (1 if early>=.3 else 0),width,.2/g,np.linalg.norm(w)/80,*F]
if __name__=='__main__':
    with Pool(4) as p:r=[x for x in p.map(one,range(9160),chunksize=40) if x]
    r=np.array(r,float);np.save('out/brain.npy',r);print('units used',len(r),'of 9160');out={'n':len(r),'ex':EX}
    G=['down','up_then_down','up']
    def row(nm,m):
        out[nm]=dict(n=int(m.sum()),allowed_median=round(float(np.median(r[m,4])),2),allowed_p5=round(float(np.percentile(r[m,4],5)),2),F1_mean=r[m,6:].mean(0).round(3).tolist(),F1_p5=np.percentile(r[m,6:],5,axis=0).round(3).tolist());print(nm,out[nm])
    row('all',r[:,0]>=0)
    for k,g in enumerate(G):row(g,r[:,2]==k)
    row('neocortex',r[:,1]==0);row('CA1',r[:,1]==1)
    q=np.quantile(r[:,3],[1/3,2/3]);print('width terciles',q);row('narrow',r[:,3]<=q[0]);row('wide',r[:,3]>q[1])
    for k,n in((3,'width'),(5,'energy')): out['rho_'+n]=[round(float(spearmanr(r[:,k],r[:,c]).statistic),2) for c in(4,9)];print(n,'rho with allowed, F1 at 1.0',out['rho_'+n])
    json.dump(out,open('out/brain.json','w'),indent=1)
