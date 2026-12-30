"""Joint fit: for every pulse, fit spike size AND artifact size together (one artifact gain per electrode), instead of
subtracting a fixed artifact. Same test as enlarge.py (real artifacts, enlarged; one calibration current). Post hoc, Dec 30.
Then real cell 18, all currents, and brain shapes with real leftover artifacts."""
import paths
import sys,json; 
from jump import *
GAIN=[1,3,5,10,20,50,100,200]
def joint(X,sh,A,per_el=True):
    n=len(X);B=np.zeros((4 if per_el else 1,4,55))
    for e in range(4): B[e if per_el else 0,e]=A[e]
    B=B.reshape(len(B),-1);U=np.linalg.svd(B,full_matrices=False)[2]
    W=sh.W-(sh.W@U.T)@U;en=(W**2).sum(1);x=X.reshape(n,-1);z=x@W.T/np.sqrt(en);j=z.argmax(1);s=z[np.arange(n),j]/np.sqrt(en[j])
    return s>.5,b.LAGS[j]+sh.trough,s
def setup(c,kind):
    if kind=='retina': t=b.move(TM[c],P,403);el=np.argsort(-np.abs(t).max(1))[:4];w=t[el]
    else:
        el=np.array([403,402,404,395]);w=BR[c]
    return el,w,b.Shape(w)
def go(a):
    c,kind=a;el,w,sh=setup(c,kind);sh.trough=int(np.abs(w[0]).argmax());rng=np.random.default_rng([c,61]);pk=np.abs(w[0]).max();K=np.zeros((len(GAIN),4,5));rt=np.zeros(len(GAIN));n=0
    for r in range(4,18):
        q=TR[r][CL[r]][:,el];cal=q[rng.permutation(len(q))[:10]];A=cal.mean(0)
        for t in range(r+1,18):
            Y=TR[t][CL[t]][:,el];T0=Y.mean(0);N=Y-T0;f=rng.random(len(Y))<.5;tt=rng.uniform(9,22)+rng.normal(0,1,len(Y));Z=np.zeros_like(Y)
            for i in np.flatnonzero(f):
                src=(np.arange(55)-tt[i])/(1+.05*rng.normal())+sh.trough;Z[i]=rng.uniform(.7,1)*np.array([np.interp(src,np.arange(71),v,left=0,right=0) for v in w])
            k=amps[t]/amps[r]
            for g,G in enumerate(GAIN):
                rt[g]+=G*np.abs(T0[0]).max()/pk;X=N+Z+G*T0
                for m,d in enumerate((sh.matched(X-k*G*A),sh.matched(X-G*A),joint(X,sh,A),joint(X-k*G*A,sh,A,False))): K[g,m]+=b.score(d[0],d[1],f,tt)[0]
            n+=1
    return K,rt/n
def brain_list():
    from scipy.io import loadmat as L
    s=L(paths.SOMECK,simplify_cells=True)['s']['mean'];r=np.load('out/brain.npy');rng=np.random.default_rng(3);out=[]
    for i in np.sort(rng.permutation(r[:,0].astype(int))[:200]):
        m=np.asarray(s[i],float);m=m-m[:,:5].mean(1,keepdims=True);m=m[np.argsort(-np.abs(m).max(1))[:4]];m[:,-8:]*=np.linspace(1,0,8);k=int(np.abs(m[0]).argmax());w=np.zeros((4,71));src=np.arange(71)+k-10;ok=(src>=0)&(src<32);w[:,ok]=m[:,src[ok]];out.append(w*80/np.abs(m[0,k]))
    return out
BR=brain_list()
if __name__=='__main__':
    out={}
    with Pool(4) as p:
        for kind,n in(('retina',24),('brain',200)):
            r=p.map(go,[(c,kind) for c in range(n)],chunksize=2);K=np.array([x[0] for x in r]);R=np.array([x[1] for x in r]);F=b.f1(K);out[kind]=[]
            for g,G in enumerate(GAIN):
                d=F[:,g,2]-F[:,g,0];o=dict(gain=G,ratio=round(float(np.median(R[:,g])),1),**{m:round(float(b.f1(K[:,g,i].sum(0))),3) for i,m in enumerate(('scaled','unscaled','joint','joint_one_gain'))},joint_better=int((d>0).sum()),worse=int((d<0).sum()),p=float(wilcoxon(d).pvalue) if (d!=0).any() else 1.,joint_prec=round(float(K[:,g,2,0].sum()/(K[:,g,2,0]+K[:,g,2,1]).sum()),3),joint_rec=round(float(K[:,g,2,0].sum()/(K[:,g,2,0]+K[:,g,2,2]).sum()),3));out[kind].append(o);print(kind,o)
    t0=TM[17];el=b.pick(t0);sh=b.Shape(t0[el]);tr=int(t0[el[0]].argmin());k=np.zeros(5)
    for t in range(4,29):
        r=min(t,15);A=TR[r][:10][:,el].mean(0);d=joint(TR[t][:,el],sh,A);k+=b.score(d[0],d[1],S[17,t]>1,S[17,t]+tr-12)[0]
    out['cell18']=dict(F1=float(b.f1(k)),counts=k.tolist());print(out['cell18']);json.dump(out,open('out/joint.json','w'),indent=1)
