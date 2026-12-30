import paths
import sys,json; 
import numpy as np, spike_bench as b
TR=np.load('TR.npy').astype(float);TM=np.load('T.npy').astype(float);P=b.coords();CL=np.load('clean.npy');out={}
r=np.load('out/brain.npy')
def allowed(w,a,w0):
    pk=np.abs(w[0]).max();sh=b.Shape(w);return .2/np.abs(sh.matched(np.array([a,-a])*pk)[2]).max()
for lev in(17,21):
    v=[]
    for c in range(24):
        t=b.move(TM[c],P,403);el=np.argsort(-np.abs(t).max(1))[:4];a=TR[lev][CL[lev]][:,el].mean(0);v.append(allowed(t[el],a/np.abs(a[0]).max(),0))
    out[f'retina level {lev}']=np.percentile(v,[5,50,95]).round(2).tolist()
v=[]
for c in range(24):      # same electrodes, same artifact, 32-sample window as the brain shapes
    t=TM[c];el=np.argsort(-np.abs(t).max(1))[:4];w=t[el].copy();k=w[0].argmin();w[:,k+14:]=0;a=TR[17][CL[17]][:,[403,402,404,395]].mean(0);v.append(allowed(w,a/np.abs(a[0]).max(),0))
out['retina, same artifact and electrodes as brain test']=np.percentile(v,[5,50,95]).round(2).tolist();out['brain']=np.percentile(r[:,4],[5,50,95]).round(2).tolist()
print(out);json.dump(out,open('out/same_footing.json','w'),indent=1)
a=TR[17][CL[17]][:,403].mean(0);print('404 at 1.01',a.round(0)[:30]);a=TR[21][CL[21]][:,403].mean(0);print('404 at 1.51',a.round(0)[:40]);a=TR[21][CL[21]][:,395].mean(0);print('396 at 1.51',a.round(0)[:20])
