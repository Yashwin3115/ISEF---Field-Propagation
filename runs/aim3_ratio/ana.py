import json, numpy as np
from pad_field import *; pass
D=[r for k in range(3) for r in json.load(open(f'sw_{k}.json'))]; pad=Pad(8.75e-6,12e-6,nx=28,ny=32)
print('n',len(D),'spont',sum(r['spont'] for r in D)); ok=[r for r in D if not r['spont']]
G={}
def rule(y,z):
    k=(y,round(z,5))
    if k not in G: G[k]=float(point(0.,y*um,z*um)/(pad.G([0.],y*um,z*um)@pad.w_metal)[0])
    return G[k]
res={}
for j,y in enumerate((0,2,5,10)):
    q=np.array([r['disk'][j]/r['point'][j] for r in ok]); p=np.array([rule(y,r['z']) for r in ok]); m=np.isfinite(q)
    res[y]=dict(n=int(m.sum()),pct=np.percentile(q[m],[0,2.5,25,50,75,97.5,100]).round(3).tolist(),rule_err_med=float(np.median(abs(p[m]/q[m]-1))),rule_err95=float(np.percentile(abs(p[m]/q[m]-1),95)),bias=float(np.median(p[m]/q[m]-1)),r=float(np.corrcoef(p[m],q[m])[0,1])); print(y,res[y])
q=np.array([r['distal'][0]/r['distal'][1] for r in ok]);m=np.isfinite(q); print('plain axon part',m.sum(),np.percentile(q[m],[0,2.5,50,97.5,100]).round(2)); res['distal']=np.percentile(q[m],[0,2.5,50,97.5,100]).tolist()
t=np.array([r['disk'][0] for r in ok]); print('thr mV',np.nanpercentile(t,[0,2.5,50,97.5,100]),'nan',np.isnan(t).sum())
q=np.array([r['disk'][0]/r['point'][0] for r in ok]); m=np.isfinite(q)
from scipy.stats import spearmanr
for k in ('d','Ra','Cm','gax','ratio','start','length'): print(k,round(spearmanr([r[k] for r,a in zip(ok,m) if a],q[m])[0],2))
z=np.array([r['z'] for r in ok]); 
print('frac 4-6:',np.mean((q[m]>4)&(q[m]<6)),' >3:',np.mean(q[m]>3))
print('geometry map'); G_=json.load(open('rule.json')); e1=[];e2=[]
for r in G_:
    u=r['a']/r['z']; p=u/np.arctan(u); un=u*u/(2*(np.sqrt(1+u*u)-1)); c=(1+u*u)**2; r.update(pot=p,pot_uniform=un,curv=c)
    e1.append(p/r['square']-1); e2.append(p/r['real']-1); print(r['a'],r['z'],'sim real %.2f square %.2f | potential rule %.2f | curvature rule %.1f | uniform sim %.2f rule %.2f'%(r['real'],r['square'],p,c,r['real_uniform'],un))
print('err square',np.median(np.abs(e1)),np.max(np.abs(e1)),'real',np.median(np.abs(e2)),np.max(np.abs(e2))); 
b=json.load(open('oat.json'))['base']; print('sideways'); 
for y,d,p in zip(b['lat'],b['disk'],b['point']): print(y,round(d/p,3),round(rule(y,1.),3))
print('MRG'); import glob
for f in sorted(glob.glob('mrg/mrg_*.json')):
    for r in json.load(open(f)):
        if r['shift']==0: u=r['a']/r['z']; print(r['a'],r['z'],round(r['ratio'],3),round(u/np.arctan(u),3))
json.dump(res,open('ana.json','w'))
