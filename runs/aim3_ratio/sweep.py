# 400 random neurons (Latin hypercube over literature ranges): python sweep.py part nparts
import sys, json, pickle, numpy as np
from scipy.stats import qmc
from cable import *; from pad_field import *
from aim3_setup import unit_current
k, K = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv)>2 else (0,1); F=pickle.load(open('F.pkl','rb')); iu=unit_current(F,.002,4.5)
pad=Pad(8.75e-6,12e-6,nx=20,ny=24)
RANGES=dict(d=(.2,1.5,'log'),Ra=(70,290,'lin'),Cm=(.5,1.3,'lin'),gax=(4000,16000,'log'),ratio=(1.5,10,'log'),start=(0,30,'lin'),length=(10,50,'lin'))
U=qmc.LatinHypercube(7,seed=20261230).random(400)
def scale(u): return {n:(lo*(hi/lo)**x if s=='log' else lo+(hi-lo)*x) for x,(n,(lo,hi,s)) in zip(u,RANGES.items())}
def study(p, lat=(0,2,5,10), distal=True, gap=True, z=None):
    ais=(p['start'],p['start']+p['length']); mid=sum(ais)/2
    if mid<3: mid=3.0
    zz=(z if z else (.5+p['d']/2 if gap else 1.0))*um
    kw=dict(d_um=p['d'],Ra=p['Ra'],Cm=p['Cm'],gax=p['gax'],gais=p['gax']*p['ratio'],ais=ais,fine=.4,half=8.0,dmax=3*np.sqrt(p['d']),L=mid+700)
    n=Neuron(dt=.002,s_pad=mid,**kw); r=dict(p,z=zz/um,mid=mid,spont=n.spont,drift=n.drift,rest=float(n.rest[-1]))
    if n.spont: return r
    X=(n.s-mid)*um; r['lat']=list(lat); r['disk']=[]; r['point']=[]
    for y in lat:
        r['disk'].append(n.threshold(pad.G(X,y*um,zz)@pad.w_metal,iu,4.5,rel=.004)*1e3)
        r['point'].append(n.threshold(point(X,y*um,zz),iu,4.5,rel=.004)*1e3)
    if distal:
        s0=ais[1]+150; n=Neuron(dt=.002,s_pad=s0,**{**kw,'L':s0+700}); X=(n.s-s0)*um
        r['distal']=[n.threshold(g,iu,4.5,rel=.004)*1e3 for g in (pad.G(X,0,zz)@pad.w_metal,point(X,0,zz))]
    return r
BASE=dict(d=1.0,Ra=150.,Cm=.75,gax=8000.,ratio=3.75,start=5.,length=40.)
if __name__=='__main__':
    if k==-1:
        out={'base':study(BASE,lat=(0,.5,1,1.5,2,2.5,3,3.5,4,5,6,7.5,10,15,20,30))}
        ot={}
        for n,(lo,hi,s) in RANGES.items():
            vs=np.geomspace(lo,hi,5) if s=='log' else np.linspace(lo,hi,5)
            ot[n]=[study({**BASE,n:float(v)},lat=(0,5)) for v in vs]
        ot['d_fixed_z1']=[study({**BASE,'d':float(v)},lat=(0,5),gap=False) for v in np.geomspace(.2,1.5,5)]
        out['one_at_a_time']=ot; json.dump(out,open('oat.json','w'))
    else:
        out=[]
        for i in range(k,400,K):
            out.append(dict(study(scale(U[i])),i=i))
            json.dump(out,open(f'sw_{k}.json','w'))
