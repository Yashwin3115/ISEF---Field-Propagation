# geometry map: threshold ratio vs height and pad size, against candidate rules (baseline AIS neuron)
import json, pickle, sys, numpy as np
from cable import *; from pad_field import *
from aim3_setup import unit_current
from phantom import disk_half_space, uniform_disk_half_space
F=pickle.load(open('F.pkl','rb')); iu=unit_current(F,.001,2.5)
sq=np.zeros(2500); sq[100:300]=-1e-6      # plain 200 us cathodic current pulse
out=[]
for a in (2,5.78,15,50):
    for zz in (.6,1,2,5,10,20,50):
        if zz/a<.05: continue
        n=Neuron(fine=min(.5,zz/2),half=max(8,1.5*a,2*zz),dmax=3); X=(n.s-26)*um; A=a*um; Z=zz*um
        P=point(X,0,Z); M=disk_half_space(X,Z,A)/1.5
        th=lambda g,i,h: n.threshold(g,i,2.5,hi=h,rel=.003,start=.1)
        r=dict(a=a,z=zz)
        r['real']=th(M,iu,20)/th(P,iu,20); r['square']=th(M,sq,1e4)/th(P,sq,1e4)
        U=np.interp(np.abs(X),np.r_[0,np.geomspace(1e-7,1.1e-3,160)],[float(uniform_disk_half_space(q,Z,A)) for q in np.r_[0,np.geomspace(1e-7,1.1e-3,160)]])/1.5
        r['real_uniform']=th(U,iu,20)/th(P,iu,20)
        out.append(r); json.dump(out,open('rule.json','w')); print({k:round(v,3) for k,v in r.items()},flush=True)
