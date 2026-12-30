"""McIntyre-Richardson-Grill 2002 double-cable fiber (parameters from ModelDB 3810 MRGaxon.hoc), stimulated from outside."""
import sys, json, os, numpy as np
import neuron
from neuron import h
h.load_file('stdrun.hoc')
P={5.7:(1.9,3.4,500,35,80),10.0:(3.3,6.9,1150,46,120)}
class Fiber:
    def __init__(s,D=5.7,nn=17,seg=5):
        nD,aD,dx,p2,nl=P[D]; rho=.7e6; pi=np.pi
        Rp=lambda d,sp: rho*.01/(pi*((d/2+sp)**2-(d/2)**2))
        inter=(dx-1-6-2*p2)/6; s.secs=[]; s.nodes=[]; s.D=D; s.dx=dx; prev=None; x=0; s.pos=[]
        def add(kind,L,d,Ra,cm,g,xr,xg,xc,ns=1):
            nonlocal prev,x
            c=h.Section(name=kind+str(len(s.secs))); c.nseg=ns; c.L=L; c.diam=d; c.Ra=Ra; c.cm=cm
            if kind=='node': c.insert('axnode')
            else: c.insert('pas'); c.g_pas=g; c.e_pas=-80
            c.insert('extracellular')
            for sg in c: sg.xraxial[0]=xr; sg.xg[0]=xg; sg.xc[0]=xc
            if prev is not None: c.connect(prev(1),0)
            for sg in c: s.pos.append(x+sg.x*L)
            prev=c; s.secs.append(c); x+=L
            if kind=='node': s.nodes.append(c); s.nx=getattr(s,'nx',[])+[x-L/2]
        for i in range(nn):
            add('node',1,nD,rho/1e4,2,0,Rp(nD,.002),1e10,0)
            if i==nn-1: break
            M=lambda: add('mysa',3,D,rho*(D/nD)**2/1e4,2*nD/D,.001*nD/D,Rp(nD,.002),.001/(2*nl),.1/(2*nl))
            Fl=lambda: add('flut',p2,D,rho*(D/aD)**2/1e4,2*aD/D,.0001*aD/D,Rp(aD,.004),.001/(2*nl),.1/(2*nl),seg)
            M();Fl()
            for _ in range(6): add('stin',inter,D,rho*(D/aD)**2/1e4,2*aD/D,.0001*aD/D,Rp(aD,.004),.001/(2*nl),.1/(2*nl),seg)
            Fl();M()
        s.pos=np.array(s.pos); s.nx=np.array(s.nx); s.segs=[sg for c in s.secs for sg in c]
        s.v=h.Vector().record(s.nodes[-3](.5)._ref_v)
        s.v0=h.Vector().record(s.nodes[2](.5)._ref_v)
        h.celsius=37; h.dt=.005; s.t=h.Vector().record(h._ref_t)
        s.vc=[]
    def fires(s,phi,iu,amp,T=1.6):
        # phi mV per unit; iu per step of h.dt
        keep=[]; n=len(iu)
        w=np.r_[0,iu,0,0]; tv=h.Vector(np.arange(len(w))*h.dt)
        for sg,p in zip(s.segs,phi):
            vv=h.Vector(w*amp*p); vv.play(sg._ref_e_extracellular,tv,True); keep.append(vv)
        h.finitialize(-80); h.continuerun(T)
        for vv in keep: vv.play_remove()
        return max(s.v)>0 or max(s.v0)>0
    def thr(s,phi,iu,start,rel=.01,hi=1e7):
        a,b=0.0,start                      # scan upward so the LOWEST firing level is found
        while not s.fires(phi,iu,b):
            a=b; b*=1.5
            if b>hi: return np.nan
        if a==0.0: return s.thr(phi,iu,start/30,rel,hi)
        while b-a>rel*b:
            c=(a+b)/2
            if s.fires(phi,iu,c): b=c
            else: a=c
        return b
sig=1.5
def disk(rho,z,a):
    q=np.sqrt((rho-a)**2+z**2)+np.sqrt((rho+a)**2+z**2); return np.arcsin(np.minimum(2*a/q,1))/(2*np.pi*a)
def fields(x,z,a,y=0): # um in; returns mV per uA for metal disk and point, S/m = 1.5
    r=np.sqrt(x*x+y*y); k=1e-6/(sig*1e-6)*1e3
    return k*disk(r,z,a), k/(2*np.pi*np.sqrt(r*r+z*z))
sq=-np.ones(40)      # 200 us cathodic
def real():
    import pickle
    F=pickle.load(open('../F.pkl','rb'))
    R,C=F['R_sol'],F['C']; tau=R*C*1e3; t=(np.arange(100*20)+.5)*.005/20-.0
    st=[(0,1),(.2,-1),(.4,0)]; i=0*t; vc=0
    for j,(t0,V) in enumerate(st):
        t1=st[j+1][0] if j<2 else 9; q=(t>=t0)&(t<t1); i[q]=(V-vc)/R*np.exp(-(t[q]-t0)/tau); vc=V+(vc-V)*np.exp(-(t1-t0)/tau)
    return i.reshape(100,20).mean(1)*1e6   # uA per V
