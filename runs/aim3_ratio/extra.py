import json, numpy as np
from epi import *
from sweep import BASE
F=pickle.load(open('F.pkl','rb')); C=F['C']; pad=Pad(8.75e-6,12e-6,nx=20,ny=24); out={}
R36=-36.04                                     # top plate at 3.5 mm: constant offset per ampere found in t0.py
# --- interface: current pattern over the pad changes during the pulse
l,M=pad.interface_modes(C,R36); dt=.001; ts=(np.arange(2500*10)+.5)*dt/10*1e-3
Rt=pad.Rs+R36; print('initial current uA/V',M.sum()*1e6,1e6/Rt)
def step(tau0):
    t=ts-tau0; return np.where(t[None]>=0,np.exp(-np.outer(l,np.maximum(t,0))),0)
E=step(1e-4)-2*step(3e-4)+step(5e-4); E=E.reshape(len(l),2500,10).mean(2)
I=M@E                                        # patch currents (npatch, time)
share=lambda k:(I[:,k]/I[:,k].sum())
edge=lambda w:w[(np.abs((pad.x0+pad.x1)/2)>.8*4.375e-6)|(np.abs((pad.y0+pad.y1)/2)>.8*6e-6)].sum()
out['edge_share']={'metal':edge(pad.w_metal),'uniform':edge(pad.w_uniform),'at_1us':edge(share(100)),'at_20us':edge(share(120))}
n=Mut(0,0,0.,1.,fine=.4,half=8.)
lum=C and (lambda q:(q.sum(0)))(I)
def thr_xt(phi_xt):                          # phi (N,time) V per V applied
    D=np.stack([n.drive(phi_xt[:,k]) if np.any(phi_xt[:,k]) else np.zeros(n.N) for k in range(phi_xt.shape[1])],1)
    U,S,Vt=np.linalg.svd(D,full_matrices=False); r=int((S>1e-9*S[0]).sum()); 
    return D
@nb.njit(cache=True)
def rx(V,m,h,nn,g1,gk,Cm,dt,lo,dg,cp,D,amp,chk,ns,tab):
    N=V.size; Cdt=Cm/dt; NT=tab.shape[0]-2; d=np.empty(N)
    for s in range(ns):
        for i in range(N):
            x=min(max((V[i]-VMIN)/DV,0.0),float(NT)); j=int(x); f=x-j; t=tab[j]; u=tab[j+1]
            q=t[0]+f*(u[0]-t[0]); m[i]=q+(m[i]-q)*(t[1]+f*(u[1]-t[1]))
            q=t[2]+f*(u[2]-t[2]); h[i]=q+(h[i]-q)*(t[3]+f*(u[3]-t[3]))
            q=t[4]+f*(u[4]-t[4]); nn[i]=q+(nn[i]-q)*(t[5]+f*(u[5]-t[5]))
            G1=g1[i]*m[i]**3*h[i]; G2=gk*nn[i]; gl=1/30.
            d[i]=Cdt*(Cdt*V[i]+G1*60.-G2*90.-gl*70.)/(Cdt+G1+G2+gl)+amp*D[i,s]
        d[0]=d[0]/dg[0]
        for i in range(1,N): d[i]=(d[i]-lo[i]*d[i-1])/(dg[i]-lo[i]*cp[i-1])
        V[N-1]=d[N-1]
        for i in range(N-2,-1,-1): V[i]=d[i]-cp[i]*V[i+1]
        if V[chk]>0: return True
    return False
def thx(phi):
    D=np.ascontiguousarray(thr_xt(phi)); a,b=0,.002
    f=lambda A: rx(*[n.st[k].copy() for k in (0,1,2,5)],n.gna,n.gk,n.C,n.dt,n.lo,n.dg,n.cp,D,A,n.chk,2500,T(n.dt))
    while not f(b): a,b=b,b*1.4
    while b-a>.002*b:
        c=(a+b)/2
        if f(c): b=c
        else: a=c
    return b*1e3
tau=Rt*C; im=np.zeros_like(ts)
for t0,s in ((1e-4,1),(3e-4,-2),(5e-4,1)): im+=np.where(ts>=t0,s*np.exp(-np.maximum(ts-t0,0)/tau)/Rt,0)
im=im.reshape(2500,10).mean(1); it=I.sum(0)
for y in (0,10):
    X=(n.s-26)*um; G=pad.G(X,y*um,um); P=point(X,y*um,um)
    r=dict(metal=thx(np.outer(G@pad.w_metal,im)),uniform=thx(np.outer(G@pad.w_uniform,im)),interface=thx(G@I),point_metal_current=thx(np.outer(P,im)),point_interface_current=thx(np.outer(P,it)))
    r['ratio_metal']=r['metal']/r['point_metal_current']; r['ratio_uniform']=r['uniform']/r['point_metal_current']; r['ratio_interface']=r['interface']/r['point_interface_current']; out[f'pattern_y{y}']=r; print(y,r,flush=True)
# --- AIS slides away while the pad stays put (Grubb & Burrone 2010: up to 17 um)
iu=unit_current(F,.001,2.5); out['ais_shift']=[]
for sp in (10,26,60):
    for sh in (0,5,11,17):
        q=Neuron(s_pad=sp,ais=(5+sh,45+sh),fine=.4,half=8.); X=(q.s-sp)*um
        d=q.threshold(pad.G(X,0,um)@pad.w_metal,iu,2.5)*1e3; p=q.threshold(point(X,0,um),iu,2.5)*1e3; out['ais_shift'].append(dict(pad=sp,shift=sh,disk=d,point=p,ratio=d/p))
        print(out['ais_shift'][-1],flush=True)
# --- conduction speed along the plain axon, spike started near the pad
out['speed']=[]
for d in (.2,.4,.6,1.,1.5):
    q=Neuron(d_um=d,s_pad=26,fine=.4,half=8.,dmax=3*d**.5,L=1000); X=(q.s-26)*um; dr=q.drive(pad.G(X,0,um)@pad.w_metal); i2=unit_current(F,.001,6)
    tt=[]
    for c in (300,600):
        q.chk=int(np.searchsorted(q.s,c)); q.fires(dr,i2,.2,6.,stop=True); tt.append(q.t)
    v=.3/(tt[1]-tt[0]); out['speed'].append((d,v)); print('d',d,'speed m/s',v)
# --- reach of the artifact, Bakkum 2013 pads 8.2 x 5.8 um, +-400..800 mV
b=Pad(8.2e-6,5.8e-6); out['reach']={}
for A in (.218,.4,.8):
    for k,s in (('first edge',1),('middle swing',2)):
        i0=s*A/b.Rs; out['reach'][f'{A} V {k}']={f'{r} um':i0/(2*np.pi*1.5*r*1e-6)*1e3 for r in (50,100,200,1460)}
print(json.dumps(out['reach'],indent=0)); print(out['edge_share'])
json.dump(out,open('extra.json','w'),default=float)
