# SCN8A (Nav1.6) epilepsy variants: measured shifts of the sodium channel, half or all of the channels mutant
import json, sys, pickle, numpy as np, numba as nb
import cable; from cable import *; from pad_field import *; from aim3_setup import unit_current
@nb.njit(cache=True, fastmath=True)
def run2(V,m,h,m2,h2,n,g1,g2,gk,C,dt,lo,dg,cp,drive,iu,amp,chk,nsteps,tab,tab2,stop):
    N=V.size; Cdt=C/dt; NT=tab.shape[0]-2; d=np.empty(N); top=-1e9
    for s in range(nsteps):
        a=amp*iu[s] if s<iu.size else 0.0
        for i in range(N):
            x=min(max((V[i]-VMIN)/DV,0.0),float(NT)); j=int(x); f=x-j
            t=tab[j]; u=tab[j+1]; p=tab2[j]; r=tab2[j+1]
            q=t[0]+f*(u[0]-t[0]); m[i]=q+(m[i]-q)*(t[1]+f*(u[1]-t[1]))
            q=t[2]+f*(u[2]-t[2]); h[i]=q+(h[i]-q)*(t[3]+f*(u[3]-t[3]))
            q=t[4]+f*(u[4]-t[4]); n[i]=q+(n[i]-q)*(t[5]+f*(u[5]-t[5]))
            q=p[0]+f*(r[0]-p[0]); m2[i]=q+(m2[i]-q)*(p[1]+f*(r[1]-p[1]))
            q=p[2]+f*(r[2]-p[2]); h2[i]=q+(h2[i]-q)*(p[3]+f*(r[3]-p[3]))
            G1=g1[i]*m[i]**3*h[i]+g2[i]*m2[i]**3*h2[i]; G2=gk*n[i]; gl=1/30.
            d[i]=Cdt*(Cdt*V[i]+G1*60.-G2*90.-gl*70.)/(Cdt+G1+G2+gl)+a*drive[i]
        d[0]=d[0]/dg[0]
        for i in range(1,N): d[i]=(d[i]-lo[i]*d[i-1])/(dg[i]-lo[i]*cp[i-1])
        V[N-1]=d[N-1]
        for i in range(N-2,-1,-1): V[i]=d[i]-cp[i]*V[i+1]
        if V[chk]>top: top=V[chk]
        if stop and V[chk]>0: return top
    return top
def mt(dt,da,di):
    """tables with activation moved by da mV and inactivation by di mV (negative = opens at more negative voltage)"""
    V=np.arange(VMIN,VMAX+DV,DV); a=M0._na(V-da); b=M0._na(V-di)
    return np.ascontiguousarray(np.stack([a[0],np.exp(-dt/a[1]),b[2],np.exp(-dt/b[3]),a[0],a[0]],1))
class Mut(Neuron):
    def __init__(s,da,di,frac,scale=1.0,**k):
        s.da,s.di,s.frac,s.sc=da,di,frac,scale; super().__init__(**k)
    def settle(s):
        s.t2=mt(s.dt,s.da,s.di); s.g1=s.gna*(1-s.frac); s.g2=s.gna*s.frac*s.sc
        V=np.full(s.N,-75.); a=M0._na(V); b=M0._na(V-s.da); c=M0._na(V-s.di); s.st=[V,a[0],a[2],b[0],c[2],M0._kv(V)[0]]
        z=np.zeros(s.N); go=lambda T_: run2(*s.st,s.g1,s.g2,s.gk,s.C,s.dt,s.lo,s.dg,s.cp,z,np.zeros(1),0.,s.chk,int(T_/s.dt),T(s.dt),s.t2,False)
        go(60.); s.spont=go(40.)>-20; s.rest=s.st[0].copy(); s.drift=0
    def fires(s,dr,iu,amp,t_end,lev=0.,stop=True):
        st=[x.copy() for x in s.st]; return run2(*st,s.g1,s.g2,s.gk,s.C,s.dt,s.lo,s.dg,s.cp,dr,iu,amp,s.chk,int(round(t_end/s.dt)),T(s.dt),s.t2,True)>0
VAR={'typical (no change)':(0,0),'T767I':(-10.8,1.1),'R1872L':(-4.6,1.5),'R1872Q':(-5.9,8.0),'R1617Q':(-3.8,8.9)}
if __name__=='__main__':
    F=pickle.load(open('F.pkl','rb')); iu=unit_current(F,.001,2.5); pad=Pad(8.75e-6,12e-6); out=[]
    for name,(da,di) in VAR.items():
        for fr in (.5,1.):
            for sc in ((1.,.38) if name=='T767I' else (1.,)):
                n=Mut(da,di,fr,sc,fine=.4,half=8.); X=(n.s-26)*um; r=dict(name=name,frac=fr,scale=sc,rest_ais=float(n.rest[np.argmin(abs(n.s-26))]),spont=bool(n.spont))
                if not n.spont:
                    for y in (0,10):
                        r[f'disk{y}']=n.threshold(pad.G(X,y*um,um)@pad.w_metal,iu,2.5)*1e3; r[f'point{y}']=n.threshold(point(X,y*um,um),iu,2.5)*1e3
                    r['ratio']=r['disk0']/r['point0']; r['ratio10']=r['disk10']/r['point10']
                out.append(r); print(r,flush=True)
                if name[0]=='t': break
    json.dump(out,open('epi.json','w'))
