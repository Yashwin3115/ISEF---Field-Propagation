"""Adds the push ACROSS the axon (transverse polarization). Around the axon the membrane voltage is V(x,angle) = Vmean(x) - [phi(x,angle) - its mean],
set at once (charging time ~10 ns); every angle has its own channels and the cable feels their average current.
phi on the surface is the pad's field as changed by an insulating cylinder: each spatial frequency k and angular harmonic n of the incoming
field is multiplied by 1/(-x K_n'(x) I_n(x)), x = k R (2 for a uniform sideways field). Chip surface near the axon is not re-reflected."""
import sys, json, pickle, numpy as np, numba as nb
from scipy.special import ive, kve
from cable import *; from pad_field import *; from aim3_setup import unit_current
def factor(n,x):
    x=np.maximum(np.abs(x),1e-6); n=abs(n); kp=-(kve(n-1,x)+kve(n+1,x))/2
    return 1/(-x*kp*ive(n,x))
def around(G,y,zc,R,K,dx=.125,L=512.,mode='full'):
    """G(x,y,z in um)->(points, nb) V/A. Returns x, mean change relative to the axis, deviation (nx,K,nb)"""
    x=np.arange(-L,L,dx); th=2*np.pi*np.arange(K)/K; ax=G(x,y,zc)
    if mode=='uniform':
        h=.02; Ey=(G(x,y+h,zc)-G(x,y-h,zc))/(2*h); Ez=(G(x,y,zc+h)-G(x,y,zc-h))/(2*h)
        return x,0*ax,2*R*(Ey[:,None,:]*np.cos(th)[None,:,None]+Ez[:,None,:]*np.sin(th)[None,:,None])
    S=np.stack([G(x,y+R*np.cos(t),zc+R*np.sin(t)) for t in th],1); H=np.fft.fft(S-ax[:,None,:],axis=1); H0=np.fft.fft(S.mean(1),axis=0)
    k=2*np.pi*np.fft.fftfreq(len(x),dx); ns=np.fft.fftfreq(K,1/K).astype(int); dev=np.zeros_like(H)
    for j,n in enumerate(ns):
        if n==0 or abs(n)==K//2: continue
        dev[:,j]=np.fft.ifft(np.fft.fft(H[:,j],axis=0)*factor(n,k*R)[:,None],axis=0)
    # mean: factor (1/(x K1 I0)) -1 decays to 0 at small k, so it is a local correction
    m=S.mean(1)-ax+np.fft.ifft(H0*(factor(0,k*R)-1)[:,None],axis=0).real
    return x,m,np.fft.ifft(dev,axis=1).real
@nb.njit(cache=True,fastmath=True)
def runT(V,m,h,n,gna,gk,C,dt,lo,dg,cp,DR,VT,cf,amp,chk,ns,tab):
    N=V.size; K=m.shape[1]; R=DR.shape[1]; Cdt=C/dt; NT=tab.shape[0]-2; d=np.empty(N); gl=1/30.
    for s in range(ns):
        on=s<cf.shape[1]
        for i in range(N):
            sg=0.; se=0.
            for q in range(K):
                v=0.
                if on:
                    for r in range(R): v+=VT[i,q,r]*cf[r,s]
                v*=amp
                X=min(max((V[i]+v-VMIN)/DV,0.),float(NT)); j=int(X); f=X-j; t=tab[j]; u=tab[j+1]
                a=t[0]+f*(u[0]-t[0]); m[i,q]=a+(m[i,q]-a)*(t[1]+f*(u[1]-t[1]))
                a=t[2]+f*(u[2]-t[2]); h[i,q]=a+(h[i,q]-a)*(t[3]+f*(u[3]-t[3]))
                a=t[4]+f*(u[4]-t[4]); n[i,q]=a+(n[i,q]-a)*(t[5]+f*(u[5]-t[5]))
                G1=gna[i]*m[i,q]**3*h[i,q]; G2=gk*n[i,q]; sg+=G1+G2+gl; se+=G1*(60.-v)+G2*(-90.-v)+gl*(-70.-v)
            sg/=K; se/=K; dr=0.
            if on:
                for r in range(R): dr+=DR[i,r]*cf[r,s]
            d[i]=Cdt*(Cdt*V[i]+se)/(Cdt+sg)+amp*dr
        d[0]=d[0]/dg[0]
        for i in range(1,N): d[i]=(d[i]-lo[i]*d[i-1])/(dg[i]-lo[i]*cp[i-1])
        V[N-1]=d[N-1]
        for i in range(N-2,-1,-1): V[i]=d[i]-cp[i]*V[i+1]
        if V[chk]>0: return True
        if s>700 and s%50==0 and V.max()<-62.: return False
    return False
F=pickle.load(open('F.pkl','rb')); pad=Pad(8.75e-6,12e-6,nx=20,ny=24)
def sources(dt=.001):
    iu=unit_current(F,dt,.8)[None,:]; g=lambda w:(lambda x,y,z:(pad.G(x*um,y*um,z*um)@w)[:,None]); s=dict(metal=(g(pad.w_metal),iu),uniform=(g(pad.w_uniform),iu),point=(lambda x,y,z:point(x*um,y*um,z*um)[:,None],iu))
    l,M=pad.interface_modes(F['C'],-36.04); ns=int(.8/dt); ts=(np.arange(ns*10)+.5)*dt/10*1e-3
    st=lambda t0:np.where(ts[None]>=t0,np.exp(-np.outer(l,np.maximum(ts-t0,0))),0); E=(st(1e-4)-2*st(3e-4)+st(5e-4)).reshape(len(l),ns,10).mean(2); I=M@E
    U,S,Vt=np.linalg.svd(I,full_matrices=False); r=5; s['coating']=(lambda x,y,z:pad.G(x*um,y*um,z*um)@(U[:,:r]*S[:r]),Vt[:r]); s['point, coating current']=(s['point'][0],I.sum(0)[None,:]); return s
def thr(src,mode,d=1.,y=0.,K=16,dt=.001,plain=False,z=None,S={}):
    if dt not in S: S[dt]=sources(dt)
    G,cf=S[dt][src]; zc=z or .5+d/2; n=Neuron(d_um=d,dt=dt,s_pad=26,ais=None if plain else (5.,45.),fine=.3,half=8.,dmax=3*d**.5); X=n.s-26; P=G(X,y,zc); nb_=P.shape[1]
    if mode=='cable': K=1; VT=np.zeros((n.N,1,nb_))
    else:
        x,mn,dv=around(G,y,zc,d/2,K,mode=mode); P=P+np.stack([np.interp(X,x,mn[:,r],0,0) for r in range(nb_)],1); VT=-np.stack([np.stack([np.interp(X,x,dv[:,q,r],0,0) for r in range(nb_)],1) for q in range(K)],1)*1e3
    DR=np.stack([n.drive(P[:,r]) for r in range(nb_)],1); g0=[np.repeat(a[:,None],K,1) for a in n.st[1:]]
    f=lambda A:runT(n.st[0].copy(),*[a.copy() for a in g0],n.gna,n.gk,n.C,n.dt,n.lo,n.dg,n.cp,DR,np.ascontiguousarray(VT),np.ascontiguousarray(cf),A,n.chk,int(3/dt),T(dt))
    a,b=0.,.004
    while not f(b): a,b=b,b*1.25
    while b-a>.003*b:
        c=(a+b)/2
        if f(c): b=c
        else: a=c
    i=np.argmin(abs(X)); return b*1e3, float(np.abs(np.tensordot(VT[i],cf,1)).max()*b)
if __name__=='__main__':
    j=sys.argv[1]; out=[]
    def go(tag,**k):
        t={}
        for s in ('metal','uniform','point','coating','point, coating current') if k.pop('all_',True) else ('metal','point'):
            t[s]=thr(s,**k)
        r=dict(tag=tag,**k,mV={s:round(v[0],2) for s,v in t.items()},side_mV={s:round(v[1],1) for s,v in t.items()},metal=t['metal'][0]/t['point'][0])
        if 'coating' in t: r['uniform']=t['uniform'][0]/t['point'][0]; r['coating']=t['coating'][0]/t['point, coating current'][0]
        out.append(r); print(json.dumps(r),flush=True); json.dump(out,open(f'trans_{j}.json','w'))
    if j=='0':
        print('uniform-field factor',factor(1,1e-4),factor(0,1e-4)); 
        for m in ('cable','uniform','full'): go('main',mode=m)
    if j=='1':
        for K in (8,32): go('angles',mode='full',K=K,all_=False)
        go('dt',mode='full',dt=.0005,all_=False); go('dt',mode='cable',dt=.0005,all_=False)
        for z in (2.,5.):
            for m in ('cable','full'): go('height',mode=m,z=z,all_=False)
    if j=='2':
        for y in (2.,5.,10.):
            for m in ('cable','full'): go('side',mode=m,y=y,all_=False)
    if j=='3':
        for d in (.2,.5,1.5):
            for m in ('cable','full'): go('diameter',mode=m,d=d,all_=False)
        for m in ('cable','full'): go('plain',mode=m,plain=True,all_=False)
