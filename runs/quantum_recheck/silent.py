"""Magnetically silent stimulator: centre disk + concentric ring return + stacked feed. SIMULATED."""
import paths, numpy as np, json, pickle
import nv_feasibility as F
from neuron import Axon, MainenMembrane, thresholds
um=1e-6;sig=1.5
def pts_disk(R,nr=8,nt=32):
    r=R*np.sqrt((np.arange(nr)+.5)/nr);t=(np.arange(nt)+.5)*2*np.pi/nt
    r,t=np.meshgrid(r,t,indexing='ij');return np.column_stack([(r*np.cos(t)).ravel(),(r*np.sin(t)).ravel()])
def pts_ring(a,b,nr=3,nt=64):
    r=np.sqrt(a*a+(b*b-a*a)*(np.arange(nr)+.5)/nr);t=(np.arange(nt)+.5)*2*np.pi/nt
    r,t=np.meshgrid(r,t,indexing='ij');return np.column_stack([(r*np.cos(t)).ravel(),(r*np.sin(t)).ravel()])
def phi(P,w,X):      # potential per A at X on/above insulating plane
    d=np.sqrt((X[:,None,0]-P[None,:,0])**2+(X[:,None,1]-P[None,:,1])**2+X[:,None,2]**2)
    return (w/(2*np.pi*sig*d)).sum(1)
def geom(ring):
    D=pts_disk(5*um,40,64);wD=np.full(len(D),1/len(D))
    if ring is None:return D,wD
    Rg=pts_ring(ring[0]*um,ring[1]*um,12,64)
    return np.r_[D,Rg],np.r_[wD,np.full(len(Rg),-1/len(Rg))]
def thr(ring,y0s=(0,)):
    n=1000;L=2e-3;ax=Axon(n=n,dx_cm=L/n*100,d_cm=1e-4,Ra_ohm_cm=150,dt_ms=.002,membrane=MainenMembrane(gna_pS_um2=8000.))
    x=(np.arange(n)-(n-1)/2)*L/n;P,w=geom(ring)
    Ph=np.column_stack([phi(P,w,np.column_stack([x,np.full(n,y*um),np.full(n,1*um)])) for y in y0s])
    t=np.arange(1500)*.002;i=np.where((t>=.1)&(t<.3),1.,np.where((t>=.3)&(t<.5),-1.,0.))
    ncol=24;lo,hi=.4,120.
    for _ in range(3):      # scan amplitudes: lowest that fires (a very strong pulse can block the spike)
        A_=np.geomspace(lo,hi,ncol)
        fired=ax.run(3.,Ve_fn=lambda s:Ph[:,:1]*1e-6*1e3*A_[None,:]*i[s] if (i[s]!=0 or (s and i[s-1]!=0)) else None,n_axons=ncol,fire_check=[n//2-250,n//2+250],fire_level_mV=0.,fire_until_ms=2.5)['fired']
        if not fired.any():return [np.nan]
        q=int(np.argmax(fired));lo,hi=A_[max(q-1,0)],A_[q]
        print('   scan',lo,hi,'fires up to',A_[np.where(fired)[0][-1]],flush=True)
    th=[hi]
    return th            # uA
def Bstim(I,ring,S,off=0.,gap=1.,rng=None,feed='triplate',lead=1200.):
    """off: random misalignment (um, 1 sd) of ring vs disk, vias and traces. S sensor pts (m,3) z<0"""
    j=lambda:(rng.normal(0,off,2)*um if off else np.zeros(2))
    D=pts_disk(5*um);seg=[];cur=[];B=np.zeros((len(S),3))
    def add(a,b,i):seg.append((a,b));cur.append(i)
    def pad(P,i,c,dep):   # current i enters fluid at pad pts; metal: centre via at depth dep -> radial -> up
        nonlocal B
        for p in P:
            q=np.array([p[0],p[1],0.]);w=i/len(P)
            B+=F.ampere(w,p,S)-F.segments_B([[p[0],p[1],-1.]],[[p[0],p[1],0.]],w,S)
            add([c[0],c[1],-dep],[p[0],p[1],-dep],w);add([p[0],p[1],-dep],q,w)
    c0=j();pad(D+c0*0,I,c0,0.05*um)
    zf=2*um;far=np.array([-lead*um,0])
    if ring is None:
        add([c0[0],c0[1],-zf],[c0[0],c0[1],-.05*um],I);add([far[0],c0[1],-zf],[c0[0],c0[1],-zf],I);add([far[0],c0[1],-1.],[far[0],c0[1],-zf],I)
    else:
        rc=j();c1=j();RP=pts_ring(ring[0]*um,ring[1]*um)+rc;pad(RP,-I,c1,1*um)
        add([c0[0],c0[1],-zf],[c0[0],c0[1],-.05*um],I)
        t0=j()[1]
        add([far[0],t0,-zf],[c0[0],t0,-zf],I);add([c0[0],t0,-zf],[c0[0],c0[1],-zf],I)
        g=gap*um
        for s in((1,-1) if feed=='triplate' else (-1,)):
            w=-I/(2 if feed=='triplate' else 1);tj=j()[1];z=-zf+s*g
            add([far[0],tj,z],[c1[0],tj,z],w);add([c1[0],tj,z],[c1[0],c1[1],z],w);add([c1[0],c1[1],z],[c1[0],c1[1],-1*um],w)
            add([far[0],t0,-zf],[far[0],tj,z],-w)
    a=np.array([s[0] for s in seg],float);b=np.array([s[1] for s in seg],float);L=np.linalg.norm(b-a,axis=1);ok=L>1e-12
    return B+F.segments_B(a[ok],b[ok],np.array(cur)[ok],S)
if __name__=='__main__':
    from axonfield import *
    A=pickle.load(open('ap1.pkl','rb'))
    rings={'mono':None,'ring 7.5-10':(7.5,10),'ring 15-20':(15,20),'ring 30-36':(30,36)}
    th={k:float(thr(v)[0]) for k,v in rings.items()};print('threshold uA (200us/phase, axon over pad)',th,flush=True)
    rng=np.random.default_rng(0);res={'thr':th}
    xs=np.arange(-300,300,4.)*um
    phAP=np.abs((A['im']/(2*np.pi*sig*np.sqrt((A['xs'][None]-xs[:,None])**2+um**2))).sum(1)).max()
    for d in(5,10):
        Bax=np.linalg.norm(B_halfspace(A['xm'],A['Ia'],A['dx'],um,np.column_stack([xs,0*xs,0*xs-d*um])),axis=1).max()
        print('depth',d,'axon pT',Bax*1e12,'phi_AP uV',phAP*1e6)
        for rho in(20,50,100,200):
            S=np.array([[rho*um,0,-d*um]])
            for k,v in rings.items():
                I=th[k]*um; P,w=geom(v)
                e=abs(phi(P,w,np.array([[rho*um,0,0.]]))[0])*I/phAP
                r={}
                for off in(0,.05,.2,.5):
                    m=40 if off else 1
                    b=[np.linalg.norm(Bstim(I,v,S,off,rng=rng)) for _ in range(m if v else 1)]
                    r[off]=float(np.median(b)/Bax)
                b1=np.linalg.norm(Bstim(I,v,S,.2,rng=rng,feed='stripline'))/Bax if v else None
                res['%s|%d|%d'%(k,d,rho)]=dict(electric=float(e),mag=r,strip=b1)
                print('  rho',rho,k,'electric %.3g'%e,'magnetic by misalign',{a:'%.3g'%q for a,q in r.items()},'single-sided feed',b1,flush=True)
    json.dump(res,open('silent.json','w'),indent=1)
