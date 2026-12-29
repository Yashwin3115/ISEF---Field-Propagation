"""Score every sensor on the same axon / bundle. SNR = single volley, matched filter in space+time."""
import paths, numpy as np, json
from scipy.interpolate import RectBivariateSpline
um=1e-6
K=np.load('kern1.npz');T=K['T'];xs=K['xs'];Ys=K['Ys'];Hs=K['Hs'];cv=float(K['cv']);nx=len(xs);dx=xs[1]-xs[0]
Gk=np.fft.rfft(T,axis=2)*dx; k=2*np.pi*np.fft.rfftfreq(nx,dx); f=k*cv/2/np.pi; dk=k[1]
kk=np.where((f<=12e3))[0]; Gk=Gk[:,:,kk];k=k[kk];f=f[kk]
# scale by H to smooth before interpolation in log H, log(Y+.5um)
lH=np.log(Hs);lY=np.log(Ys+.5*um)
SP=[[[RectBivariateSpline(lH,lY,(getattr(Gk[:,:,i,c],p)*Hs[:,None]),kx=3,ky=3) for p in('real','imag')] for c in range(3)] for i in range(len(k))]
def G(Y,H):
    a=np.abs(Y);sg=np.where(Y<0,-1,1);lh=np.log(H);ly=np.log(a+.5*um)
    out=np.empty((len(k),3)+Y.shape,complex)
    for i in range(len(k)):
        for c in range(3):
            v=(SP[i][c][0].ev(lh,ly)+1j*SP[i][c][1].ev(lh,ly))/H
            out[i,c]=v if c==1 else v*sg
    return out
def bundle(N,rng):
    if N==1:return np.array([[0.,1*um]]),1.
    a=np.sqrt(N/(.5*np.pi))*um; ns=min(N,60)
    r=a*np.sqrt((np.arange(ns)+.5)/ns);th=np.arange(ns)*2.39996
    return np.column_stack([r*np.cos(th),a+1*um+r*np.sin(th)]),N/ns
def field(N,y,z,sj):   # y,z flat arrays (z<0): returns B(k,c,pts) coherent part
    P,w=bundle(N,None);B=0
    for yj,zj in P:B=B+G(y-yj,zj-z)
    return B*w*np.exp(-.5*(k*cv*sj)**2)[:,None,None]
def graded(lo,hi,n):
    e=np.geomspace(lo,hi,n+1);return .5*(e[1:]+e[:-1]),np.diff(e)
def spec_int(P,wt=1.):   # |.|^2 over k -> int dt
    return 2*np.sum(P.T*wt*np.where(np.arange(len(k))==0,.5,1),axis=-1)*dk/(2*np.pi)/cv
def ensemble(N,sj,gap,Lx,Ly,Lz,etaV,bw=12e3,filt=None):
    yp,wy=graded(.5*um,Ly/2,26);y=np.r_[-yp[::-1],yp];wy=np.r_[wy[::-1],wy]
    dz,wz=graded(max(gap,.3*um),gap+Lz,18)
    Y,Z=np.meshgrid(y,-dz,indexing='ij');W=np.outer(wy,wz).ravel()
    B=field(N,Y.ravel(),Z.ravel(),sj);wt=(f<=bw)*1.
    if filt is not None:wt=wt*filt(f)
    M=np.einsum('kap,kbp,p,k->ab',B,B.conj(),W,wt*np.where(np.arange(len(k))==0,.5,1)).real*2*dk/(2*np.pi)/cv*Lx
    return np.sqrt(np.linalg.eigvalsh(M)[-1])/etaV
def single(N,sj,zs,sx,sy,sz,eta,axis=None,bw=12e3):
    ny=1 if sy==0 else 25; g,w=np.polynomial.legendre.leggauss(max(ny,1)); 
    y=g*sy/2 if sy else np.zeros(1); w=w/2 if sy else np.ones(1)
    best=0
    for y0 in np.r_[0,np.array([.5,1,2])*(zs+sy/2)]:
        gz,wz=np.polynomial.legendre.leggauss(5) if sz else (np.zeros(1),np.ones(1)*2)
        Y,Z=np.meshgrid(y+y0,-(zs+sz/2+gz*sz/2),indexing='ij');W=np.outer(w,wz/2).ravel()
        B=np.einsum('kcp,p->kc',field(N,Y.ravel(),Z.ravel(),sj),W)*np.sinc(k*sx/2/np.pi)[:,None]
        wt=(f<=bw)*np.where(np.arange(len(k))==0,.5,1)*2*dk/(2*np.pi)/cv
        M=np.einsum('ka,kb,k->ab',B,B.conj(),wt).real
        best=max(best,M[axis,axis] if axis is not None else np.linalg.eigvalsh(M)[-1])
    return np.sqrt(best)/eta
hahn=lambda tau:(lambda f:np.where(f>0,(np.sin(np.pi*f*tau/2)**2/(np.pi*f*tau/2+1e-12)/.6366)**2,0))
u15=1e-9
eV=lambda eta,vol:eta*np.sqrt(vol)*1e-9
def sensors(N,sj):
    o={}
    box=lambda gap,Ly,Lz,e,**q:ensemble(N,sj,gap*um,2000*um,Ly*um,Lz*um,e,**q)
    o['OLD assumption: point at 10um, 15 pT/rtHz (not buildable)']=single(N,sj,10*um,0,0,0,15e-12)
    o['NV 2016 actual device (13x200x2000um, one readout)']=single(N,sj,10*um,2000*um,200*um,13*um,15e-12)
    o['NV 2016 grade, pixel readout, gap 5um']=box(5,400,100,eV(15e-12,13*200*2000))
    o['NV 2024 grade, pixel readout, gap 5um']=box(5,400,100,eV(460e-15,3000*3000*70),bw=5.5e3)
    o['NV 2024 grade, pixel readout, gap 1um']=box(1,400,100,eV(460e-15,3000*3000*70),bw=5.5e3)
    o['NV 2015 echo mode (0.9 pT @20kHz), gap 5um']=box(5,400,100,eV(.9e-12,8.5e5),filt=hahn(50e-6))
    o['NV 2015 echo density if it worked at DC, gap 5um (hypothetical)']=box(5,400,100,eV(.9e-12,8.5e5))
    o['SiC 2016, gap 5um']=box(5,400,100,eV(87e-9,330))
    o['hBN foil 20nm (10 uT/rtHz per ~1um spot), gap 0.1um']=box(.3,200,.02,eV(10e-6,.02))
    o['EYFP protein (2.7 mT, 256um3), gap 0.1um']=box(.3,50,5,eV(2.7e-3,256))
    o['TMR 2026 (68 pT @1kHz, 45x180um), 10um']=single(N,sj,10*um,45*um,180*um,0,68e-12)
    o['TMR 2024 (300 pT @1kHz, 30x30um), 10um']=single(N,sj,10*um,30*um,30*um,0,300e-12)
    o['GMR 2023 (1 nT @1kHz, 30x30um), 15um']=single(N,sj,15*um,30*um,30*um,0,1e-9)
    for d,e in((80,1.5e-12),(250,.48e-12),(500,.24e-12),(1000,.18e-12)):
        o['SQUID microscope %dum loop, 100um away'%d]=single(N,sj,100*um,d*um,d*um,0,e,axis=2)
    o['OPM 2016 (0.36 pT, 5.3mm cell, 720Hz), 1.35mm']=single(N,sj,1350*um,5300*um,5300*um,5300*um,360e-15,bw=720)
    o['OPM best case (10 fT, 3mm cell, 1mm away, no bandwidth limit)']=single(N,sj,1000*um,3000*um,3000*um,3000*um,10e-15)
    return o
def electrode(N,sj,en=50e-9,sigma=1.5,A=None):
    # potential on insulating chip: phi=im/(2 pi sigma r) -> k-space from axial current: im=-dI/dx
    from scipy.special import k0
    P,w=bundle(N,None);I=np.fft.rfft(np.interp(xs,AP['xm'],AP['Ia']))*dx;I=I[kk]
    kp=np.where(k>0,k,k[1]/10);best=0
    ph=0
    for yj,zj in P: ph=ph+(-1j*k*I)*(2*k0(kp*np.hypot(yj,zj)))/(2*np.pi*sigma)
    ph=ph*w*np.exp(-.5*(k*cv*sj)**2)
    # finite pad ~9um: sinc
    ph=ph*np.sinc(k*9e-6/2/np.pi)
    s=np.sqrt(np.sum(np.abs(ph)**2*np.where(np.arange(len(k))==0,.5,1))*2*dk/(2*np.pi)/cv)/en
    return s,s*np.sqrt(2000/17.5)
if __name__=='__main__':
    import pickle;AP=pickle.load(open('ap1.pkl','rb'))
    R={}
    for N in(1,10,100,1000,10000):
        for sj in(0,100e-6,300e-6) if N>1 else (0,):
            o=sensors(N,sj);e1,ea=electrode(N,sj);o['ELECTRODE one pad']=e1;o['ELECTRODE 114 pads along 2 mm']=ea
            R['%d|%g'%(N,sj*1e6)]=o
            if sj in(0,300e-6):
                print('\nN=%d jitter %g us'%(N,sj*1e6))
                for q,v in o.items():print('  %-70s SNR %.3g  volleys for SNR5 %.3g'%(q,v,max(1,(5/v)**2)))
    json.dump(R,open('scores.json','w'),indent=1)
