"""Kernel table B(x, Y, H) of one axon (fluid currents included), H = axon height - sensor z. numba, parallel."""
import numpy as np, numba as nb, pickle, sys
from axonfield import *
@nb.njit(parallel=True,fastmath=True)
def table(xm,Q,xs,Ys,Hs):
    c0=1e-7
    out=np.zeros((len(Hs),len(Ys),len(xs),3))
    for ih in nb.prange(len(Hs)):
        H=Hs[ih]
        for iy in range(len(Ys)):
            Y=Ys[iy]
            for ix in range(len(xs)):
                bx=by=bz=0.
                for j in range(len(xm)):
                    X=xs[ix]-xm[j]; R=np.sqrt(X*X+Y*Y+H*H); K=R*(R+H); q=Q[j]; g=-q*Y; c=2+H/R; f=c0/(K*K)
                    bx+=f*g*c*X; by+=f*(g*c*Y+K*q); bz+=f*g*(-c*H-R)
                out[ih,iy,ix,0]=bx;out[ih,iy,ix,1]=by;out[ih,iy,ix,2]=bz
    return out
if __name__=='__main__':
    import time;t=time.time()
    um=1e-6
    A=ap(N=2000,L=4e-3)
    # resample: average the dipoles 2:1 (4 um) - fine for H>=~4um; keep 2um here
    xs=(np.arange(-256,256)*8.0)*um
    Ys=np.r_[0,np.geomspace(.5,6000,60)]*um
    Hs=np.geomspace(1,8000,64)*um
    sel=np.abs(A['Ia'])>1e-6*np.abs(A['Ia']).max()
    T=table(A['xm'][sel],(A['Ia']*A['dx'])[sel],xs,Ys,Hs)
    # validate against the array version
    P=np.array([[40e-6,Ys[30],-(Hs[20]-1e-6)]]);print(B_halfspace(A['xm'],A['Ia'],A['dx'],1e-6,P),T[20,30,256+5])
    np.savez('kern1.npz',T=T,xs=xs,Ys=Ys,Hs=Hs,cv=A['cv']);print(T.shape,time.time()-t)
