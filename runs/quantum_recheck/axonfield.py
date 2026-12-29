"""Axon AP snapshot + exact field below an insulating chip incl. fluid return currents (Sarvas/Ilmoniemi half-space dipole)."""
import paths, numpy as np
import nv_feasibility as F
from neuron import Axon, MainenMembrane
MU0=4e-7*np.pi
def ap(N=2000,L=4e-3,d_cm=1e-4,dt=0.001,T=5.0):
    ax=Axon(n=N,dx_cm=L/N*100,d_cm=d_cm,Ra_ohm_cm=150.,dt_ms=dt,membrane=MainenMembrane(gna_pS_um2=8000.))
    inj=np.zeros((N,1)); inj[:5]=2000.*max(1,d_cm/1e-4)
    V=np.array(ax.run(T,I_inj_fn=lambda s: inj if s<300 else 0.,record=list(range(N)))['traces'])[...,0]
    k=int(V[:,N//2].argmax()); v=V[k]*1e-3; dx=L/N
    ra=150*(dx*100)/(np.pi*(d_cm/2)**2)
    Ia=(v[:-1]-v[1:])/ra
    t1,t2=V[:,N//4].argmax()*dt,V[:,3*N//4].argmax()*dt
    x=(np.arange(N)-(N-1)/2)*dx
    im=np.concatenate([[-Ia[0]],Ia[:-1]-Ia[1:],[Ia[-1]]])
    return dict(xs=x,xm=.5*(x[1:]+x[:-1]),Ia=Ia,im=im,dx=dx,cv=(L/2)/((t2-t1)*1e-3),Vmid=V[:,N//2],dt=dt)
def B_halfspace(xm,Ia,dx,z0,P,chunk=400):
    """total B (axial + fluid currents) at P (m,3), z<0; dipoles Q=Ia dx along x at (xm,0,z0); outward normal -z"""
    out=np.empty((len(P),3))
    for s in range(0,len(P),chunk):
        p=P[s:s+chunk]
        X=p[:,None,0]-xm[None]; Y=np.broadcast_to(p[:,None,1],X.shape); Z=np.broadcast_to(p[:,None,2]-z0,X.shape)
        R=np.sqrt(X*X+Y*Y+Z*Z); a=-Z            # R.n, n=-z
        K=R*(R+a)
        q=Ia*dx                                  # Q=(q,0,0)
        # QxR.n = (q,0,0)x(X,Y,Z)=(0,-qZ,qY); .n=-qY
        g=-q*Y
        c=(2+a/R)
        dKx,dKy,dKz=c*X,c*Y,c*Z-R
        # n x Q = (0,0,-1)x(q,0,0) = (0,-q,0)
        f=MU0/(4*np.pi)/K**2
        out[s:s+chunk]=np.stack([(f*g*dKx).sum(1),(f*(g*dKy+K*q)).sum(1),(f*g*dKz).sum(1)],1)
    return out
def B_axial(A,z0,P):
    x=A['xs'];n=len(x)
    a=np.column_stack([x[:-1],0*x[1:],np.full(n-1,z0)]);b=np.column_stack([x[1:],0*x[1:],np.full(n-1,z0)])
    return F.segments_B(a,b,A['Ia'],P)
