"""Does the passive membrane filter beat the voltage rule?  python filt.py part nparts
Filter: ratio = max_x,t w_point / max_x,t w_disk, w = passive cable (with leak) under the same pulse. No fitted number."""
import sys, json, numpy as np
from cable import *; from pad_field import *
from scipy.linalg import solve_banded
def disk(r,z,a):
    s=np.sqrt((r-a)**2+z*z)+np.sqrt((r+a)**2+z*z); return np.arcsin(np.minimum(2*a/s,1))/(2*np.pi*a)
def passive(phis,n,cur):
    """same cable, compartments and time step as the full neuron, channels replaced by the leak alone"""
    N=n.N; g=1/30.; ab=np.zeros((3,N)); ab[1]=n.dg+g; ab[0,1:]=n.up[:-1]; ab[2,:-1]=n.lo[1:]
    D=np.stack([n.drive(p) for p in phis],1); V=np.zeros_like(D); m=np.zeros(2)
    c=n.C/n.dt
    for a in cur: V=solve_banded((1,1),ab,c*V+a*D,check_finite=False); m=np.maximum(m,V.max(0))
    return m[1]/m[0]
if __name__=='__main__':
    k,K=int(sys.argv[1]),int(sys.argv[2]); jobs=[(d,a,z,T_) for d in (.2,1.) for a in (2.,5.78,15.,50.) for z in (1.,2.,5.,10.,20.) for T_ in (.05,.2,1.) if z/a>=.05]
    out=[]
    for d,a,z,T_ in jobs[k::K]:
        dt=.002; n=Neuron(d_um=d,s_pad=126,ais=(105,145),dt=dt,L=900,fine=min(.5,z/2),half=max(8,1.3*a,2*z),dmax=3*d**.5)
        x=np.abs(n.s-126); M=disk(x,z,a)/(1.5e-6); P=1/(2*np.pi*1.5e-6*np.sqrt(x*x+z*z))
        i0=int(.1/dt); cur=np.zeros(i0+int(round(T_/dt))); cur[i0:]=-1e-6; te=T_+3.5
        dth=n.threshold(M,cur,te,hi=1e5,rel=.004,start=.5); pth=n.threshold(P,cur,te,hi=1e5,rel=.004,start=.5)
        u=a/z; out.append(dict(d=d,a=a,z=z,T=T_,sim=dth/pth,volt=u/np.arctan(u),filt=passive((M,P),n,cur[i0:])))
        json.dump(out,open(f'filt_{k}.json','w'))
