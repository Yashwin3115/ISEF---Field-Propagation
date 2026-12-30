"""Can a magnetic sensor check where the pulse's current goes? SIMULATED, exploratory. Rules: RULES.md (written first).
Axisymmetric layer H above an insulating chip. Ampere: B_phi(rho,z)=mu0 I/(2 pi) int S(k) T(k,z) J1(k rho) dk = mu0 I_up(rho,z)/(2 pi rho)."""
import numpy as np, json
from scipy.special import j0,j1
from scipy.optimize import least_squares
MU0=4e-7*np.pi;mm=1e-3;um=1e-6;H=3.5*mm;RR=1.6*mm;SIG=1.5;TP=400e-6
_g,_w=np.polynomial.legendre.leggauss(6000)
def kgrid(zmin):
    K=40/max(zmin,20*um);return .5*K*(_g+1),.5*K*_w
def F(model,rho,z):                       # B_phi / (mu0 I/2pi), 1/m
    rho=np.atleast_1d(rho)
    if model=='point':return (1-z/np.sqrt(rho**2+z**2))/rho
    k,w=kgrid(z);S=np.ones_like(k)
    if model=='top':T=np.exp(-k*z)*(1+np.exp(-2*k*(H-z)))/(1+np.exp(-2*k*H))
    else:
        T=np.exp(-k*z)*(1-np.exp(-2*k*(H-z)))/(1-np.exp(-2*k*H))
        if model=='ring':S=1-j0(k*RR)
    return (w*S*T*j1(np.outer(rho,k))).sum(1)
def V(model,rho):                         # potential *2 pi sigma/I, up to a constant
    rho=np.atleast_1d(rho)
    if model=='point':return 1/rho
    g,w0=np.polynomial.legendre.leggauss(3000);K=30/H;k=.5*K*(g+1);w=.5*K*w0;e=np.exp(-2*k*H)
    if model=='top':return 1/rho-(w*2*e/(1+e)*j0(np.outer(rho,k))).sum(1)
    c=2*e/(1-e);r=(w*c*(j0(np.outer(rho,k))-1)).sum(1)
    if model=='side':return 1/rho+r
    # ring: minus the same Green function averaged round the ring
    t=(np.arange(720)+.5)*np.pi/720
    d=np.sqrt(rho[:,None]**2+RR**2-2*rho[:,None]*RR*np.cos(t))
    r2=(w*c*(j0(np.outer(rho,k))*j0(k*RR)-1)).sum(1)
    return 1/rho+r-(1/d).mean(1)-r2
def wires(rho,z):                         # feed-route templates, B_y
    W=(1-z/np.sqrt(rho**2+z**2))/(2*rho)
    L=1.2*mm;zz=z+2*um                    # in-plane lead along +x
    P=zz/(2*zz**2)*((L-rho)/np.hypot(L-rho,zz)+rho/np.hypot(rho,zz))
    return W,P
def prep(m2,rho,z,feed=True):
    h=2*um;f=F(m2,rho,z);J=[.1*f,5*um*(F(m2,rho+h,z)-F(m2,rho-h,z))/2/h,5*um*(F(m2,rho,z+h)-F(m2,rho,z-h))/2/h]
    if feed:J+=list(wires(rho,z))
    return f,np.array(J).T
def chi_mag(y,pre,c,s):                   # linearised about the wrong model (nuisances are small); priors on I, x, z
    f,J=pre;n=J.shape[1];A=np.vstack([c*J/s,np.eye(n)[:3]]);r=np.r_[c*(y-f)/s,0,0,0]
    sc=np.linalg.norm(A,axis=0);x=np.linalg.lstsq(A/sc,r,rcond=None)[0];q=r-A/sc@x;return q@q
def chi_el(m1,m2,I,rho,s):                # unknown conductivity and offset
    c=I/(2*np.pi*SIG);y=c*V(m1,rho);A=np.column_stack([V(m2,rho),np.ones_like(rho)]);A/=np.linalg.norm(A,axis=0)
    r=y-A@np.linalg.lstsq(A,y,rcond=None)[0];return (r@r)/s**2
def need(f,lo=1.,hi=1e12):                # pulses for chi2=25
    if f(hi)<25:return np.inf
    if f(lo)>=25:return lo
    for _ in range(40):
        m=np.sqrt(lo*hi);lo,hi=(lo,m) if f(m)>=25 else (m,hi)
    return hi
def bw(fc):                               # biphasic 200+200 us through a one-pole filter: matched-filter amplitude kept
    t=np.arange(0,4e-3,1e-6);x=np.where(t<2e-4,1.,np.where(t<4e-4,-1.,0));y=np.zeros_like(t);a=1-np.exp(-2*np.pi*fc*1e-6)
    for i in range(1,len(t)):y[i]=y[i-1]+a*(x[i]-y[i-1])
    return np.sqrt((y**2).sum()/(x**2).sum())
SENS={'Endoscope diamond 2026 (91 pT, 2 kHz)':(91e-12,bw(2e3)),'TMR probe 2026 (68 pT @1 kHz)':(68e-12,1.),
      'Tip diamond 15 um 2024 (51.8 nT)':(51.8e-9,1.),'Diamond 2016 (15 pT, 0.2x2 mm chip)':(15e-12,1.)}
if __name__=='__main__':
    # checks: point limit, conservation, top-plate limit
    print('check point',F('point',[1e-3],1e-3)/ (F('top',[1e-3],1e-3)), 'deep-layer limit',end=' ')
    H0=H;H=1.;print(F('top',[1e-3],3e-4)/F('point',[1e-3],3e-4),F('side',[1e-3],3e-4)/F('point',[1e-3],3e-4));H=H0
    print('near-chip flux (should be 1):',[float(F(m,[1e-3],2e-5)[0]*1e-3) for m in('point','top','side','ring')])
    out={};rho=np.geomspace(.2,5,14)*mm;M=('point','top','side','ring')
    PAIRS={'model vs point formula':('top','point'),'top vs side':('top','side'),'top vs ring':('top','ring'),'side vs ring':('side','ring')}
    P={}
    for z in(.1,.3,1,2,3):
        for m in M:P[z,m,1]=prep(m,rho,z*mm);P[z,m,0]=prep(m,rho,z*mm,False)
    for I in(9.33e-6,1.31e-6):
        c=MU0*I/2/np.pi;print('\nI=%.2f uA'%(I*1e6))
        for z in(.1,.3,1,2,3):
            print(' height %g mm: field nT at 0.5/1/2 mm:'%z,{m:np.round(c*F(m,np.array([.5,1,2])*mm,z*mm)*1e9,3).tolist() for m in M})
            for n,(eta,b) in SENS.items():
                s1=eta/np.sqrt(TP)/b;pk=c*P[z,'top',1][0].max()
                r=dict(see=max(1,(5*s1/pk)**2))
                for q,(a,d) in PAIRS.items():
                    for fd in(1,0):
                        g=lambda a,d:need(lambda N:chi_mag(P[z,a,1][0],P[z,d,fd],c,s1*np.sqrt(len(rho)/N)))
                        r[q+('' if fd else ' (feed known)')]=max(g(a,d),g(d,a))
                out['%.2f|%g|%s'%(I*1e6,z,n)]=r;print('   %-40s'%n,{k:'%.2g'%v for k,v in r.items()},flush=True)
        e={q:max(need(lambda N:chi_el(x,y,I,rho,2.5e-6*np.sqrt(14/N)),1e-7) for x,y in((a,d),(d,a))) for q,(a,d) in PAIRS.items()}
        out['%.2f|electrode'%(I*1e6)]=e;print(' ELECTRODES (unknown conductivity + offset)',{k:'%.2g'%v for k,v in e.items()})
    json.dump(out,open('current_map.json','w'),indent=1)
