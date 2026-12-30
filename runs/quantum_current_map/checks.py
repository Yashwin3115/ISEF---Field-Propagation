"""Electrode comparison, two independent checks, and the under-chip current reading (the last one was added AFTER the miss)."""
from current_map import *
import json
rho=np.geomspace(.2,5,14)*mm;M=('point','top','side','ring')
PAIRS={'model vs point formula':('top','point'),'top vs side':('top','side'),'top vs ring':('top','ring'),'side vs ring':('side','ring')}
Vc={m:V(m,rho) for m in M};out={}
def chi(a,b,I,s):
    c=I/(2*np.pi*SIG);y=c*Vc[a];A=np.column_stack([Vc[b],np.ones_like(rho)]);A/=np.linalg.norm(A,axis=0)
    r=y-A@np.linalg.lstsq(A,y,rcond=None)[0];return r@r/s**2
for I in(9.33e-6,1.31e-6):
    e={q:max(25/chi(x,y,I,2.5e-6*np.sqrt(14)) for x,y in((a,d),(d,a))) for q,(a,d) in PAIRS.items()}
    # a model-free systematic: 5% electrode gain scatter
    g={q:min(np.sqrt(np.sum(((lambda c,y,A:(y-A@np.linalg.lstsq(A,y,rcond=None)[0])/(.01*np.abs(y)))(1,Vc[x],np.column_stack([Vc[d if x==a else a],np.ones(14)])))**2)) for x in(a,d)) for q,(a,d) in PAIRS.items()}
    out['%.2f'%(I*1e6)]=e;print('electrodes I',I,{k:'%.2g'%v for k,v in e.items()});print('   sigma with 1% gain scatter instead of noise',{k:'%.2g'%v for k,v in g.items()})
# check 1: B from Ampere series vs direct Biot-Savart of the fluid current + vertical feed (top plate, images)
n=lambda m:np.arange(-m,m+1)
def J(x,y,z):       # top plate: images at 2nH with alternating sign, unit current
    r=0
    for q in n(60):
        d=z-2*q*H;R3=(x*x+y*y+d*d)**1.5;r=r+(-1.)**q*np.stack([x/R3,y/R3,d/R3])
    return r/(2*np.pi)
p=np.array([1*mm,0,1*mm])
gr=np.r_[0,np.geomspace(2e-6,.04,161)];rr=.5*(gr[1:]+gr[:-1]);dr=np.diff(gr)
zz=(np.arange(140)+.5)*H/140;th=(np.arange(180)+.5)*2*np.pi/180
B=0
for zi in zz:
    R,T=np.meshgrid(rr,th,indexing='ij');X,Y=R*np.cos(T),R*np.sin(T);j=J(X,Y,zi);W=dr[:,None]*R*(2*np.pi/180)*(H/140)
    dx,dy,dz=p[0]-X,p[1]-Y,p[2]-zi;D=(dx*dx+dy*dy+dz*dz)**1.5+1e-15
    B+=np.sum((j[2]*dx-j[0]*dz)/D*W)
B*=MU0/4/np.pi
low=MU0/(4*np.pi*p[0])*(1-p[2]/np.hypot(p[0],p[2]))                     # feed from below
# current spreads in the plate and leaves by a wire straight up far away -> plate sheet current: K_r = -(current landed inside r)/(2 pi r)
Iin=np.cumsum(J(rr,0*rr,H)[2]*2*np.pi*rr*dr);K=-Iin/(2*np.pi*rr)+0      # returned radially inward to an axial wire
R,T=np.meshgrid(rr,th,indexing='ij');W=dr[:,None]*R*(2*np.pi/180);dx,dy,dz=p[0]-R*np.cos(T),-R*np.sin(T),p[2]-H
Kx=(-(Iin[-1]-Iin)/(2*np.pi*rr))[:,None]*np.cos(T);D=(dx*dx+dy*dy+dz*dz)**1.5
B+=MU0/4/np.pi*np.sum((0*dx-Kx*dz)/D*W)
up=MU0/(4*np.pi*p[0])*(1-(H-p[2])/np.hypot(p[0],H-p[2]))
print('check 1 direct Biot-Savart %.5g  Ampere series %.5g  T/A'%(B+low+up,MU0/2/np.pi*F('top',[1*mm],1*mm)[0]))
# check 2: full nonlinear refit for one case
c=MU0*9.33e-6/2/np.pi;z=2*mm;s=1e-13;y=F('top',rho,z)
from scipy.optimize import least_squares
def res(p):
    q=c*(1+.1*p[0])*F('side',rho+p[1]*5*um,z+p[2]*5*um)+c*(p[3]*wires(rho,z)[0]+p[4]*wires(rho,z)[1]);return np.r_[(q-c*y)/s,p[:3]]
print('check 2 chi2 nonlinear %.4g linear %.4g'%(2*least_squares(res,np.zeros(5),x_scale='jac').cost,chi_mag(y,prep('side',rho,z),c,s)))
# under-chip current reading, any return: B=mu0 I/(2 pi rho) (vertical feed). Pixel diamond 100 um thick, rho 10-200 um
for nme,ev in(('2016 grade',15e-12*np.sqrt(13*200*2000)*1e-9),('2024 grade',460e-15*np.sqrt(9e6*70)*1e-9)):
    for I in(9.33e-6,1.31e-6):
        snr=np.sqrt((2e-7*I)**2*2*np.pi*np.log(20)*100e-6*TP)/ev;print('under-chip current error per pulse',nme,I,'%.2g%%'%(100/snr),'SNR %.3g'%snr)
json.dump(out,open('electrode.json','w'),indent=1)
