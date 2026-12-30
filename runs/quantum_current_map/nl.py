from current_map import *
from scipy.interpolate import RectBivariateSpline
rho=np.geomspace(.2,5,14)*mm
rg=np.linspace(.12,5.2,240)*mm
def surf(m,z0):
    zg=z0+np.linspace(-60,60,13)*um;zg=zg[zg>25*um];return RectBivariateSpline(rg,zg,np.array([F(m,rg,z) for z in zg]).T)
def nl(y,sp,z,c,s):
    W=wires(rho,z)
    def res(p):return np.r_[(c*(1+.1*p[0])*sp.ev(rho+p[1]*5*um,z+p[2]*5*um)+c*(p[3]*W[0]+p[4]*W[1])-c*y)/s,p[:3]]
    return min(2*least_squares(res,p0,x_scale='jac',diff_step=1e-4,max_nfev=300,bounds=([-9,-9,-9,-5,-5],[9,9,9,5,5])).cost for p0 in(np.zeros(5),[2,2,2,.3,.3],[-2,-2,-2,-.3,-.3],[1,-3,3,-.2,.2]))
c=MU0*9.33e-6/2/np.pi;s1=15e-12/np.sqrt(TP)
for z in(.3,1,2):
    for a,b in(('top','point'),('point','top'),('top','side'),('side','top'),('top','ring'),('side','ring')):
        y=F(a,rho,z*mm);sp=surf(b,z*mm);pre=prep(b,rho,z*mm)
        lin=need(lambda N:chi_mag(y,pre,c,s1*np.sqrt(14/N)));N=need(lambda N:nl(y,sp,z*mm,c,s1*np.sqrt(14/N)),1,1e10) if True else 0
        print(z,a,b,'pulses linear %.3g  full fit %.3g'%(lin,N),flush=True)
