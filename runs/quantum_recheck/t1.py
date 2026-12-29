from axonfield import *
um=1e-6
# check: closed-form vs brute (primary + surface integral over conductor boundary)
z0=20*um;q=1e-15;p=np.array([[13e-6,17e-6,-9e-6]])
B=B_halfspace(np.array([0.]),np.array([1.]),q,z0,p)[0]
# brute: Geselowitz: B = B_prim - mu0/4pi * int phi*sigma  n x R/R^3 dS ; phi on insulating plane = 2*Q.R/(4pi sig R^3)
r=np.geomspace(1e-9,1e-1,6000);th=(np.arange(720)+.5)*2*np.pi/720
Rr,T=np.meshgrid(r,th,indexing='ij');w=np.gradient(np.log(r))[:,None]*Rr**2*(2*np.pi/720)
X,Y=Rr*np.cos(T),Rr*np.sin(T)
phis=2*q*X/(4*np.pi*(X**2+Y**2+z0**2)**1.5)
D=p[0]-np.stack([X,Y,0*X],-1);D3=(D**2).sum(-1)**1.5
n=np.array([0,0,-1.]);S=(np.cross(n,D)/D3[...,None]*(phis*w)[...,None]).sum((0,1))
R=p[0]-[0,0,z0];Bp=MU0/4/np.pi*np.cross([q,0,0],R)/np.linalg.norm(R)**3
for s in(1,-1):print('brute',s,Bp+s*MU0/4/np.pi*S)
print('closed',B)
A=ap();print('cv',A['cv'],'Imax nA',A['Ia'].max()*1e9,A['Ia'].min()*1e9)
xs=np.arange(-600,600,2.)*um
for d in(5,10,20,50,100,200,500,1000,3000):
    P=np.column_stack([xs,0*xs,0*xs-d*um])
    b0=np.linalg.norm(B_axial(A,um,P),axis=1).max();b1=np.linalg.norm(B_halfspace(A['xm'],A['Ia'],A['dx'],um,P),axis=1).max()
    print(d,'um axial-only %.4g pT  full %.4g pT'%(b0*1e12,b1*1e12))
import pickle;pickle.dump(A,open('ap1.pkl','wb'))
