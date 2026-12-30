# is the 5% gap the 3D grid or the BEM?
import sys, pickle, time
from cable import *; from pad_field import *
from aim3_setup import unit_current
from maxone import transfer_run, electrode_xy, PROVISIONAL
from scipy.interpolate import RegularGridInterpolator
F=pickle.load(open('F.pkl','rb')); iu=unit_current(F,.001,2.5); n=Neuron(); X=(n.s-26)*um
pt=n.threshold(point(X,0,um),iu,2.5,rel=2e-4)
k=sys.argv[1]
if k=='bem':
    for nx in (14,28,48):
        p=Pad(8.75e-6,12e-6,nx=nx,ny=nx+4); th=n.threshold(p.G(X,0,um)@p.w_metal,iu,2.5,rel=2e-4); print('BEM',nx,p.Rs,th*1e3,th/pt)
    # disk check of the same code: square-patch disk vs exact is covered by closed forms; check a 1:1 pad resistance vs known 0.3669/(sigma*side) (half space)
    p=Pad(1e-5,1e-5,nx=40,ny=40); print('square: Rs*sigma*side', p.Rs*1.5*1e-5,'(accepted capacitance of a square plate 0.36679*4 pi eps side -> 1/(2 pi*0.36679)=',1/(2*np.pi*.36679),')')
else:
    m=int(k); t=time.time()
    r=transfer_run({},n_pad=m,growth=1.2,h_array=200*um,h_far=1e-3,verbose=False)
    x,y,z,phi=r['x_grid'],r['y_grid'],r['z_grid'],r['phi_per_A']; sx,sy=electrode_xy(*PROVISIONAL['stim_col_row'])
    f=RegularGridInterpolator((x,y,z),phi,method='linear')
    from scipy.interpolate import CubicSpline
    iy=np.argmin(abs(y-sy)); pl=phi[:,iy,:]
    g=RegularGridInterpolator((x,z[z<8e-5]),pl[:,z<8e-5],method='cubic')
    th=n.threshold(g(np.c_[sx+X,um+0*X]),iu,2.5,rel=2e-4); print('3D grid n_pad',m,r['R_solution_ohm'],r['grid']['unknowns'],th*1e3,th/pt,time.time()-t)
