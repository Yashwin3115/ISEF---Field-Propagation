"""Field of a flat metal pad on an insulating plane (half-space of fluid, return far away),
by the boundary element method: the pad is cut into rectangles that each push out uniform
current; closed-form potential of a uniform rectangle.  Three current patterns:
  metal     every point of the pad at the same voltage (what our 3D solver assumes)
  uniform   the same current density everywhere
  interface metal behind a capacitive layer: starts as 'metal', drifts to 'uniform'
All potentials are per ampere, V/A.  Lengths in metres."""
import numpy as np
um = 1e-6

def _F(u, v, z):
    r = np.sqrt(u*u + v*v + z*z)
    a = u*np.log(np.maximum(v + r, 1e-300)) + v*np.log(np.maximum(u + r, 1e-300))
    return a - np.where(z > 0, z*np.arctan2(u*v, np.where(z > 0, z*r, 1.0)), 0.0)

def rect_potential(px, py, pz, x0, x1, y0, y1, sigma):
    """V/A at points from rectangles each carrying 1 A uniformly. (npoints, nrect)"""
    P = lambda a: np.asarray(a, float)[:, None]
    X0, X1, Y0, Y1 = P(px)-x0, P(px)-x1, P(py)-y0, P(py)-y1
    Z = P(pz) + 0*X0
    s = _F(X0, Y0, Z) - _F(X1, Y0, Z) - _F(X0, Y1, Z) + _F(X1, Y1, Z)
    return s / (2*np.pi*sigma*((x1-x0)*(y1-y0)))

class Pad:
    def __init__(self, wx, wy, sigma=1.5, nx=28, ny=32):
        ex = -wx/2*np.cos(np.linspace(0, np.pi, nx+1)); ey = -wy/2*np.cos(np.linspace(0, np.pi, ny+1))
        self.x0, self.y0 = [a.ravel() for a in np.meshgrid(ex[:-1], ey[:-1], indexing="ij")]
        self.x1, self.y1 = [a.ravel() for a in np.meshgrid(ex[1:], ey[1:], indexing="ij")]
        self.A = (self.x1-self.x0)*(self.y1-self.y0); self.sigma = sigma
        cx, cy = (self.x0+self.x1)/2, (self.y0+self.y1)/2
        self.R = rect_potential(cx, cy, 0*cx, self.x0, self.x1, self.y0, self.y1, sigma)
        w = np.linalg.solve(self.R, np.ones(len(cx))); self.Rs = 1/w.sum()
        self.w_metal = w/w.sum(); self.w_uniform = self.A/self.A.sum()
    def G(self, x, y, z):
        """(npoints, npatch) V/A"""
        x, y, z = np.broadcast_arrays(np.asarray(x,float), y, z)
        return rect_potential(x, y, z, self.x0, self.x1, self.y0, self.y1, self.sigma)
    def interface_modes(self, C, Rextra=0.0):
        """patch currents for a 1 V step: I(t)=sum_k M[:,k] exp(-l_k t)."""
        R = self.R + Rextra
        A = np.linalg.solve(R, np.diag(1/(C*self.A/self.A.sum())))
        l, U = np.linalg.eig(A); l, U = l.real, U.real
        i0 = np.linalg.solve(R, np.ones(len(self.A)))
        return l, U*np.linalg.solve(U, i0)[None, :]

def point(x, y, z, sigma=1.5):
    return 1/(2*np.pi*sigma*np.sqrt(np.asarray(x,float)**2 + y*y + z*z))
