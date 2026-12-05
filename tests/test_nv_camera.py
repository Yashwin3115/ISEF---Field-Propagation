"""NV idea 1: the field under the chip does not depend on the return position."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from nv_camera import sink_field, return_visibility, source_feed_field


def main():
    ok = True
    I = 9.33e-6
    pts = np.array([[200e-6, 0, -10e-6], [0, 300e-6, -10e-6]])
    # a return very far away: the q-dependent part is ~0
    far = np.max(np.linalg.norm(sink_field([0, 0, 1.0], I, pts, n=(24, 20, 40)), axis=1))
    c1 = far < 1e-4 * np.min(np.linalg.norm(source_feed_field(I, pts), axis=1))
    print("far return: q-dependent field negligible:", c1); ok &= c1
    v = return_visibility([3e-3, 0, 1e-3], I, pts, grids=((24, 20, 40), (48, 40, 80)))
    c2 = max(v) < 0.005
    print("return at 3 mm: q-dependent part < 0.5% of the pad+feed field:", c2, v); ok &= c2
    Bz = sink_field([1e-3, 2e-3, 0.3e-3], I, pts, n=(48, 40, 80))[:, 2]
    c3 = np.max(np.abs(Bz)) < 1e-4 * np.min(np.linalg.norm(source_feed_field(I, pts), axis=1))
    print("Bz below the plane ~0:", c3); ok &= c3
    print("ALL PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
