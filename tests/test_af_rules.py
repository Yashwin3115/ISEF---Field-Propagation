"""Items 9-10 (Dec 5): activating-function tools, SYNTHETIC.

1. af_drive on a point-source line (Phi = 1/(2 pi sigma r)) with a cathodic
   unit current: the drive equals 1/(2 pi sigma h^3) x |i_min| (fine dx)
2. a K/D rule calibrated at one point reproduces that point exactly and scales
   as 1/D elsewhere
3. P4 peaks: point source vs closed form 1/(2 pi h^3) < 1e-4; both disks tend
   to the point source far away (h = 20 a: within 1%); at 1 um the disks'
   peaks are far below the point source's (Newman above uniform? reported)
"""
import sys
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "runs" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
afm, afp = load("af_map"), load("af_peak_height")

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

sigma, h = 1.5, 3e-6
x = np.linspace(-200e-6, 200e-6, 8001)
Phi = (1 / (2 * np.pi * sigma * np.sqrt(x ** 2 + h ** 2)))[:, None]
iu = np.zeros(100); iu[10:20] = 2e-6; iu[20:30] = -3e-6
D = afm.af_drive(Phi, iu, x[1] - x[0])[0]
exact = 3e-6 / (2 * np.pi * sigma * h ** 3)
check("activating-function drive, point source", abs(D / exact - 1) < 1e-3, f"{D:.4e} vs {exact:.4e}")

Ds = np.array([D, D / 2, D * 3]); th_ref = 0.2
K = th_ref * Ds[0]; pred = K / Ds
check("one-point calibration", abs(pred[0] - th_ref) < 1e-15 and abs(pred[1] / th_ref - 2) < 1e-12,
      "K/D: exact at the calibration point, 1/D elsewhere")

a = afp.A_DISK
hs = np.array([0.5, 1, 5, 20]) * 1e-6
pk = [afp.af_peak(afp.G_point, hh)[0] for hh in hs]
cl = 1 / (2 * np.pi * hs ** 3)
far = 20 * a
pp, pn, pu = afp.af_peak(afp.G_point, far)[0], afp.af_peak(afp.G_newman, far)[0], afp.af_peak(afp.G_uniform, far)[0]
n1, u1, p1 = afp.af_peak(afp.G_newman, 1e-6)[0], afp.af_peak(afp.G_uniform, 1e-6)[0], afp.af_peak(afp.G_point, 1e-6)[0]
check("P4 peaks: point closed form; disks -> point far away; disks << point at 1 um",
      np.max(np.abs(np.array(pk) / cl - 1)) < 1e-4 and abs(pn / pp - 1) < 0.01 and abs(pu / pp - 1) < 0.01
      and p1 / n1 > 10 and p1 / u1 > 10,
      f"far (h = 20a): Newman/point {pn/pp:.4f}, uniform/point {pu/pp:.4f}; at 1 um point/Newman {p1/n1:.1f}, "
      f"point/uniform {p1/u1:.1f}")
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
