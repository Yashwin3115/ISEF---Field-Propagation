"""P5/R5 (Dec 5, item 16): magnetic tools, SYNTHETIC.

1. Ampere, axisymmetric: a point current spreading into a hemisphere of
   fluid (r < 2 mm), fed by a wire along the axis from below. Under the plane
   the Biot-Savart sum (volume quadrature + wire) gives mu0 I / (2 pi rho)
   within 1% at rho = 20-100 um, z = -10 to -100 um (truncation at R is O(rho/R)^2)
2. segment formula: an infinite straight wire (long segment) gives
   mu0 I / (2 pi d); a closed square loop's centre field matches 2 sqrt(2) mu0 I / (pi a)
3. NV: 1 nT -> 28.0 Hz; at 15 pT/sqrt(Hz), 1 nT needs 0.225 ms for SNR 1
4. (item 16b) a semi-infinite wire at its end, perpendicular: mu0 I / (4 pi d)
   (the horizontal-feed geometry); a first-order high-pass leaves a tail after
   a charge-balanced pulse that is smaller (about half at 300 Hz) than after an unbalanced one
5. (item 16b) runs/magnetic_signature.py --quick: the feed + medium split,
   the horizontal-feed case and the time-after-pulse block are written; the
   magnetic artifact follows i(t) (at every time after the pulse its ratio to
   the electric raw ratio is the same constant)
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from magnetic import (biot_savart_volume, biot_savart_segments, ampere_below_plane, hemisphere_source, nv_numbers,
                      MU0)

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

I = 1e-6
src, J, dV = hemisphere_source(I, 1e-8, 2e-3)
pts = np.array([[rho, 0, -z] for rho in (20e-6, 50e-6, 100e-6) for z in (10e-6, 50e-6, 100e-6)])
Bv = biot_savart_volume(src, J, dV, pts)
Bw = biot_savart_segments([[0, 0, -1e3]], [[0, 0, 0]], I, pts)
B = Bv + Bw
ref = ampere_below_plane(I, pts[:, 0])
err = np.abs(B[:, 1] / ref - 1)
check("Ampere below the plane (volume + feed wire)", err.max() < 0.01 and np.abs(B[:, [0, 2]]).max() < 1e-3 * ref.min(),
      f"max dev {err.max()*100:.3f}%; fluid part alone {np.abs(Bv[:,1]/ref).max()*100:.2f}% of the total")

d = 30e-6
Bl = biot_savart_segments([[-1e3, 0, 0]], [[1e3, 0, 0]], 1.0, [[0, d, 0]])[0]
a = 1e-3; c = [[-a/2, -a/2, 0], [a/2, -a/2, 0], [a/2, a/2, 0], [-a/2, a/2, 0]]
Bsq = biot_savart_segments(c, c[1:] + c[:1], 1.0, [[0, 0, 0]])[0]
check("segment formula", abs(np.linalg.norm(Bl) / (MU0 / (2 * np.pi * d)) - 1) < 1e-9
      and abs(Bsq[2] / (2 * np.sqrt(2) * MU0 / (np.pi * a)) - 1) < 1e-12, "infinite wire and square loop exact")

nv = nv_numbers([1e-9])
check("NV shift and averaging time", abs(nv["shift_Hz"][0] - 28.025) < 1e-9 and abs(nv["averaging_time_s_for_SNR1"][0] - 2.25e-4) < 1e-12,
      f"1 nT: {nv['shift_Hz'][0]:.2f} Hz, {nv['averaging_time_s_for_SNR1'][0]*1e3:.3f} ms")
# 4
Bsi = biot_savart_segments([[0, 0, 0]], [[1e3, 0, 0]], 1.0, [[0, d, 0]])[0]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from recovery import highpass
t = np.arange(0, 3e-3, 1e-7)
bal = np.where(t < 2e-4, 1.0, np.where(t < 4e-4, -1.0, 0.0))
unb = np.where(t < 2e-4, 1.0, 0.0)
tail = lambda x: np.abs(highpass(x, 1e7, 300.0)[t > 1e-3]).max()
check("semi-infinite wire; high-pass tail of balanced vs unbalanced pulse",
      abs(np.linalg.norm(Bsi) / (MU0 / (4 * np.pi * d)) - 1) < 1e-9 and tail(bal) < 0.6 * tail(unb),
      f"tail 1 ms after: balanced {tail(bal):.3f}, unbalanced {tail(unb):.3f} (of the pulse height)")

# 5
import json, subprocess
ROOT = Path(__file__).resolve().parent.parent
r = subprocess.run([sys.executable, str(ROOT / "runs" / "magnetic_signature.py"), "--quick"], capture_output=True, text=True)
j = json.loads((ROOT / "results" / "runs" / "magnetic_signature_quick" / "magnetic_signature.json").read_text())
fu = j["follow_up_time_and_feed"]["rows"][0]
q = [x for x in j["rows"] if x["depth_um"] == 10.0][0]
consts = [v["magnetic_ratio_vertical feed"] / v["electric_ratio_HP_None"] for v in fu["after_pulse"].values()
          if v["electric_ratio_HP_None"] > 1e-6]
check("follow-up block written; magnetic follows i(t)",
      r.returncode == 0 and "B_medium_only_T" in q and "B_stim_horizontal_feed_T" in q
      and np.ptp(consts) / np.mean(consts) < 1e-9 and "artifact_below_spike_after_us" in fu,
      f"rho 20 um: feed {q['B_feed_vertical_only_T']*1e9:.1f} nT, medium {q['B_medium_only_T']*1e9:.1f} nT; "
      f"magnetic/electric ratio constant in time = {np.mean(consts):.2f}")
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
