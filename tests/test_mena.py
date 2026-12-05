"""Item 6 (Dec 5): Mena 2017 array model and pass rules, SYNTHETIC only.

1. geometry from getElectrodeCoords.m: 512 distinct positions, 60 um minimum
   spacing, extent +-945 x +-450 um; file hash matches SOURCE.md
2. prediction: nominal ~ arcsin law (60 um neighbours = 1 by normalization,
   falls ~1/r); every candidate lies inside the band
3. P1: synthetic Art0 from each candidate pattern (5% gains) passes; an
   electrode-shuffled pattern fails
4. 4B: hybrid passes with a band pattern + 5% gains + 10% unmodelled
   component; shuffled fails (physics variance explained low)
5. step 9: synthetic EIs whose thresholds rise with footprint distance pass;
   shuffled thresholds fail
6. blind guard: before the tag, no Art0.mat / Data.mat anywhere in the
   repository and runs/mena_compare.py refuses; after the tag, the data may
   be present (downloaded for the compare) but must not be tracked by git
"""
import sys
import hashlib
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mena import (electrode_coords, prediction, p1_scores, hybrid_vs_lowrank, synthetic_art, step9_order,
                  step9_score, COORDS_M)

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

# 1
xy = electrode_coords()
d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)); np.fill_diagonal(d, 1)
h = hashlib.sha256(COORDS_M.read_bytes()).hexdigest()
check("geometry", len(xy) == 512 and len(np.unique(np.round(xy * 1e7), axis=0)) == 512
      and abs(d.min() - 60e-6) < 1e-9 and np.allclose(xy.max(0), [945e-6, 450e-6])
      and h in (ROOT / "data" / "mena_geometry" / "SOURCE.md").read_text(),
      f"electrode 404 at {xy[403]*1e6} um; sha256 {h[:12]}...")

# 2
P = prediction()
inside = all(np.all((v >= P["band_lo"] - 1e-12) & (v <= P["band_hi"] + 1e-12)) for v in P["by_return"].values())
k300 = int(np.argmin(np.abs(P["distance_m"] - 300e-6)))
ratio = P["nominal"][k300] * P["distance_m"][k300] / (P["nominal"][np.argsort(P["distance_m"])[1]] * 60e-6)
check("prediction: ~1/r nominal, every candidate inside the band", inside and abs(ratio - 1) < 0.1,
      f"nominal x r at 300 um / at 60 um = {ratio:.3f}; {len(P['by_return'])} candidates")

# 3, 4
shuf = np.random.default_rng(1).permutation(P["nominal"])
p1_ok = [p1_scores(synthetic_art(P, v, extra=0.0, seed=s), P)["pass"] for s, v in enumerate(P["by_return"].values())]
p1_bad = p1_scores(synthetic_art(P, shuf, extra=0.0), P)
check("P1: every band candidate passes, shuffled fails", all(p1_ok) and not p1_bad["pass"],
      f"{sum(p1_ok)}/{len(p1_ok)} pass; shuffled rho {p1_bad['median_spearman']:.2f}")
good = hybrid_vs_lowrank(synthetic_art(P, P["by_return"]["bath ring r = 3 mm in the array plane | distant reference"]), P)
bad = hybrid_vs_lowrank(synthetic_art(P, shuf), P)
check("4B hybrid: band pattern + 5% gains + 10% extra passes; shuffled fails",
      good["pass"] and not bad["pass"],
      f"physics VE {good['median_physics_VE']:.2f} vs {bad['median_physics_VE']:.2f}; "
      f"non-inferior {good['noninferior_fraction']:.2f}")

# 5
rng = np.random.default_rng(3)
i = P["stim_index"]
temps, true_d = [], []
for c in range(24):
    centre = xy[rng.integers(512)]
    dc = np.hypot(*(xy - centre).T)
    amp = np.exp(-dc / 40e-6)
    V = np.outer(amp, np.sin(np.linspace(0, 2 * np.pi, 30)))
    temps.append(V)
dist = step9_order(temps, xy, i)
thr = (dist + 20e-6) ** 1.7 * np.exp(0.1 * rng.normal(size=24))
s_ok = step9_score(dist, thr, n_perm=4000)
s_bad = step9_score(dist, rng.permutation(thr), n_perm=4000)
check("step 9: monotone thresholds pass, shuffled fail", s_ok["pass"] and not s_bad["pass"],
      f"rho {s_ok['spearman']:.2f} (p {s_ok['perm_p']:.4f}) vs {s_bad['spearman']:.2f}")

# 6
mats = [p for p in ROOT.rglob("*.mat") if ".venv" not in p.parts and p.name in ("Art0.mat", "Data.mat")]
tagged = "mena-prediction-v1" in subprocess.run(["git", "-C", str(ROOT), "tag", "--list"], capture_output=True,
                                                text=True).stdout.split()
r = subprocess.run([sys.executable, str(ROOT / "runs" / "mena_compare.py"), "/nonexistent"], capture_output=True, text=True)
tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.mat"], capture_output=True, text=True).stdout.split()
tracked = [t for t in tracked if t.endswith(("Art0.mat", "Data.mat"))]
if tagged:
    check("blind guard", not tracked, f"tag exists; Art0/Data.mat present: {len(mats)}, tracked by git: {len(tracked)}")
else:
    check("blind guard", not mats and r.returncode != 0 and "REFUSED" in r.stdout + r.stderr,
          "no Art0.mat / Data.mat in the repository; compare refused without the tag")

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
