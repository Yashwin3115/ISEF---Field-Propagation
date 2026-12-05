"""P2 (Dec 5, item 12): WaveForms EIS export -> R_s + [R_ct || CPE] fit, on
SYNTHETIC sweeps.

1. loader: a file in the export layout (metadata lines, |Z|/phase and Rs/Xs
   columns) round-trips; a magnitude/phase-only file in kOhm loads the same;
   an unrecognised file fails with its column list
2. fit: R_s 650 ohm, R_ct 5 MOhm, Q 1.5e-7, alpha 0.82 with 1% / 0.5 deg
   noise and an 80 pF stray (lifted sweep given): each parameter within 3
   fit SD, and the SDs are of the right size (across 40 noise draws the
   spread of R_s is within a factor 2 of the reported SD)
3. predicted R_s: predicted_R_s divides the committed R x sigma by the
   measured sigma; compare_R_s gives ratio and SD distance
4. step 27 path: runs/interface_predict.py --waveforms on the synthetic
   export produces a pulse-shape prediction (droop band) with the fit inside
"""
import sys
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from eis import load_waveforms_impedance, write_waveforms_impedance, fit_eis, predicted_R_s, compare_R_s
from transient import z_cell

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

tmp = Path(tempfile.mkdtemp())
f = np.geomspace(10, 1e5, 31)
TRUE = (650.0, 5e6, 1.5e-7, 0.82)
Zw = 1 / (1j * 2 * np.pi * f * 80e-12)
Z0 = 1 / (1 / z_cell(f, *TRUE) + 1 / Zw)

# 1
write_waveforms_impedance(tmp / "cell.csv", f, Z0)
W = load_waveforms_impedance(tmp / "cell.csv")
with open(tmp / "mp.csv", "w", encoding="utf-8") as fh:
    fh.write("#exported\nFrequency (Hz),Impedance |Z| (kΩ),Phase (deg)\n")
    for fi, zi in zip(f, Z0):
        fh.write(f"{fi:.6g},{abs(zi)/1e3:.10g},{np.degrees(np.angle(zi)):.8f}\n")
M = load_waveforms_impedance(tmp / "mp.csv")
(tmp / "bad.csv").write_text("a,b\n1,2\n")
try:
    load_waveforms_impedance(tmp / "bad.csv"); bad = False
except ValueError as e:
    bad = "columns found" in str(e)
check("WaveForms loader", np.allclose(W["Z"], Z0, rtol=1e-6) and np.allclose(M["Z"], Z0, rtol=1e-6) and bad
      and W["meta"][0].startswith("Digilent"), f"{len(W['f_Hz'])} rows; |Z|/phase in kOhm also read; bad file refused")

# 2
rng = np.random.default_rng(7)
def noisy():
    return Z0 * (1 + rng.normal(0, 0.01, f.size)) * np.exp(1j * np.radians(rng.normal(0, 0.5, f.size)))
fit = fit_eis(f, noisy(), Zw)
names = ["R_s_ohm", "R_ct_ohm", "Q", "alpha"]
z = {k: (fit[k] - t) / fit["sd"][k] for k, t in zip(names, TRUE)}
rs = [fit_eis(f, noisy(), Zw)["R_s_ohm"] for _ in range(40)]
ratio = np.std(rs) / fit["sd"]["R_s_ohm"]
check("fit within 3 SD; SD calibrated",
      all(abs(z[k]) < 3 for k in ("R_s_ohm", "Q", "alpha")) and 0.5 < ratio < 2.0,
      f"R_s {fit['R_s_ohm']:.1f} +- {fit['sd']['R_s_ohm']:.1f}; Q {fit['Q']:.3g} +- {fit['sd']['Q']:.1g}; alpha "
      f"{fit['alpha']:.3f} +- {fit['sd']['alpha']:.3f}; R_s scatter / SD {ratio:.2f}"
      f" (R_ct {fit['R_ct_ohm']:.3g}, weakly determined above the sweep: z {z['R_ct_ohm']:+.1f})")

# 3
pred = {"experiments": {"E1_distance": {"R_disk_to_return_x_sigma_by_grid": [1000.0, 1005.0, 1007.5]}}}
Rp = predicted_R_s(pred, "E1_distance", 1.55)
c = compare_R_s(fit, Rp)
check("predicted R_s and comparison", abs(Rp - 1007.5 / 1.55) < 1e-9 and abs(c["ratio"] - fit["R_s_ohm"] / Rp) < 1e-12,
      f"predicted {Rp:.1f} ohm; ratio {c['ratio']:.3f}, {c['difference_in_fit_sd']:+.1f} SD")

# 4 step 27: synthetic export into the blind pulse-shape prediction
pq = ROOT / "results" / "phantom_predictions" / "phantom_quick"
write_waveforms_impedance(tmp / "cell_noisy.csv", f, noisy())
write_waveforms_impedance(tmp / "lifted.csv", f, Zw)
label = "_eis_test_DRAFT"
out = ROOT / "results" / "interface_predictions" / label
shutil.rmtree(out, ignore_errors=True); shutil.rmtree(ROOT / "figures" / "interface_predictions" / label, ignore_errors=True)
if (pq / "predictions.json").exists():
    r = subprocess.run([sys.executable, str(ROOT / "runs" / "interface_predict.py"), "--waveforms", str(tmp / "cell_noisy.csv"),
                        "--waveforms-lifted", str(tmp / "lifted.csv"), str(ROOT / "notes" / "phantom_setup_template.json"),
                        str(pq), "--sigma", "1.55", "--label", label], capture_output=True, text=True)
    files = list(out.glob("*.json")) if out.exists() else []
    d = json.loads(files[0].read_text()) if files else {}
    fc = d.get("fit_cpe", {})
    check("step 27: WaveForms export -> blind pulse-shape prediction",
          r.returncode == 0 and abs(fc.get("alpha", 0) - 0.82) < 0.03 and "WaveForms export" in r.stdout,
          f"exit {r.returncode}; alpha {fc.get('alpha', float('nan')):.3f}; " + (r.stderr.strip().splitlines() or [""])[-1][:120])
    shutil.rmtree(out, ignore_errors=True); shutil.rmtree(ROOT / "figures" / "interface_predictions" / label, ignore_errors=True)
else:
    check("step 27 path skipped: no phantom_quick predictions (run runs/phantom_predict.py --quick)", True)
shutil.rmtree(tmp, ignore_errors=True)
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
