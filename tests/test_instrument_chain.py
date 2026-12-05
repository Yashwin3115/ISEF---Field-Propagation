"""Measurement chain (Dec 5): Analog Discovery 3 + x100 preamp.

1. the setup describes the AD3 (14-bit, +-2.5 V range with a 0.336 mV step,
   +-25 V range, 1 MOhm || 24 pF), its +-5 V generator, the 100 kOhm and
   47 kOhm series resistors (~50 and ~106 uA), and channel 2 measuring the
   current on the +-25 V range
2. the preamp entries and the depth-stop repeatability are REQUIRED blanks:
   a committed run refuses (runs/phantom_predict.py exits with REFUSED before
   writing anything); --quick uses provisional stand-ins and lists them
3. with the inputs filled (DC coupling): the step at the probe is the AD3
   step / gain; AC coupling without a measured corner is refused
4. AC coupling with a measured corner: the plateau correction factor equals a
   direct numerical average of the high-pass step response, and predict_rows
   divides the reading by it
5. the offset hole row (3.5, 4.0, 4.5 mm) is in the recording distances
"""
import sys
import json
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phantom import load_setup, missing_inputs, measurement_chain, ac_coupling_factor
from phantom_analysis import predict_rows

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

# 1
s = load_setup()
inst = s["instrument"]
I_norm = inst["generator_max_amplitude_V"] / inst["series_resistor_ohm"]
I_hi = inst["generator_max_amplitude_V"] / inst["series_resistor_high_current_ohm"]
check("AD3 block", inst["adc_bits"] == 14 and inst["lsb_low_range_V"] == 0.336e-3 and inst["range_high_V"] == 25.0
      and inst["input_resistance_ohm"] == 1e6 and inst["input_capacitance_F"] == 24e-12
      and inst["generator_max_amplitude_V"] == 5.0 and abs(I_norm - 50e-6) < 1e-9 and abs(I_hi - 106.4e-6) < 0.1e-6
      and "channel 2" in inst["current_measurement"] and "not through the preamp" in inst["current_measurement"],
      f"14-bit, step {inst['lsb_low_range_V']*1e3:.3f} mV; {I_norm*1e6:.0f} uA and {I_hi*1e6:.0f} uA")

# 2
miss = missing_inputs(s)
try:
    measurement_chain(s, quick=False); refused = False
except SystemExit as e:
    refused = "REFUSED" in str(e)
q = measurement_chain(s, quick=True)
r = subprocess.run([sys.executable, str(ROOT / "runs" / "phantom_predict.py"), "--label", "_refuse_DRAFT"],
                   capture_output=True, text=True)
outdir = ROOT / "results" / "phantom_predictions" / "_refuse_DRAFT"
check("required blanks: committed run refused, quick run provisional",
      len([m for m in miss if not m.startswith("experiments.")]) == 6 and refused and r.returncode != 0 and "REFUSED" in (r.stderr + r.stdout)
      and not outdir.exists() and "preamp.gain" in q["provisional"]
      and "uncertainties.probe_height_sd_mm" in q["provisional"],
      f"{len(miss)} blanks: {', '.join(m.split(' (')[0] for m in miss)}")

# 3
f = json.loads(json.dumps(s))
f["instrument"]["preamp"].update(gain=101.3, input_impedance_ohm=10e6, input_noise_V_rms=4e-6,
                                 bandwidth_Hz=20e3, coupling="DC")
f["uncertainties"]["probe_height_sd_mm"] = 0.08
for e in f["experiments"].values():
    if isinstance(e, dict) and e.get("planned_inputs"):
        e["inputs_confirmed"] = True
c = measurement_chain(f)
fa = json.loads(json.dumps(f)); fa["instrument"]["preamp"]["coupling"] = "AC"
try:
    measurement_chain(fa); ac_refused = False
except SystemExit:
    ac_refused = True
check("filled inputs: step at the probe = AD3 step / gain; AC without a corner refused",
      not c["provisional"] and abs(c["lsb_at_probe_V"] - 0.336e-3 / 101.3) < 1e-15 and ac_refused
      and c["probe_height_sd_mm"] == 0.08,
      f"step {c['lsb_at_probe_V']*1e6:.3f} uV, noise {c['noise_at_probe_V']*1e6:.2f} uV, "
      f"largest probe signal {c['largest_probe_signal_V']*1e3:.1f} mV")

# 4
fc, pw = 30.0, 500e-6
tau = 1 / (2 * np.pi * fc)
t = np.linspace(0.25 * pw, 0.75 * pw, 200001)
num = float(np.mean(np.exp(-t / tau)))
k = ac_coupling_factor(fc, pw)
pred = {"experiments": {"E1": {"rows": [{"distance_mm": 5.0, "G_A_per_m": 30.0, "G_A_lo_per_m": 29.0,
                                         "G_A_hi_per_m": 31.0, "G_B_per_m": 20.0, "G_B_lo_per_m": 19.0,
                                         "G_B_hi_per_m": 21.0}]}},
        "measurement_chain": {"coupling": "AC", "ac_coupling_factor_by_pulse_us": {"500": k}}, "setup": {}}
sess = [{"session": 1.0, "sigma_start": 1.5, "sigma_end": 1.5, "sigma_rel_sd": 0.005}]
V_dc = 5e-5 * 30.0 / 1.5
rr = predict_rows([{"part": 6.0, "session": 1.0, "layout": "E1", "position": 0.0, "condition": "A",
                    "pulse_width_us": 500.0, "current_A": 5e-5, "plateau_V": V_dc * k, "noise_floor_V": 1e-7}],
                  sess, pred)[0]
check("AC coupling: correction factor and its use in predict_rows",
      abs(k / num - 1) < 1e-6 and abs(rr["plateau_V"] / V_dc - 1) < 1e-12 and rr["covered"]
      and ac_coupling_factor(None, pw) == 1.0,
      f"30 Hz corner, 500 us phase: factor {k:.5f} (numerical {num:.5f}); recorded {V_dc*k*1e3:.4f} mV -> "
      f"{rr['plateau_V']*1e3:.4f} mV")

# 5
d = s["part6"]["recording_distances_mm"]
check("offset hole row in the distances", all(x in d for x in (3.5, 4.0, 4.5)) and d == sorted(d) and len(d) == 15,
      f"{len(d)} distances: {d}")

print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
