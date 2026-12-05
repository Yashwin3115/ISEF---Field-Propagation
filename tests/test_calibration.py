"""R2 (Dec 5, item 14): resistor-network calibration, SYNTHETIC.

1. solve_network: a two-resistor divider and a current-source ladder match
   their closed forms; a voltage source behind Rs gives the right current
2. calibrate: readings from the true network x 1.012 gain + noise -> the
   fitted gain correction is 1.012 within 2 SD
3. a wrong resistor (the 10 ohm actually 12 ohm) puts the downstream nodes
   the nodes it feeds OUTSIDE their bands
4. the committed path refuses while resistor values are not measured
"""
import sys
import json
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from calibration import solve_network, calibrate, TEMPLATE, network_band

ok_all = True
def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

v, I = solve_network(3, [(1, 2, 1000.0), (2, 0, 1000.0)], {"type": "voltage", "node": 1, "volts": 5.0, "series_ohm": 3000.0})
v2, _ = solve_network(4, [(1, 2, 10.0), (2, 3, 1.0), (3, 0, 1.0)], {"type": "current", "node": 1, "amps": 1e-3})
check("nodal solver vs closed form", abs(I - 1e-3) < 1e-15 and abs(v[2] - 1.0) < 1e-12 and abs(v[1] - 2.0) < 1e-12
      and np.allclose(v2[1:], [12e-3, 2e-3, 1e-3]), f"divider: I {I*1e3:.3f} mA; ladder {v2[1:]*1e3} mV")

net = json.loads(json.dumps(TEMPLATE))
for r in net["resistors"]:
    r["measured_ohm"] = r["nominal_ohm"]; r["measured_sd_ohm"] = r["nominal_ohm"] * 1e-4
I0 = 1.06e-4
nom, lo, hi = network_band(net, I0)
rng = np.random.default_rng(11)
sd = np.full(len(nom), 2e-7)
y = nom * 1.012 + rng.normal(0, 2e-7, len(nom))
c = calibrate(net, y, sd, I0, 0.002)
check("chain gain recovered",
      abs(c["gain_correction"] - 1.012) < 2 * c["gain_correction_sd"] + 1e-4,
      f"gain {c['gain_correction']:.5f} +- {c['gain_correction_sd']:.5f}; nodes (uV) " +
      ", ".join(f"{x*1e6:.2f}" for x in nom))

bad = json.loads(json.dumps(net)); bad["resistors"][2]["measured_ohm"] = 12.0
nb, *_ = network_band(bad, I0)
cb = calibrate(net, nb + rng.normal(0, 2e-7, len(nb)), sd, I0, 0.002)
check("a wrong resistor is caught", not cb["all_inside"] and not all(cb["inside"][1:]),
      f"inside: {cb['inside']}; fitted gain {cb['gain_correction']:.4f}")

r = subprocess.run([sys.executable, str(ROOT / "runs" / "calibrate_network.py"),
                    str(ROOT / "notes" / "calibration_network_template.json"), "nonexistent.csv", "--current", "1e-4"],
                   capture_output=True, text=True)
check("unmeasured resistors refused", r.returncode != 0 and "REFUSED" in (r.stderr + r.stdout),
      (r.stderr.strip().splitlines() or [""])[-1][:100])
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
