"""R2 (Dec 5, item 14): measurement-chain calibration on a resistor network.

    python runs/calibrate_network.py notes/calibration_network.json data/phantom/calibration.csv \\
        --current 1.06e-4 [--current-sd 0.005] [--gain 101.3] [--offset] [--label <name>]
    python runs/calibrate_network.py --demo       synthetic readings, testing only

Network file: src/calibration.TEMPLATE layout (resistor values measured with a
multimeter go in measured_ohm; a committed calibration REFUSES while any is
blank). Readings CSV columns: node, V_reading (volts at the AD3), V_sd.
Readings are divided by the preamp gain (--gain, the measured value) to give
volts at the probe. The fitted gain correction should be 1 within its SD; a
node outside its band means a wiring or chain fault, found before any
phantom reading is trusted.

OUTPUT results/calibration/<label>/calibration.json
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from calibration import calibrate, TEMPLATE, missing_measurements, network_band
from phantom_analysis import read_csv


def opt(name, default=None, cast=str):
    if name in sys.argv:
        k = sys.argv.index(name); v = cast(sys.argv[k + 1]); del sys.argv[k:k + 2]; return v
    return default


def main():
    demo = "--demo" in sys.argv
    fit_off = "--offset" in sys.argv
    sys.argv = [a for a in sys.argv if a not in ("--demo", "--offset")]
    I = opt("--current", None, float); Isd = opt("--current-sd", 0.005, float)
    gain = opt("--gain", 100.0, float); label = opt("--label", "calibration_demo" if demo else time.strftime("cal_%Y%m%d_%H%M"))
    if demo:
        net = json.loads(json.dumps(TEMPLATE)); I = I or 1.06e-4
        nom, lo, hi = network_band(net, I)
        rng = np.random.default_rng(3)
        y = nom * 1.004 + rng.normal(0, 3e-7, len(nom)); sd = np.full(len(nom), 3e-7)
        print("DEMO: synthetic readings (chain 0.4% high). Not a calibration.")
    else:
        if len(sys.argv) < 3 or I is None:
            sys.exit(__doc__)
        net = json.loads(Path(sys.argv[1]).read_text())
        miss = missing_measurements(net)
        if miss:
            sys.exit("REFUSED: resistor values not measured -- " + ", ".join(miss))
        rows = {int(r["node"]): r for r in read_csv(sys.argv[2])}
        y = np.array([rows[k]["V_reading"] / gain for k in net["probe_nodes"]])
        sd = np.array([rows[k]["V_sd"] / gain for k in net["probe_nodes"]])
    res = calibrate(net, y, sd, I, Isd, fit_offset=fit_off)
    for k, n_, l_, h_, v, ok in zip(net["probe_nodes"], res["nominal_V"], res["band_lo_V"], res["band_hi_V"],
                                    res["readings_V"], res["inside"]):
        print(f"node {k}: predicted {n_*1e6:10.3f} uV [{l_*1e6:.3f}, {h_*1e6:.3f}], read {v*1e6:10.3f} uV  "
              f"{'inside' if ok else 'OUTSIDE'}")
    print(f"gain correction {res['gain_correction']:.5f} +- {res['gain_correction_sd']:.5f}"
          + (f"; offset {res['offset_V']*1e6:.3f} uV" if fit_off else "") + f"; all inside: {res['all_inside']}")
    o = ROOT / "results" / "calibration" / label; o.mkdir(parents=True, exist_ok=True)
    (o / "calibration.json").write_text(json.dumps({"network": net, "current_A": I, "current_rel_sd": Isd,
                                                    "preamp_gain": gain, "demo": demo, **res}, indent=2))
    print(f"wrote {o.relative_to(ROOT)}/calibration.json")
    return res


if __name__ == "__main__":
    main()
