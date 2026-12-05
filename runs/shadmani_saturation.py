"""Plan step 6 / Part 3B (Dec 5, item 17): predicted saturation radius on the
Shadmani et al. 2019 dual-mode chip against its published measurement.

Published (Shadmani et al. 2019, IEEE TBME 66(9):2481, PMC6711758, Fig. 10):
saturation "within a radius of up to 5 electrodes (67.5 um)" of the
stimulation site, 13.5 um pitch, 3 x 7.5 um Pt-black electrodes, 450 kOhm.

Model: the dual-mode chip in src/maxone.py (59,760 electrodes, pad 3 x 7.5 um,
ASSUMED orientation), stimulating electrode at the array centre, the same
medium and well as the MaxOne provisional model (3.5 mm, 1.5 S/m; ASSUMED for
this chip), three returns. The artifact at electrode k is Z_k i(t), with i(t)
from the interface circuit (C from 450 kOhm at 1 kHz). A recording channel
saturates if the peak |Z_k i| exceeds its input range. The saturation radius
is the largest distance (in electrodes) at which a channel saturates.

The stimulation amplitude and the amplifier's input range in that experiment
are REQUIRED inputs that are blank (SHADMANI_INPUTS). Until they are filled
from the paper, the result is a FAMILY of radii over plausible values, and
the comparison reports which (amplitude, range) pairs give 5 electrodes. It
is not a verdict.

    python runs/shadmani_saturation.py [--quick] [--amplitude-mV A --range-mV R]
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from maxone import transfer_run, CHIPS, um, mm
from interface import capacitance_from_impedance, pulse_summary

QUICK = "--quick" in sys.argv
CHIP = "DualMode (Shadmani 2019, 3x7.5)"
SHADMANI_INPUTS = {"stim_amplitude_mV": None, "amplifier_input_range_mV": None, "phase_us": None,
                   "note": "fill from Shadmani et al. 2019 (Methods) before quoting a verdict"}
AMPS_MV = [100, 200, 400, 600, 800, 1000]
RANGES_MV = [1, 3, 10, 30]
PUBLISHED_RADIUS_EL, PUBLISHED_RADIUS_UM = 5, 67.5
NAME = "shadmani_saturation_quick" if QUICK else "shadmani_saturation"
OUT = ROOT / "results" / "runs" / NAME
OUT.mkdir(parents=True, exist_ok=True)


def opt(name, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else None


def radius_el(Z, dist_el, I_peak, rng_V):
    sat = np.abs(Z) * I_peak > rng_V
    sat &= dist_el > 0.5
    return float(dist_el[sat].max()) if sat.any() else 0.0


def run():
    t0 = time.time()
    c = CHIPS[CHIP]
    pitch = c["pitch"]
    stim = (c["n_cols"] // 2, c["n_rows"] // 2)
    grid = dict(n_pad=3, growth=1.3, h_array=150 * um, h_far=1.5 * mm) if QUICK else \
        dict(n_pad=6, growth=1.15, h_array=60 * um, h_far=0.7 * mm)
    rets = ["top_plate"] if QUICK else ["top_plate", "well_wall", "periphery"]
    phase = (SHADMANI_INPUTS["phase_us"] or 200.0) * 1e-6
    C = capacitance_from_impedance(c["z_1kHz"][0])
    A_in, R_in = opt("--amplitude-mV"), opt("--range-mV")
    res = {}
    for ret in rets:
        f = transfer_run({"chip": CHIP, "stim_col_row": stim, "return": ret}, verbose=False, **grid)
        d_el = f["distance_m"] / pitch
        near = d_el < 40
        Z = f["transfer_ohm"][near]; dd = d_el[near]
        fam = {}
        for A in AMPS_MV:
            Ip = pulse_summary(A * 1e-3, phase, f["R_solution_ohm"], C)["peak_current_A"]
            fam[str(A)] = {str(R): radius_el(Z, dd, Ip, R * 1e-3) for R in RANGES_MV}
            fam[str(A)]["peak_current_uA"] = Ip * 1e6
        match = [(A, R) for A in AMPS_MV for R in RANGES_MV if abs(fam[str(A)][str(R)] - PUBLISHED_RADIUS_EL) <= 1.0]
        res[ret] = {"R_solution_ohm": f["R_solution_ohm"], "radius_electrodes": fam, "pairs_within_1_electrode_of_5": match}
        if A_in and R_in:
            Ip = pulse_summary(A_in * 1e-3, phase, f["R_solution_ohm"], C)["peak_current_A"]
            res[ret]["filled_inputs_radius_electrodes"] = radius_el(Z, dd, Ip, R_in * 1e-3)
        print(f"{ret}: R_sol {f['R_solution_ohm']/1e3:.1f} kOhm; radius (electrodes) by amplitude x range:")
        for A in AMPS_MV:
            print(f"   {A:5d} mV: " + "  ".join(f"+-{R} mV {fam[str(A)][str(R)]:5.1f}" for R in RANGES_MV))
        print(f"   pairs giving 5 +- 1 electrodes (published 67.5 um): {match}")
    out = {"published": {"radius_electrodes": PUBLISHED_RADIUS_EL, "radius_um": PUBLISHED_RADIUS_UM,
                         "source": CHIPS[CHIP]["source"]},
           "required_inputs": SHADMANI_INPUTS, "verdict": None if not (A_in and R_in) else
           {ret: abs(v.get("filled_inputs_radius_electrodes", -99) - PUBLISHED_RADIUS_EL) <= 1.0 for ret, v in res.items()},
           "verdict_note": "no verdict until the experiment's amplitude and amplifier range are filled from the paper",
           "assumed": "medium 3.5 mm, 1.5 S/m, 19 mm well, pad orientation; interface C from 450 kOhm at 1 kHz; "
                      f"phase {phase*1e6:.0f} us",
           "by_return": res, "radius_window_electrodes": 40,
           "radius_window_note": "a radius of 40 means saturation reaches the edge of the 40-electrode window (a lower bound)",
           "quick": QUICK, "runtime_s": time.time() - t0}
    (OUT / "shadmani_saturation.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}/shadmani_saturation.json ({time.time()-t0:.0f} s)")
    return out


if __name__ == "__main__":
    run()
