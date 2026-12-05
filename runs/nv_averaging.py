"""NV idea 5 (Dec 5), SIMULATED: averaging needed for the axon's field.
Uses B_axon by depth from results/runs/magnetic_signature. eta 15 pT/sqrt(Hz)
(Barry et al. 2016); 1 and 0.3 pT/sqrt(Hz) hypothetical.
Writes results/runs/nv_averaging/nv_averaging.json."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nv_uses import averaging_time, trials_needed

ROOT = os.path.join(os.path.dirname(__file__), "..")
ETAS = [15e-12, 1e-12, 0.3e-12]
T_EFF = 1e-3
RATE_HZ = 10.0                        # ASSUMED stimulus repetition rate


def main():
    ms = json.load(open(os.path.join(ROOT, "results", "runs", "magnetic_signature", "magnetic_signature.json")))
    bax = sorted({(r["depth_um"], r["B_axon_T"]) for r in ms["rows"]})
    rows = []
    for dep, B in bax:
        for eta in ETAS:
            for snr in (1.0, 5.0):
                n = float(trials_needed(B, T_EFF, snr, eta))
                rows.append({"depth_um": dep, "B_axon_pT": B * 1e12, "eta_pT_per_rtHz": eta * 1e12, "snr": snr,
                             "averaging_time_s": float(averaging_time(B, snr, eta)), "trials": n,
                             "minutes_at_rate": n / RATE_HZ / 60})
    out = {"label": "SIMULATED", "t_eff_s": T_EFF, "rate_Hz_ASSUMED": RATE_HZ, "rows": rows}
    d = os.path.join(ROOT, "results", "runs", "nv_averaging"); os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "nv_averaging.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    for r in main()["rows"]:
        print(r["depth_um"], round(r["B_axon_pT"], 2), r["eta_pT_per_rtHz"], r["snr"], int(r["trials"]), round(r["minutes_at_rate"], 1))
