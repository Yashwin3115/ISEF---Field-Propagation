"""NV idea 2 (Dec 5), SIMULATED: an NV magnetometer under the recording site
as a reference for removing the stimulus artifact. Compares the methods of
src/nv_reference.py with the S1 detector (k = 5 x MAD) and an NV sensitivity
sweep. NV sensitivity eta = 15 pT/sqrt(Hz): Barry et al. 2016, PNAS 113:14133;
the lower values are hypothetical improvements.
Writes results/runs/nv_reference[_quick]/nv_reference.json."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from interface import capacitance_from_impedance
from nv_reference import simulate, clean_all, score, residual_rms, ETA

ROOT = os.path.join(os.path.dirname(__file__), "..")
RHO = [20.0, 50.0, 100.0]
NOISE_V = [2.5e-6, 5e-6, 10e-6, 20e-6, 40e-6]
ETAS = [15e-12, 5e-12, 1e-12, 0.3e-12]
METHODS = ["none", "physics + tail", "NV shape + tail", "NV-informed + tail", "NV raw"]


def main(quick=False):
    t0 = time.time()
    ms = json.load(open(os.path.join(ROOT, "results", "runs", "magnetic_signature", "magnetic_signature.json")))
    st = ms["stimulus"]
    A_V, R_sol, C = st["threshold_V"], st["R_solution_ohm"], capacitance_from_impedance(300e3)
    rows_by_rho = {r["rho_um"]: r for r in ms["follow_up_time_and_feed"]["rows"]}
    n = 200 if quick else 400
    rhos, noises, etas = (RHO[:1], NOISE_V[1:2], ETAS[::3]) if quick else (RHO, NOISE_V, ETAS)
    rows = []
    for rho in rhos:
        G, kB = rows_by_rho[rho]["G_V_per_A"], rows_by_rho[rho]["kB_T_per_A"]["vertical feed"]
        for nv_ in noises:
            for eta in etas:
                rng = np.random.default_rng(int(rho * 1000 + nv_ * 1e7 + eta * 1e13))
                sim = simulate(n, G, kB, A_V, R_sol, C, nv_, rng, eta=eta)
                half = np.arange(n) < n // 2
                cal, test = (~sim["has"]) & half, ~half
                out, info = clean_all(sim, cal, G, A_V, R_sol, C, eta=eta)
                res = {}
                for m in METHODS:
                    sc = score(out[m], sim, test)
                    res[m] = {"P": sc["precision"], "R": sc["recall"], "F1": sc["f1"] or 0.0,
                              "residual_rms_uV": 1e6 * residual_rms(out[m], sim, cal)}
                rows.append({"rho_um": rho, "noise_uV": nv_ * 1e6, "eta_pT_per_rtHz": eta * 1e12, "methods": res, "info": info})
                print(rho, nv_ * 1e6, eta * 1e12, {m: round(res[m]["F1"], 3) for m in METHODS}, flush=True)
    out = {"label": "SIMULATED", "nv_source": "Barry et al. 2016, PNAS 113:14133 (15 pT/sqrt(Hz)); lower eta hypothetical",
           "n_trials": n, "assumed": {"recording_tail_fraction": 0.01, "recording_tail_tau_s": 1e-3, "trial_variation_rel": 0.05,
                                       "spike_uV": 50, "axon_B_pT": 20}, "rows": rows, "runtime_s": time.time() - t0}
    d = os.path.join(ROOT, "results", "runs", "nv_reference" + ("_quick" if quick else ""))
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "nv_reference.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    main("--quick" in sys.argv)
