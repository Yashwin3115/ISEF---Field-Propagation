"""P2 (Dec 5, item 12): fit an EIS sweep exported by WaveForms (AD3
Impedance Analyzer) with R_s + [R_ct || CPE], with uncertainties, and
compare R_s with the field solver's committed prediction.

    python runs/eis_fit.py data/phantom/eis_cell.csv [--lifted data/phantom/eis_lifted.csv] \\
        [--pred results/phantom_predictions/phantom-prediction-v1 --layout E1_distance --sigma 1.52] \\
        [--label <name>]

The predicted R_s for every layout and solution is in predictions.json
(R_s_predicted_ohm_by_solution, at the nominal conductivity). Here it is
recomputed at the conductivity MEASURED in the session (--sigma). The fit
feeds the blind pulse-shape prediction: runs/interface_predict.py
--waveforms <same file>, which is step 27 and is tagged
phantom-interface-prediction-v1.

OUTPUT results/eis/<label>/eis_fit.json
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from eis import load_waveforms_impedance, fit_eis, predicted_R_s, compare_R_s


def opt(name, default=None, cast=str):
    if name in sys.argv:
        k = sys.argv.index(name); v = cast(sys.argv[k + 1]); del sys.argv[k:k + 2]; return v
    return default


def main():
    lifted, pdir = opt("--lifted"), opt("--pred")
    layout, sigma = opt("--layout", "E1_distance"), opt("--sigma", None, float)
    label = opt("--label", time.strftime("eis_%Y%m%d_%H%M"))
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    W = load_waveforms_impedance(sys.argv[1])
    Zl = None
    if lifted:
        L = load_waveforms_impedance(lifted)
        Zl = np.interp(np.log(W["f_Hz"]), np.log(L["f_Hz"]), L["Z"].real) + \
            1j * np.interp(np.log(W["f_Hz"]), np.log(L["f_Hz"]), L["Z"].imag)
    fit = fit_eis(W["f_Hz"], W["Z"], Zl)
    sd = fit["sd"]
    print(f"{len(W['f_Hz'])} frequencies, {W['f_Hz'][0]:.3g}-{W['f_Hz'][-1]:.3g} Hz")
    print(f"R_s  {fit['R_s_ohm']:.2f} +- {sd['R_s_ohm']:.2f} ohm\nR_ct {fit['R_ct_ohm']:.4g} +- {sd['R_ct_ohm']:.2g} ohm\n"
          f"Q    {fit['Q']:.4g} +- {sd['Q']:.2g} S s^alpha\nalpha {fit['alpha']:.4f} +- {sd['alpha']:.4f}\n"
          f"residual {fit['rms_log_residual']:.4f} (log|Z|), {fit['rms_phase_residual_deg']:.2f} deg; "
          f"ideal capacitor residual {fit['ideal_capacitor_fit']['rms_log_residual']:.4f}")
    out = {"file": sys.argv[1], "lifted_file": lifted, "meta": W["meta"], "columns": W["columns"],
           "f_Hz": W["f_Hz"].tolist(), "fit": fit}
    if pdir:
        if sigma is None:
            sys.exit("--sigma (measured in the session) is required with --pred")
        pred = json.loads((Path(pdir) / "predictions.json").read_text())
        out["R_s_comparison"] = compare_R_s(fit, predicted_R_s(pred, layout, sigma))
        out["R_s_comparison"].update({"layout": layout, "sigma_S_per_m": sigma, "predictions": pdir})
        c = out["R_s_comparison"]
        print(f"R_s predicted {c['R_s_predicted_ohm']:.2f} ohm ({layout}, {sigma} S/m): ratio {c['ratio']:.3f}, "
              f"{c['difference_in_fit_sd']:+.1f} fit SD")
    o = ROOT / "results" / "eis" / label
    o.mkdir(parents=True, exist_ok=True)
    (o / "eis_fit.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {o.relative_to(ROOT)}/eis_fit.json")
    return out


if __name__ == "__main__":
    main()
