"""EIS (P2, Dec 5): read an impedance sweep exported by Digilent WaveForms
(Impedance Analyzer, "Export" to CSV), fit R_s + [R_ct || CPE] with
uncertainties, and compare R_s with the field solver's prediction.

WaveForms export (format ASSUMED from the WaveForms Impedance Analyzer; the
loader looks columns up by name rather than position, so a reordered or
renamed export still loads, and an unrecognised one fails with the list of
columns it found):
  - lines starting with '#' are metadata (device, date, settings): kept
  - one header row, then one row per frequency
  - frequency: a column whose name contains "Freq"
  - impedance as series resistance and reactance (names containing "Rs" and
    "Xs"), or as magnitude and phase (names containing "|Z|" and
    "θ"/"phase"/"deg"); "kΩ"/"MΩ"/"mΩ" units in the header are honoured
  - a phase in degrees; if the header says "rad" it is converted
The fit is transient.fit_cell (least squares on log|Z| and phase); the
parameter SDs come from its covariance of the log-parameters.
"""
import csv
import re
import numpy as np

from transient import fit_cell, z_cell, fit_stray

UNIT = {"mΩ": 1e-3, "mohm": 1e-3, "kΩ": 1e3, "kohm": 1e3, "MΩ": 1e6, "Mohm": 1e6}


def _scale(name):
    for u, s in UNIT.items():
        if u in name:
            return s
    return 1.0


def load_waveforms_impedance(path):
    """Returns {"f_Hz", "Z", "meta", "columns"} from a WaveForms impedance CSV."""
    meta, lines = [], []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for line in fh:
            if line.lstrip().startswith("#"):
                meta.append(line.strip().lstrip("#").strip())
            elif line.strip():
                lines.append(line)
    rows = list(csv.reader(lines))
    head, data = [h.strip() for h in rows[0]], rows[1:]
    def col(*keys, exclude=()):
        for i, h in enumerate(head):
            if any(k.lower() in h.lower() for k in keys) and not any(x.lower() in h.lower() for x in exclude):
                return i
        return None
    i_f = col("freq")
    i_rs, i_xs = col("Rs", exclude=("Rp",)), col("Xs", exclude=("Xp",))
    i_m, i_p = col("|Z|", "Impedance", exclude=("Rs", "Xs")), col("θ", "phase", "deg")
    if i_f is None or not ((i_rs is not None and i_xs is not None) or (i_m is not None and i_p is not None)):
        raise ValueError(f"{path}: unrecognised WaveForms impedance export; columns found: {head}")
    A = np.array([[float(x) if x.strip() not in ("", "nan") else np.nan for x in r] for r in data], float)
    f = A[:, i_f]
    if i_rs is not None and i_xs is not None:
        Z = A[:, i_rs] * _scale(head[i_rs]) + 1j * A[:, i_xs] * _scale(head[i_xs])
    else:
        ph = A[:, i_p] if "rad" in head[i_p].lower() else np.radians(A[:, i_p])
        Z = A[:, i_m] * _scale(head[i_m]) * np.exp(1j * ph)
    ok = np.isfinite(f) & np.isfinite(Z.real) & np.isfinite(Z.imag)
    o = np.argsort(f[ok])
    return {"f_Hz": f[ok][o], "Z": Z[ok][o], "meta": meta, "columns": head}


def write_waveforms_impedance(path, f, Z, meta=("Digilent WaveForms Impedance Analyzer (SYNTHETIC)",)):
    """Writes a file in the assumed export layout (used by the synthetic tests and the demo)."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        for m in meta:
            fh.write(f"#{m}\n")
        fh.write("Frequency (Hz),Trace θ (deg),Trace |Z| (Ω),Trace Rs (Ω),Trace Xs (Ω)\n")
        for fi, zi in zip(f, Z):
            fh.write(f"{fi:.6g},{np.degrees(np.angle(zi)):.6f},{abs(zi):.8g},{zi.real:.8g},{zi.imag:.8g}\n")


def fit_eis(f, Z, Z_lifted=None):
    """CPE fit with 1-SD uncertainties (from the covariance of the log-parameters;
    alpha is fitted directly). Also the ideal-capacitor fit for comparison."""
    fit = fit_cell(f, Z, Z_lifted)
    cap = fit_cell(f, Z, Z_lifted, ideal_capacitor=True)
    sd = np.sqrt(np.clip(np.diag(np.array(fit["cov_log"])), 0, None))
    fit["sd"] = {"R_s_ohm": fit["R_s_ohm"] * sd[0], "R_ct_ohm": fit["R_ct_ohm"] * sd[1], "Q": fit["Q"] * sd[2],
                 "alpha": float(sd[3])}
    fit["rel_sd"] = {"R_s": float(sd[0]), "R_ct": float(sd[1]), "Q": float(sd[2])}
    fit["ideal_capacitor_fit"] = {k: cap[k] for k in ("R_s_ohm", "R_ct_ohm", "Q", "rms_log_residual",
                                                      "rms_phase_residual_deg")}
    fit["stray"] = fit_stray(f, Z_lifted) if Z_lifted is not None else None
    return fit


def predicted_R_s(pred, layout, sigma):
    """The field solver's disk-to-return resistance through the saline (finest grid) at sigma."""
    return pred["experiments"][layout]["R_disk_to_return_x_sigma_by_grid"][-1] / sigma


def compare_R_s(fit, R_pred):
    """Fitted R_s vs prediction: ratio, and how many fit SDs apart."""
    return {"R_s_fit_ohm": fit["R_s_ohm"], "R_s_fit_sd_ohm": fit["sd"]["R_s_ohm"], "R_s_predicted_ohm": R_pred,
            "ratio": fit["R_s_ohm"] / R_pred, "difference_in_fit_sd": (fit["R_s_ohm"] - R_pred) / fit["sd"]["R_s_ohm"]}
