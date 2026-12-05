"""NV idea 2: NV reference for artifact removal (simulated)."""
import json, os, sys
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))


def main():
    ok = True
    import importlib.util
    spec = importlib.util.spec_from_file_location("nvr_run", os.path.join(ROOT, "runs", "nv_reference.py"))
    run = importlib.util.module_from_spec(spec); spec.loader.exec_module(run)
    out = run.main(quick=True)
    rows = out["rows"]
    hi = [r for r in rows if r["eta_pT_per_rtHz"] == 15.0][0]
    lo = [r for r in rows if r["eta_pT_per_rtHz"] < 1][0]
    c1 = hi["methods"]["physics + tail"]["F1"] > hi["methods"]["none"]["F1"] + 0.1
    print("physics + tail beats raw at 20 um, 5 uV:", c1); ok &= c1
    c2 = hi["info"]["nv_raw_injected_noise_V"] > 5 * 5e-6 and hi["methods"]["NV raw"]["F1"] < 0.1
    print("raw NV subtraction injects more noise than the recording has:", c2, hi["info"]["nv_raw_injected_noise_V"]); ok &= c2
    c3 = abs(lo["methods"]["NV-informed + tail"]["F1"] - lo["methods"]["physics + tail"]["F1"]) < 0.1
    print("at 0.3 pT/rtHz the NV-informed result equals physics + tail within 0.1:", c3); ok &= c3
    c4 = lo["info"]["tau_per_trial_from_nv_rel_sd"] < hi["info"]["tau_per_trial_from_nv_rel_sd"]
    print("better NV sensitivity gives tighter per-trial time constants:", c4); ok &= c4
    print("ALL PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
