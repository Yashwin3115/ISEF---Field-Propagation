"""NV idea 5: averaging needed for the axon field."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from nv_uses import averaging_time, trials_needed


def main():
    ok = True
    c1 = np.isclose(averaging_time(15e-12, 1.0, 15e-12), 1.0)
    print("B = eta -> 1 s for SNR 1:", c1); ok &= c1
    c2 = trials_needed(20e-12, 1e-3, 1.0, 15e-12) == np.ceil(0.5625 / 1e-3)
    print("trials = (eta/B)^2 / t_eff:", c2); ok &= c2
    c3 = trials_needed(2e-12, 1e-3, 5.0) == 100 * trials_needed(20e-12, 1e-3, 5.0) or \
        abs(trials_needed(2e-12, 1e-3, 5.0) / trials_needed(20e-12, 1e-3, 5.0) - 100) < 0.01
    print("10x weaker field -> 100x trials:", c3); ok &= c3
    print("ALL PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
