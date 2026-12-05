"""Quasi-static check (plan P1, Dec 5): is the conduction (Poisson)
equation valid for the phantom and the chip at the stimulus frequencies?

For a medium with conductivity sigma and permittivity eps at angular
frequency omega:
  displacement / conduction current   omega eps / sigma
  charge relaxation time              eps / sigma
  skin depth                          sqrt(2 / (omega mu0 sigma))
  wavelength in the medium            2 pi / Re(k),  k = sqrt(-i omega mu0 (sigma + i omega eps))
The quasi-static (conduction-only) model is valid when omega eps / sigma << 1
and the skin depth and wavelength are much larger than the tank.
"""
import numpy as np

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi


def quasistatic_numbers(sigma, eps_r, f_Hz, size_m):
    w = 2 * np.pi * f_Hz
    eps = eps_r * EPS0
    k = np.sqrt(-1j * w * MU0 * (sigma + 1j * w * eps))
    lam = 2 * np.pi / abs(k.real)
    delta = np.sqrt(2 / (w * MU0 * sigma))
    return {"f_Hz": f_Hz, "sigma_S_per_m": sigma, "eps_r": eps_r,
            "omega_eps_over_sigma": w * eps / sigma, "relaxation_time_s": eps / sigma,
            "skin_depth_m": delta, "skin_depth_over_size": delta / size_m,
            "wavelength_m": lam, "wavelength_over_size": lam / size_m,
            "attenuation_over_size": float(np.exp(-abs(k.imag) * size_m))}
