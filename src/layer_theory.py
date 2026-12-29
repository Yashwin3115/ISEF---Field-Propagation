"""Exact formulas for point currents on an insulating floor under a grounded
plate at height h (laterally unbounded). SI units; currents in A, results in V.

ONE ELECTRODE, two forms of the same sum (Poisson / Jacobi theta flip):
  images   phi = I / (2 pi sigma) * sum_n (-1)^n / sqrt(r^2 + (2nh)^2)
  series   phi = I / (pi sigma h) * sum_{m>=0} K0((2m+1) pi r / (2h))
The series is fast at r >~ h; far out its first term gives exp(-r/L) / sqrt(r)
with L = 2h/pi.

ENDLESS ROW, spacing p, current I on every electrode: voltage at one of them
from all the OTHERS. Summing the series over r = jp counts odd divisors:
  V = 2I / (pi sigma h) * [F(a) - F(2a)],  a = pi p / (4h),
  F(x) = sum_n d(n) K0(2 n x),  d(n) = number of divisors of n.
The formula on p. 253 of Ramanujan's lost notebook (also called Koshliakov's
formula) relates F(x) to F(pi^2/x), which is tiny when x is small, so
  V ~ I / (pi sigma p) * [ln(L/p) + gamma] + I ln2 / (2 pi sigma h).
Dropping the tiny terms costs about 0.001% at p = h and 3% at p = 2h.
Poisson summation along the row gives the same result.
"""
import numpy as np
from scipy.special import k0

GAMMA = np.euler_gamma


def decay_length(h):
    return 2 * h / np.pi


def layer_images(r, h, sigma, pairs, current=1.0):
    """Mirror-image sum cut off after `pairs` image pairs (slow far out)."""
    n = np.arange(1, pairs + 1)
    r = np.atleast_1d(np.asarray(r, float))
    s = [1 / q + np.sum(2 * (-1.0) ** n / np.sqrt(q * q + (2 * n * h) ** 2)) for q in r]
    return current * np.array(s) / (2 * np.pi * sigma)


def layer_series(r, h, sigma, terms=None, current=1.0):
    """K0 series. terms=None adds as many as double precision needs at each r."""
    r = np.atleast_1d(np.asarray(r, float))
    if np.any(r <= 0):
        raise ValueError("r must be > 0 (a point source is singular at r = 0)")
    out = []
    for q in r:
        n = terms if terms is not None else int(np.ceil(40 * h / (np.pi * q))) + 1
        out.append(np.sum(k0((2 * np.arange(n) + 1) * np.pi * q / (2 * h))))
    return current * np.array(out) / (np.pi * sigma * h)


def divisor_counts(n_max):
    d = np.zeros(n_max + 1, int)
    for k in range(1, n_max + 1):
        d[k::k] += 1
    return d[1:]


def divisor_sum(x):
    """F(x) = sum_{n>=1} d(n) K0(2 n x), added directly."""
    n = int(np.ceil(20 / x)) + 1
    return float(np.sum(divisor_counts(n) * k0(2 * np.arange(1, n + 1) * x)))


def divisor_sum_flipped(x, keep_tiny=True):
    """F(x) from the p. 253 formula: sqrt(x) (gamma/4 - ln(4y)/4 + F(x)) is the
    same with x and y = pi^2 / x swapped."""
    y = np.pi ** 2 / x
    tiny = divisor_sum(y) if keep_tiny else 0.0
    return (np.pi / x) * ((GAMMA - np.log(4 * x)) / 4 + tiny) - (GAMMA - np.log(4 * y)) / 4


def row_voltage(p, h, sigma, current=1.0):
    """Endless same-sign row, short formula. Use for p <= h."""
    if p > h:
        raise ValueError("short row formula needs p <= h; use row_voltage_exact")
    return current * ((np.log(decay_length(h) / p) + GAMMA) / (np.pi * sigma * p)
                      + np.log(2) / (2 * np.pi * sigma * h))


def row_voltage_exact(p, h, sigma, current=1.0):
    """Endless same-sign row for any spacing (keeps the tiny terms)."""
    a = np.pi * p / (4 * h)
    F = divisor_sum_flipped if a < 1 else divisor_sum
    return 2 * current / (np.pi * sigma * h) * (F(a) - F(2 * a))


def row_voltage_alternating(p, h, sigma, current=1.0):
    """Endless row, neighbours alternating - + - + (this electrode is +), p <= h/2.
    Twice the row of even neighbours (spacing 2p) minus the full row."""
    return 2 * row_voltage(2 * p, h, sigma, current) - row_voltage(p, h, sigma, current)


def row_direct(p, h, sigma, neighbours=None, alternating=False, current=1.0):
    """The same row added electrode by electrode; neighbours = number on each side
    (None = until the rest is negligible)."""
    n = np.arange(1, (neighbours or int(np.ceil(25 * h / p))) + 1)
    s = (-1.0) ** n if alternating else 1.0
    return float(2 * np.sum(s * layer_series(n * p, h, sigma, current=current)))
