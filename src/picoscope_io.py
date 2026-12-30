"""PicoScope 2204A CSV loading and analysis helpers for the saline phantom.

Drop-in replacement for the AD3/WaveForms loaders. Works with CSV files saved from
PicoScope 6 or 7 (File > Save As > CSV, or "Save all waveforms" which writes one CSV
per buffered capture, e.g. run_01.csv, run_02.csv, ...).

PicoScope CSV layout (PicoScope 6/7):
    Time,Channel A,Channel B          <- names (may be "Average(A)" etc.)
    (ms),(mV),(V)                     <- units, each channel can differ
    <blank line, sometimes>
    -0.50000000,1.23456789,0.0123
Clipped samples are written as an infinity sign ("∞", "-∞") or "Infinity".
Some locales use ';' as the separator and ',' as the decimal mark.

All outputs are SI: seconds and volts.
"""
from __future__ import annotations

import glob
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- instrument specs
# PicoScope 2204A, from the Pico 2000 Series data sheet.
PICO_2204A = {
    "model": "PicoScope 2204A",
    "adc_bits": 8,
    "ranges_v": [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20],   # +/- full scale
    "dc_accuracy": "±3% of full scale ±200 µV (calibrated out with the resistor network)",
    "noise_vrms_50mV": 150e-6,          # "< 150 µV RMS" on the ±50 mV range
    "input_impedance": "1 MΩ ± 1% ∥ 15 pF",
    "analog_offset": None,              # 2204A has none -> use AC coupling on channel A
    "block_buffer_samples": 8000,       # shared between active channels
    "max_rate_2ch": 50e6,
    "gen_range_v": 2.0,                 # ±2 V, any amplitude/offset inside it
    "gen_output_ohm": 600.0,
    "gen_dc_accuracy": 0.01,            # ±1% of full scale
    "gen_bandwidth_hz": 100e3,
}

_TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ns": 1e-9, "ps": 1e-12}
_VOLT_UNITS = {"v": 1.0, "mv": 1e-3, "uv": 1e-6, "µv": 1e-6, "μv": 1e-6, "kv": 1e3, "nv": 1e-9}
_INF_TOKENS = {"∞", "+∞", "infinity", "+infinity", "inf", "+inf"}
_NEG_INF_TOKENS = {"-∞", "-infinity", "-inf"}


def lsb_volts(range_v: float, bits: int = 8) -> float:
    """ADC step for a ±range_v input range (8-bit unless enhanced resolution is on)."""
    return 2.0 * range_v / (2 ** bits)


@dataclass
class Trace:
    path: str
    time_s: np.ndarray
    channels: dict = field(default_factory=dict)   # name -> volts (NaN where clipped)
    clipped: dict = field(default_factory=dict)    # name -> bool mask
    units: dict = field(default_factory=dict)      # name -> unit string as written

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.time_s)))

    def channel(self, key: str) -> np.ndarray:
        """Find a channel by loose name: 'A', 'Channel A', 'Average(A)' all match 'A'."""
        k = key.strip().lower()
        for name, v in self.channels.items():
            n = name.lower()
            if n == k or n == f"channel {k}" or n.endswith(f"({k})") or n.endswith(f" {k}"):
                return v
        raise KeyError(f"no channel matching {key!r}; have {list(self.channels)}")


def _read_lines(path: str) -> list[str]:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                return f.read().splitlines()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def _unit(token: str) -> str:
    t = token.strip().strip('"').strip()
    m = re.match(r"^\((.*)\)$", t)
    return (m.group(1) if m else t).strip()


def _scale(unit: str, table: dict) -> float:
    u = unit.replace("\u00b5", "µ").strip()
    key = u if u in table else u.lower()
    if key not in table:
        raise ValueError(f"unknown unit {unit!r}")
    return table[key]


def _num(token: str, decimal_comma: bool) -> tuple[float, int]:
    """Return (value, clip) with clip = +1/-1 for an infinity token, else 0."""
    t = token.strip().strip('"').strip().lower()
    if t in _INF_TOKENS:
        return math.nan, 1
    if t in _NEG_INF_TOKENS:
        return math.nan, -1
    if t == "" or t == "nan":
        return math.nan, 0
    if decimal_comma:
        t = t.replace(".", "").replace(",", ".") if t.count(",") == 1 else t
    return float(t), 0


def load_picoscope_csv(path: str) -> Trace:
    lines = [ln for ln in _read_lines(path)]
    # first non-empty line = names; next non-empty = units
    nonempty = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(nonempty) < 3:
        raise ValueError(f"{path}: too few lines for a PicoScope CSV")
    hdr = lines[nonempty[0]]
    sep = ";" if hdr.count(";") > hdr.count(",") else ("\t" if "\t" in hdr else ",")
    decimal_comma = sep == ";"
    names = [h.strip().strip('"') for h in hdr.split(sep)]
    units = [_unit(u) for u in lines[nonempty[1]].split(sep)]
    if not names[0].lower().startswith("time"):
        raise ValueError(f"{path}: first column is {names[0]!r}, expected Time")
    rows = [lines[i].split(sep) for i in nonempty[2:]]
    ncol = len(names)
    data = np.full((len(rows), ncol), np.nan)
    clip = np.zeros((len(rows), ncol), dtype=np.int8)
    for r, row in enumerate(rows):
        for c in range(min(ncol, len(row))):
            data[r, c], clip[r, c] = _num(row[c], decimal_comma)
    t = data[:, 0] * _scale(units[0], _TIME_UNITS)
    tr = Trace(path=path, time_s=t)
    for c in range(1, ncol):
        tr.channels[names[c]] = data[:, c] * _scale(units[c], _VOLT_UNITS)
        tr.clipped[names[c]] = clip[:, c] != 0
        tr.units[names[c]] = units[c]
    return tr


def load_capture_set(pattern_or_dir: str) -> list[Trace]:
    """Load every CSV of one 'Save all waveforms' export (a folder or a glob)."""
    pat = os.path.join(pattern_or_dir, "*.csv") if os.path.isdir(pattern_or_dir) else pattern_or_dir
    paths = sorted(glob.glob(pat), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p)])
    if not paths:
        raise FileNotFoundError(pat)
    traces = [load_picoscope_csv(p) for p in paths]
    t0 = traces[0].time_s
    for tr in traces[1:]:
        if len(tr.time_s) != len(t0) or not np.allclose(tr.time_s, t0, rtol=0, atol=0.01 * traces[0].dt):
            raise ValueError(f"time base differs in {tr.path}")
    return traces


def stack(traces: list[Trace], key: str) -> np.ndarray:
    """n_traces x n_samples array for one channel (NaN where clipped)."""
    return np.vstack([tr.channel(key) for tr in traces])


def average(traces: list[Trace], key: str, drop_clipped: bool = True):
    """Mean, standard error and count per sample. Traces with any clipping are dropped."""
    X = stack(traces, key)
    if drop_clipped:
        keep = ~np.any(np.isnan(X), axis=1)
        X = X[keep]
    n = X.shape[0]
    if n == 0:
        raise ValueError("every trace is clipped: use a larger range")
    mean = X.mean(axis=0)
    sem = X.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.full_like(mean, np.nan)
    return mean, sem, n


def baseline_subtract(time_s: np.ndarray, v: np.ndarray, t_end: float = 0.0) -> np.ndarray:
    """Subtract the mean of the pre-trigger part (time < t_end)."""
    m = time_s < t_end
    return v - np.nanmean(v[m])


# ---------------------------------------------------------------- stimulation current
def generator_voltage_from_open_circuit(v_open: float, r_series: float,
                                        r_scope: float = 1e6, r_gen: float = 600.0) -> float:
    """Electrode disconnected, channel B on the electrode side of the series resistor reads
    v_open across the scope's 1 MΩ input. Returns the generator's internal (open) voltage."""
    return v_open * (r_scope + r_series + r_gen) / r_scope


def stim_current(v_gen: float, v_electrode, r_series: float, r_gen: float = 600.0):
    """Current into the disk electrode from the generator voltage and channel B
    (electrode side of the series resistor). Includes the generator's 600 Ω."""
    return (v_gen - np.asarray(v_electrode)) / (r_series + r_gen)


def max_current(r_series: float, v_gen: float = 2.0, r_load: float = 0.0, r_gen: float = 600.0) -> float:
    return v_gen / (r_series + r_gen + r_load)


# ---------------------------------------------------------------- impedance (no analyzer)
def sine_phasor(time_s: np.ndarray, v: np.ndarray, freq: float) -> complex:
    """Least-squares fit v = a cos(wt) + b sin(wt) + c; returns the phasor a - j b."""
    w = 2 * math.pi * freq
    ok = ~np.isnan(v)
    A = np.column_stack([np.cos(w * time_s[ok]), np.sin(w * time_s[ok]), np.ones(ok.sum())])
    (a, b, _), *_ = np.linalg.lstsq(A, v[ok], rcond=None)
    return complex(a, -b)


def impedance_point(trace: Trace, freq: float, r_ref: float,
                    top: str = "A", mid: str = "B") -> complex:
    """Generator -> electrode (DUT) -> r_ref -> ground.
    Channel `top` on the generator side of the electrode, channel `mid` between electrode and r_ref.
    Z = (V_top - V_mid) / (V_mid / r_ref)."""
    v_top = sine_phasor(trace.time_s, trace.channel(top), freq)
    v_mid = sine_phasor(trace.time_s, trace.channel(mid), freq)
    return (v_top - v_mid) * r_ref / v_mid


def impedance_sweep(files_by_freq: dict, r_ref: float, top: str = "A", mid: str = "B"):
    """files_by_freq: {frequency_hz: csv_path}. Returns arrays f, |Z|, phase_deg, Z."""
    f = np.array(sorted(files_by_freq))
    Z = np.array([impedance_point(load_picoscope_csv(files_by_freq[x]), x, r_ref, top, mid) for x in f])
    return f, np.abs(Z), np.degrees(np.angle(Z)), Z
