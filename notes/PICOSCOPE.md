# PicoScope 2204A code for the saline phantom (Dec 30, 2026)

- `picoscope_io.py`: loads PicoScope 6/7 CSV exports (one file or a whole "Save all waveforms" folder), converts units to seconds and volts, marks clipped samples (shown as ∞ in the CSV), averages traces, computes stimulation current from channel B, and measures electrode impedance from sine-sweep captures (replaces the AD3 impedance analyzer).
- `notes/phantom_instrument_picoscope.json`: instrument block that replaces the AD3 one in the phantom setup file.
- `tests/test_picoscope_io.py`: run with `python3 tests/test_picoscope_io.py` or pytest (5 tests, all pass).

`picoscope_io.py` is in `src/` and the test in `tests/`. NOT done yet: swap the AD3 instrument block for the JSON block BEFORE tagging `phantom-prediction-v1`. Changes the prediction must take in: current about 42 µA (47 kΩ) instead of 50 µA, and the 8-bit LSB plus 3% gain error (calibrated) in the uncertainty budget.

In PicoScope: export with File > Save All Waveforms > CSV into one folder per measurement point, named by position, e.g. `x_10mm/`.
