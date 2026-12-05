# Entries to add to validation_log.md (Dec 5, 2026)

Copy each entry after checking the numbers on the Mac, then delete this file.

2026-12-05 — Item 1, three solutions (aCSF schema). Solutions saline_9g,
  saline_4.5g, acsf (NaCl + 3 mM KCl, 2 mM CaCl2, 1 mM MgSO4, NaCl adjusted
  to match the 9 g/L conductivity, no bicarbonate/phosphate/glucose/HEPES,
  6.00 L) declared in the setup and listed in pass_criteria.json. Measurements
  CSV gains `solution`; sessions CSV gains pH and keeps sigma and temperature
  at start and end (stale Nov 22-23 dates removed). Rule 1 per solution; the
  collapse check compares every solution with saline_9g, band = repositioning
  + measured start-end drift (+ meter, current, gain, noise).
  tests/test_solutions.py PASS.

2026-12-05 — Item 2, measurement chain. Setup instrument block = Analog
  Discovery 3 (14-bit; +-2.5 V range, 0.336 mV step; +-25 V range; 1 MOhm ||
  24 pF; generator +-5 V; 100 kOhm ~ 50 uA, 47 kOhm ~ 106 uA for the
  linearity step). Current MEASURED on channel 2 (electrode side of the series
  resistor, +-25 V range, not through the preamp). x100 preamp gain, input
  impedance, noise, bandwidth and coupling are REQUIRED blanks, as is the
  depth-stop repeatability (probe_height_sd_mm, no longer an assumed 0.25 mm):
  phantom_predict refuses a committed run until they are filled. AC coupling
  needs its measured corner; readings are then corrected by the committed
  factor (mean of exp(-t/tau) over the middle half of the phase). The 8-bit
  scope quantization is replaced by the AD3 step / preamp gain (3.36 uV at
  x100). Offset hole row 3.5, 4.0, 4.5 mm: distances now 15 (3.5 and 4.5
  added). tests/test_instrument_chain.py PASS.

2026-12-05 — Item 3 (P1), quasi-static check (runs/quasistatic_check.py).
  aCSF (1.55 S/m, eps 80 eps0): omega eps/sigma 2.9e-5 at 10 kHz, 2.9e-4 at
  100 kHz; eps/sigma 0.46 ns; skin depth 4.0 m (10 kHz), 1.28 m (100 kHz);
  wavelength 25 m, 8.0 m (tank 300 mm). 4.5 g/L saline: 5.6e-4 at 100 kHz.
  Induction term (r/skin depth)^2 at the farthest probe (60 mm) 2e-3 at
  100 kHz (5e-2 across the whole tank). Displacement current and induction
  negligible: the conduction (Poisson) model holds.
  tests/test_quasistatic.py PASS.
