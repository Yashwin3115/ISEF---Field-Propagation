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
