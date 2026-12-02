# Entries to add to validation_log.md (Dec 2, 2026)

Copy each entry after checking the numbers on the Mac, then delete this file.

2026-12-02 — Phantom pass criteria amended BEFORE any measurement and before
  the phantom-prediction-v1 tag (notes/phantom_pass_criteria.md,
  src/phantom_criteria.py, runs/phantom_compare.py, runs/interface_compare.py):
  A1  interface verdict on plateau DROOP only; rise time reported as a value
      or "not resolved" (within 3 sample intervals), no verdict.
  A2  repeats of one (layout, condition, solution, position) averaged before
      Rules 1-3 (as V sigma / I); n counts positions; the repeat standard
      error is added to that reading's noise term. Sessions CSV gains a
      `solution` column.
  A3  Rule 2/3 verdict only against the fairest point source (referenced to
      the reference wire); I/(4 pi sigma r), the other point formulas and the
      equipotential disk are descriptive.
  A4  new simple model: uniform-current disk on the insulating plane
      (src/phantom.py uniform_disk_half_space; exact angular integral, radial
      quadrature). Checked against the on-axis closed form
      (sqrt(a^2+z^2) - z)/(pi a^2): max rel. error 9e-8; off-axis vs a direct
      surface sum 1e-5; far field = 1/(2 pi r) to 2e-5. Verdict only with >= 3
      near-zone (<= 1.5 radii) discriminating positions at commit time; role
      written to pass_criteria.json. Assumed geometry: verdict in all four
      layouts (near positions 0-3 mm in E1).
  A5  Part 7 "finite-difference" slope renamed "finite-spacing slope".
  tests/test_pass_criteria_a1_a4.py (new) and tests/test_interface_pipeline.py
  (slow-rise case) PASS.

2026-12-02 — v1.1 tolerances on the on-the-day inputs (fill depth, return and
  reference wire positions and exposed heights, probe tip height): the input
  change that moves any committed Part 6 prediction by 10% of its band
  half-width, rounded down to 0.5 mm. Written by runs/phantom_predict.py into
  pass_criteria.json (sensitivities on grid x4). Draft on the ASSUMED geometry
  (production grids, label tolerance_DRAFT, not committed):
      input                         x4 computed   rounded   (x2 computed)
      fill depth                       0.057 mm    0          0.057
      return wire x                    0.084       0          0.066
      return wire y                    0.109       0          0.111
      return exposed bottom            0.086       0          0.040
      return exposed top               0.050       0          0.027
      reference wire x                 0.914       0.5        0.919
      reference wire y                 1.992       1.5        2.048
      reference exposed bottom         0.423       0          0.428
      reference exposed top            0.420       0          0.426
      probe tip height                 0.041       0          0.050
  Binding readings: G_A/G_B far from the electrode (45-60 mm) for the tank and
  return inputs, the A - B difference for the reference wire, G_A at 1-4 mm
  for the tip height. FINDING: with a 10% rule, 8 of the 10 tolerances round
  to 0, so any measurable change in those inputs forces v1.1.
  Method note: the first version used +-2 mm central differences and was
  dominated by re-gridding noise (fill-depth slope changed sign between
  steps); re-solved inputs now use a least-squares slope over 5 values
  (+-2h, h = 4-5 mm), consistent between x4 and x2.
