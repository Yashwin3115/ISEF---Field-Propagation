# Entries to add to validation_log.md (Nov 30, 2026)

Run each item on the Mac first; copy an entry only after your numbers match
(replace any that differ). Then delete this file.

2026-11-30 — Production runs of Nov 26 committed (aim2_budget, aim2_latency_classes,
  aim3_activation, aim3_maps, saturation x2, stimulator_sweep, pad_size). Mac numbers
  match the plan; two wording fixes sent to Hub (step 27: -0.01 to +0.01; step 22:
  0.34-0.55 x SD).

2026-11-30 — Space-constant report for Dr. Muller (runs/space_constant.py).
  One pad (5 x 9 um default; 8.75 x 12 sensitivity), 1-220 pitches, three returns,
  medium height 2 / 3.5 / 5 mm, sigma 1.5 vs 1.2 S/m, centre pad and end pad.
  [Fill in from results/runs/space_constant/outline.md after the Mac run: 1/e and
  10% distances; fitted lambda per window; return spread; grid uncertainty.]
  Physics check built into the run and tests/test_space_constant.py: with the
  top-plate return the solver matches the exact series for a point source in a
  fluid layer (insulating floor, grounded top) -- the only case with a true
  exponential tail, lambda = 2h/pi = 2228 um for h = 3.5 mm.
  Note: a lambda fitted over 50-200 pitches is shorter (about 1750 um) because
  the higher layer modes still contribute there; the single exponential term
  is 68% of phi at 50 pitches and 97% at 200.
  Grid change: maxone.build_grid has an optional extra_x_zone (default off, so
  every earlier run and the tagged prediction are unchanged) to keep the fine
  spacing beyond the array edge.

2026-11-30 — Aim 3 activation criterion fixed in advance (notes/aim3_criteria.md,
  .json; tag aim3-criteria-v1). Primary: propagated spike, 0 mV at >= 500 um
  from the pad, within 2.0 ms after the pulse ends; 1.5 x threshold block check.
  Existing results used 0 mV at 500 um with windows of 2.5 ms (aim3_activation)
  and 1.5 ms (aim3_maps). Axon.run gained fire_level_mV and fire_until_ms
  (defaults reproduce the old behaviour; tests/test_neuron.py unchanged, PASS).
  tests/test_aim3_criteria.py PASS.

2026-11-30 — Neuron-model numerics (runs/aim3_numerics.py) and criterion
  sensitivity (runs/aim3_criteria_sensitivity.py).
  [Fill in from the Mac run: convergence table, observed order, GCI, BDF cross-check (vs production and vs dt->0)
  difference.]
  FINDING (quick run, to be confirmed by the full run): the point-source
  threshold over the pad does NOT converge with compartment length -- 106, 51,
  33 mV at 8, 4, 2 um compartments -- because a point source 1 um under the axon
  has a peak about 1 um wide. The solved-field threshold changes by about 1%.
  So the 3.7x "dose error" depends on the compartment length and must be quoted
  with its converged value.

2026-11-30 — run_tests.py: 43 quick tests (was 41) + 6 slow.
