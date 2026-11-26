# Entries to add to validation_log.md (Nov 15, 2026: phantom becomes the primary validation)

Run each item on the Mac first; copy an entry only after your numbers match
(replace any that differ). Then delete this file.

2026-11-15 — DECISION (Hub): no reply from Dr. Muller, so the school phantom is
  the PRIMARY validation. provisional-prediction-v1 and runs/array_compare.py
  are kept untouched; prediction v2 is parked. Nothing deleted.

2026-11-15 — Phantom experiments beyond Parts 6-7 (src/phantom.py,
  runs/phantom_predict.py). Layouts in the setup file: E1 disk flush in the
  plate (12+ distances, full model vs point source), E2 the same wire end with
  no plate, E3 two more return positions (top sheet, ring). All predictions in
  mV per uA. DRAFT numbers on ASSUMED geometry (rerun with the measured setup):
  plate / no plate ratio 1.71 at 1 mm, 1.99 at 4 mm, 2.12 at 10 mm (not
  exactly 2: the tip sits above the plane, and the walls matter far away).
  Return ratio to the far-wall layout: 0.98 at 1 mm, 0.83 at 10 mm, 0.66 (top
  sheet) and 0.41 (ring) at 20 mm. Spread between the three returns: 2% at
  1 mm, 9% at 5 mm, 19% at 10 mm, 86% at 20 mm -- the array's return-path
  finding at phantom scale.
  tests/test_phantom_layouts.py: current conserved (1e-8) and RECIPROCITY on
  the solver in every layout (forward and swapped transfer resistance equal to
  6 digits, with plate, post, sheet or ring in place); A - B one number per
  layout; G identical at sigma 0.8 and 1.55 S/m (5e-9).

2026-11-15 — Every prediction is a band (95%): Monte Carlo (4000 samples) over
  probe position +-0.1 mm, tip height, electrode diameter and reference-wire
  position, with the grid uncertainty (GCI) drawn in the same samples;
  conductivity, temperature and current enter through V = I G / sigma.
  Draft: +-20% at 1 mm (position dominates), +-4% at 5-10 mm.

2026-11-15 — Pass criteria written BEFORE any measurement
  (notes/phantom_pass_criteria.md; resolved numbers in pass_criteria.json next
  to the predictions; to be committed under the phantom-prediction-v1 tag).
  Full model passes if >= k_min of n readings are covered (11 of 13). A simple
  model fails only at positions fixed in advance where it can be told apart,
  if the full model is closer in >= 75% of them and Wilcoxon p < 0.05.
  Draft: the fairest point source (half space, referenced) is distinguishable
  at 8 of 13 distances in E1.
  tests/test_phantom_compare.py: synthetic data from the full model pass; from
  a point-source world the point source is NOT failed; 30% errors rejected.

2026-11-15 — Interface: constant-phase element (src/transient.py,
  runs/interface_predict.py, runs/interface_compare.py). Fit R_s, R_ct, Q,
  alpha (+ stray capacitance from the lifted sweep), then predict the pulse
  transient blind. tests/test_transient.py: t^alpha charging law 0.07%;
  alpha = 1 matches an independent ODE solver (0.19%); fit recovers R_s 647
  (645), alpha 0.819 (0.82); CPE residual 0.014 vs ideal capacitor 0.248.
  Demo (made-up sweep): droop across a 200 us phase 4.06% [3.98, 4.14] vs
  3.37% for the ideal-capacitor fit. End-to-end test: traces made from the
  prediction pass; twice the droop does not.

2026-11-15 — Scope data loader (src/scope.py, runs/scope_plateau.py,
  runs/scope_noise.py). Reads plain, Rigol, Tektronix and Keysight/Siglent
  CSV layouts. Noise floor = random part + the quantization that averaging
  cannot remove. tests/test_scope.py: four layouts read identically; ADC step
  found from the data (62.50 uV); residual quantization formula vs simulation
  0.1023 vs 0.1022 step at noise 0.2 step; 64 traces: stated floor 4.21 uV vs
  scatter 4.16 uV. BUG FOUND by this test and fixed: a very quiet trace (fewer
  than 6 ADC levels) gave a wrong ADC step (2 mV instead of 62.5 uV) because
  no two neighbouring levels were present; the script now warns and asks for
  --vdiv.

2026-11-15 — Anisotropic block (src/aniso_phantom.py, runs/aniso_design.py,
  runs/aniso_predict.py). 1 mm plates, 1 mm gaps, staggered slots. Unit-cell
  simulation: 3 mm slots every 8 mm -> 2.85:1; 1 mm slots every 10 mm ->
  9.2:1 (converged within 1.3% between h = 1/5 and 1/9 mm). Staggered slots
  need far smaller pitch than aligned ones (aligned needs a 20 mm pitch for
  9:1 = 2 slot periods in the block).
  BUG FOUND and fixed before any number was used: the refined zones near the
  electrode ended at 0.5 and 1.5 mm, which are not grid nodes, so plate faces
  were off by up to 0.15 mm on the h = 1/3 mm grid. Zones now end at 1 and
  2 mm; solve_block refuses to run if any face is not midway between two
  nodes; tests/test_aniso_block.py checks it on four grids (offset 1e-14 mm).
  DRAFT (h = 1/3 mm only, assumed geometry): tensor model above the resolved
  model by 33% (3:1) / 71% (9:1) at 1 mm, 7% / 16% at 10 mm, 1.5% / 10% at
  15 mm, < 1% outside the block. Production grids (1/3 and 1/5 mm, 10 million
  nodes, 8-9 GB) not yet run: that is the Mac run that gets tagged.
  h = 1/7 mm (27 million nodes, ~24 GB) does not fit in 16 GB.

2026-11-16 — DISK SIZE (Hub's change request). With a 0.5 mm disk the full
  model and a point source separated only from 5 mm outward (walls and
  return), so the experiment did not test the finite electrode.
  runs/disk_size_design.py (exact disk formula, same band rule as the pass
  criteria): outside the disk's edge the two models never differ by more than
  the band; OVER the disk they differ by 1.4-3.4x. A 3 mm disk gives 2
  distinguishable distances (0 and 0.5 mm, which cannot both be drilled);
  8 mm is the smallest disk with three distances 1 mm apart (0, 1, 2 mm).
  Adopted: 8 mm disk, distances 0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 45, 60 mm
  from the disk centre. Solver, real tank (DRAFT, assumed geometry),
  condition B, mV per uA: 0 mm 0.0308 [0.0276, 0.0339] vs point source 0.114;
  1 mm 0.0306 vs 0.073; 2 mm 0.0300 vs 0.046. Bands +-10% over the disk.
  Plate / no plate is now 1.25 over the disk, 1.50 at 5 mm, 1.96 at 10 mm.
  Return spread 8% over the disk, 30% at 10 mm, 103% at 20 mm.
  Pass criteria: Rule 3 added (near the electrode and far from it are judged
  separately; "near" = within 1.5 disk radii), before any measurement.

2026-11-16 — BUG found by the grid-convergence numbers and fixed: with the
  8 mm disk the return-referenced values stopped converging (grid uncertainty
  30-50% in condition A). Cause: the grid cell at the return wire was tied to
  the disk's cell size, and zones were not applied inside the disk's span, so
  a 0.5 mm wire sat in 0.5 mm cells. Fixed in tank_grid (wire cells from the
  wire's own radius; zones refine inside the disk span; disk cells <= 0.2 mm).
  After: reference value 28.0 -> 35.3 -> 36.6 1/m (order 2.5, GCI 1.0%;
  v16 value 36.8); condition A grid uncertainty 0.7-1.6%. Grids for a 0.5 mm
  disk are unchanged.

2026-11-16 — Layouts per Hub: E3 top = mesh across the tank 5 mm under the
  surface, modelled as a solid sheet (valid for openings up to ~15 mm: the
  ripple decays as exp(-2 pi z / opening), probes ~89 mm away); E2 = the rod
  in a tube; ring radius 30 mm, 0.5 mm wire, on the plate.

2026-11-16 — Anisotropic block: top ABOVE the water (Hub). The block run now
  uses its own shallow fill (35 mm), return-wire height and 0.5 mm electrode
  (anisotropic.tank_overrides); it refuses to run if the block is not taller
  than the saline. Production grid h = 1/5 mm: 7.7 million nodes (~7 GB).

2026-11-16 — Aim 2 on recorded traces, version 5a (runs/aim2_scope.py;
  design agreed with Hub). One scope channel: recorded artifact + software
  spikes, through the software amplifier model. Seven arms; the low-rank
  arms are replaced by "temporal PCA per pulse", labelled as a different
  method. Spikes in units of the measured noise. tests/test_aim2_scope.py
  (made-up traces): physics fixed and per-pulse find 0.98 of spikes within
  1 ms after the pulse; blanking 0.01; "no correction" cannot meet the
  false-detection limit and is flagged; clipping branch and frozen split
  checked; a 3 us sample interval is refused.

2026-11-16 — run_tests.py: 41 quick tests (was 33) + 6 slow.
