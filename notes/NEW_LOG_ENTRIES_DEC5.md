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

2026-12-05 — Item 4, Aim 2: budget 3, hybrid (ninth) method, S1 scores.
  runs/aim2_budget.py: budget 3 added (its draws taken AFTER the original
  budgets', so the Nov 26 draws are unchanged); arm 9 "hybrid (physics +
  learned correction)" = physics fixed + the rank-r SVD of the calibration-
  mean residual inside the artifact window only (r 0-5, chosen on the
  validation split; r = 0 is physics fixed); S1 = precision / recall / F1
  of every method at noise 2.5, 5, 10, 20, 40 uV (SNR = median spike
  amplitude / noise: 50 ... 3), ONE threshold for all (k = 5), HP 300 Hz,
  variability none, the b = 20 first draw, ranks frozen from the main run.
  The run compares itself with the previous summary.json: quick run, 60/60
  original medians identical. Quick (synthetic): at variability none the
  hybrid equals physics (0.93); at high variability it chose r = 0 too
  (0.62, = physics fixed; physics per-pulse 0.88). S1 at SNR 25: physics
  F1 0.90, low-rank 0.86, per-channel 0.67, SALPA 0.31, no correction 0.32.
  tests/test_aim2_hybrid.py PASS. Production rerun under caffeinate: results
  committed separately when it finishes.

2026-12-05 — Item 5, published chip specs (notes/chip_specs.md).
  src/maxone.py CHIPS adds "MaxOne (Ballini 2014, 9.3x5.4)" (pad 5.4 x 9.3 um,
  Pt; Ballini et al. 2014 IEEE JSSC 49(11):2705) and "DualMode (Shadmani
  2019, 3x7.5)" (pad 3 x 7.5 um Pt-black, 450 kOhm at 1 kHz, pitch 13.5 um,
  332 x 180 = 59,760 electrodes over 4.482 x 2.43 mm; measured saturation
  radius 67.5 um). The small (published) pad is the default for NEW runs
  only (maxone.NEW_RUN_CHIP); PROVISIONAL and results/predictions/ are
  unchanged against the provisional-prediction-v1 tag (checked by the test).
  tests/test_chip_specs.py PASS (coarse dual-mode solve included).

2026-12-05 — Item 7, strength-duration (runs/strength_duration.py).
  Monophasic cathodic ideal current pulses, 10 widths 20-1000 us (log
  spaced), axon over the pad and at 10 and 20 um lateral offset, the
  aim3-criteria-v1 criterion. Full run (30 min): over the pad Weiss rheobase
  1.117 uA, chronaxie 90.7 us (R2 0.991; Lapicque 108.7 us); 10 um 2.374 uA,
  114.6 us; 20 um 5.121 uA, 176.6 us. Published comparison: Ranck 1975
  (Brain Res 98:417-440): myelinated CNS axons, chronaxie 50-100 us; no
  values for unmyelinated fibres. The over-the-pad chronaxie is inside the
  myelinated range; the model axon is unmyelinated, so this is a
  plausibility check, not a validation. Ran before the aim3-criteria-v1
  tag exists; the criteria file is unchanged since 20dd93a.
  tests/test_strength_duration.py PASS.

2026-12-05 — Item 8, Aim 3 numerics (runs/aim3_numerics.py).
  Radau (implicit RK, order 5) now runs beside BDF by default (--no-radau
  skips it); BDF threshold over the pad at rtol = atol = 1e-5 ... 1e-9;
  the dt/4 and dx/4 table with observed order and GCI as before. Quick:
  BDF = Radau 128.171 mV; 1e-5 -> 1e-7 change +0.000% (bisection
  resolution 0.4% quick, 0.05% full). The full run is under caffeinate;
  its results are committed separately. Registered under --all (slow).

2026-12-05 — Items 9-10 (one commit: they share the AF tools and test).
  Item 9, runs/af_map.py: heights 1, 2, 5, 10, 15 um x offsets 0, 5, 10,
  20 um x PW 50-400 us; variant (a) one K/D rule calibrated at one point,
  variant (b) per-PW calibration; ratio AF-threshold / full threshold with
  +-20% shaded (af_ratio.png). Quick: (a) 2/11 points within +-20%, ratio
  0.98-2.28: the AF rule is not a substitute for the full model.
  Item 10, runs/af_peak_height.py: peak d2Ve/dx2 vs height for a point
  source, a uniform-current disk and a Newman (equipotential) disk of the
  pad's area (radius 5.78 um), and the solved MaxOne pad; H includes 1 um
  exactly. At 1 um: point/Newman 52.1, point/uniform 114.7, point/solved
  40.8, i.e. the peak AF ratio is ~10x the 4.1x dose error, so the AF
  OVERSTATES it; membrane charging (the pulse is short against the
  membrane time constant, and the axon integrates the drive over ~lambda)
  is what brings the threshold ratio down to 4.1x.
  tests/test_af_rules.py PASS.

2026-12-05 — Item 11 (P3), space constant.
  runs/space_constant.py: medium heights 1, 2, 3.5, 5 mm with the top-plate
  return; tail decay length fitted over r/h 1.5-3 against 2h/pi, the exact
  layer series phi = (1/(pi sigma h)) sum K0((m+1/2) pi r/h) fitted in the
  same window (0.88 x 2h/pi expected there, from the K0 r^-1/2 factor);
  collapse plot (collapse.png). Quick: profiles within 1.4-2.1% of the
  layer series; tail 0.881 x 2h/pi; collapse median spread 0.5%.
  src/phantom.py: experiments E4_top_mesh_20mm and E4_top_mesh_40mm (plate
  return at the surface, fill 20 / 40 mm). The fill depths are PLANNED
  inputs: missing_inputs lists them until inputs_confirmed is true, so a
  committed phantom prediction is refused. Test: 20 mm decays faster than
  40 mm; slope / (-pi/2h) = 1.15.
  tests/test_space_constant_phantom.py PASS; tests/test_instrument_chain.py
  updated (6 non-experiment blanks; planned inputs confirmed in the filled case);
  tests/test_phantom_layouts.py: the far probe node at mid-depth in the shallow fills.

2026-12-05 — Item 12 (P2), EIS.
  src/eis.py: load_waveforms_impedance (columns found by name),
  fit_eis (R_s + [R_ct || CPE], SDs from the log-parameter covariance),
  predicted_R_s and compare_R_s. runs/phantom_predict.py writes
  R_s_predicted_ohm_by_solution per experiment (R x sigma from the solved
  tank / each solution's nominal sigma; the comparison rescales to the
  conductivity measured on the day). Step 27 addendum:
  runs/interface_predict.py --waveforms FILE [--waveforms-lifted FILE] feeds
  the fit into the interface pulse prediction. tests/test_eis.py PASS
  (synthetic export, recovered parameters inside their SDs).

2026-12-05 — Item 13 (R1), uncertainty budget.
  src/phantom.py: tank_bands(..., only=name) varies one input and holds the
  rest at nominal, with the SAME random draws (the full band is bit-identical
  to before); uncertainty_budget gives each input's relative SD per reading
  (probe along / across / height, reference wire, electrode diameter, grid)
  plus the common inputs (conductivity meter, temperature, current, gain),
  their quadrature sum and the joint Monte Carlo. phantom_predict writes
  part6_<exp>_uncertainty_budget.csv. tests/test_uncertainty_budget.py PASS.

2026-12-05 — Item 14 (R2), resistor-network calibration.
  src/calibration.py: nodal solve of the test network, band from the
  resistor tolerances, and the gain/offset calibration of the measurement
  chain from the measured node voltages. Template ladder 1k/100/10/1/1 Ohm
  behind 47 kOhm from the 5 V generator (notes/calibration_network_template.json);
  blank measurements -> REFUSED. tests/test_calibration.py PASS.

2026-12-05 — Item 15, probes and the inverse test.
  src/probes.py: second-difference (three-tip) probe, bent-probe vectors,
  noise floor, passive RC chain (dt = min(1 us, C R_a / 50); checked against
  the exact eigen-solution, first-order convergence). REQUIRED blanks
  (three_tip_spacing_mm; RC tap pitch, R_axial, R_membrane, C_membrane)
  -> a committed run is refused. Quick: 10/15 positions above the 7.43 uV
  floor; the edge scan peaks at 4.0 mm. 6F, runs/inverse_test.py: chi2
  classifier; 27 trials, pass at >= 14 correct (binomial p = 0.0359;
  simulated chance 0.0351). tests/test_probes.py, tests/test_inverse_test.py PASS.

2026-12-05 — Item 16 (P5 + R5), magnetic signature.
  src/magnetic.py: Biot-Savart for volume currents and wire segments; check
  against Ampere below an insulating plane (B = mu0 I / 2 pi rho) within
  0.033%. NV: gamma 28.025 GHz/T, sensitivity 15 pT/rtHz (Barry et al.
  2016). Quick: stimulus 126 mV -> 9.82 uA peak; B_stim ~ Ampere (99 nT at
  20 um); axon B 18 pT at 10 um depth vs phi_AP 46.9 uV. The magnetic
  stimulus/axon ratio is LARGER than the electric one, so hypothesis 5
  (magnetic recording escapes the artifact) is NOT supported in this model;
  this depends on the ASSUMED vertical feed wire. tests/test_magnetic.py PASS.

2026-12-05 — Item 17, Shadmani 2019 saturation radius.
  runs/shadmani_saturation.py: dual-mode chip (item 5), stimulating
  electrode at the centre, returns top plate / well wall / periphery;
  saturation where |Z_k| i_peak exceeds the amplifier input range. The
  experiment's stimulus amplitude and input range are REQUIRED blanks, so
  the output is a FAMILY over 100-1000 mV x +-1-30 mV and no verdict.
  Quick (top plate): (200 mV, +-10 mV) and (600 mV, +-30 mV) give 5 +- 1
  electrodes. tests/test_shadmani.py PASS.

2026-12-05 — Item 18, Kolber CytoView MEA 48 (src/kolber.py).
  16 PEDOT 50 um electrodes, 4 x 4 at 350 um; the 5.3 mm well as an
  equal-area square (4.70 mm), fluid 18.1 mm (400 uL); insulating walls,
  floor and surface. Normalized artifact at the 15 recording electrodes per
  stimulating electrode (voltage control: the amplitude is not predicted).
  The ground is a REQUIRED blank (plate schematic); until then the band over
  candidates (side wall, floor pad at 8 positions 1.9 mm out). Quick: far
  electrode 0.14 of the nearest with the side wall vs 0.92 with a floor pad:
  the ground decides the pattern. Checks: reciprocity 3e-6, mirror symmetry,
  spreading resistance vs 1/(4 sigma a) after the half-cell correction.
  tests/test_kolber.py PASS. Not compared with Kolber data.

2026-12-05 — Step 28 addendum, two-probe mismatch path (runs/mismatch_compare.py).
  40-60 single pulses, probe B with a 1 nF series capacitor: predicted
  B = HP_tau(A), tau = R_in x 1 nF (R_in the preamp input resistance,
  REQUIRED blank). Per pulse rms(B - HP(A)) vs rms(B - A) over the pulse +
  2 ms, Wilcoxon one-sided; fitted tau vs band. Pass: p < 0.05 and >= 90% of
  fitted tau in band. Data runs refuse without R_in, without the tag
  mismatch-prediction-v1, or outside 40-60 files. Demo (synthetic, 48
  pulses, tau 100 us): right model passes (p 4e-15, tau 100.0 us); R x 10
  fails. NOT run on data. tests/test_mismatch_compare.py PASS.

2026-12-05 — Production runs for items 4, 8-11, 16-18 (code identical to the
item commits; the quick numbers in the entries above are superseded here).
  Aim 2 (item 4, 3203 s): the original eight arms vs the previous
  summary.json: 400 medians compared, 0 differ. Hybrid chose r = 0 in every
  case (= physics fixed: HP off, variability high 0.80). S1 at SNR 25
  (noise 5 uV, k = 5): F1 physics 0.90, hybrid 0.90, low-rank 0.87,
  blanking 0.76, per-channel 0.65, no correction 0.34, SALPA 0.33.
  Aim 3 numerics (item 8, 13149 s): over the pad BDF = Radau = 122.939 mV
  (dt->0 limit 123.001, -0.05%; production dt 1 us 124.603, +1.3%). BDF
  tolerance 1e-5 ... 1e-9: 122.9386 mV every time (change 0.000%). dt: order
  0.87-1.00, GCI 0.27-0.69%. dx: full field GCI <= 0.15%; the point-source
  comparison over the pad is grid-sensitive (GCI 10.8%: the point field is
  singular-like over the axon). Dose ratio over the pad solved/point by dx
  refinement 3.71, 4.11, 4.09.
  AF map (item 9, 655 s): variant (a) 8/79 points within +-20%, ratio
  0.80-8.90, median by PW 3.1-3.7; variant (b) 4/76, 0.88-8.79. The AF rule
  does NOT substitute for the cable model.
  Peak AF vs height (item 10): point-source numerics vs closed form 1.5e-5;
  at 1 um point/uniform 114.75, point/Newman 51.90, point/solved 40.50; the
  remainder of 4.1x is 0.04-0.10x, i.e. the peak AF overstates the dose
  error ~10x; membrane charging and spatial integration bring it to 4.1x.
  Space constant (item 11): top plate, heights 1, 2, 3.5, 5 mm: solver vs
  layer series within 0.58% (1-3.5 mm) and 2.3% (5 mm) over the useful range.
  Tail fit over r/h 1.5-3: 1 mm 0.879 x 2h/pi, 2 mm 0.849 (window cut at r/h
  1.92 by the array end); fit / exact series in the same window 1.0008 and
  1.0003 -- the layer-series test passes at two heights. 3.5 and 5 mm: the
  array (r/h <= 1.1 and 0.77) is too short for a tail fit. Collapse of
  phi sigma r vs r/h across the four heights: median spread 0.28%, max 2.1%.
  Magnetic (item 16): threshold 126 mV -> 9.33 uA; B_stim 93.5 nT at 20 um
  (Ampere 93.3); B_axon 20.7 pT at 10 um depth, 4.7 pT at 30 um; phi_AP on
  the chip 45.5 uV. Stimulus/axon ratio electric 1084, magnetic 4521 (20 um,
  10 um deep): hypothesis 5 not supported with the assumed vertical feed
  wire. NV at 15 pT/rtHz: SNR 1 for the axon in 0.53 s averaging at 10 um.
  Shadmani (item 17): R_sol 55.8 kOhm; all three returns: (200 mV, +-10 mV)
  and (600 mV, +-30 mV) give 5 +- 1 electrodes; no verdict.
  Kolber (item 18, --draft, 2647 s, 16 stims x 9 grounds): far electrode
  0.14-0.27 of the nearest with the side wall vs 0.91-0.95 with any floor
  pad; band up to 0.80 wide. DRAFT: not taggable until the plate schematic
  gives the ground.
  Mismatch demo (step 28): synthetic only.

2026-12-05 — Item 6 + plan step 9, mena-prediction-v1 (src/mena.py, runs/mena_predict.py).
  Yashwin's OK (message, 17:34 UTC). Downloaded ONLY Utils/getElectrodeCoords.m,
  README.md, LICENCE from gomena/spike_separation_artifacts @ 898e8c2 (MIT);
  sha256 in data/mena_geometry/SOURCE.md. Art0.mat / Data.mat not downloaded.
  Shapes from the README: Art0(j, e, t) 34 x 512 x 55; TracesAll(j, n_j, t, e)
  with 51 trials; 24 EIs; stimulating electrode 404 (at 705, 330 um).
  Prediction: normalized artifact (to the 6 neighbours) per electrode; band over
  5 returns x 2 references, +-2 x 5% gains. Nominal 60 / 120 / 300 / 600 um:
  1.08 / 0.54 / 0.215 / 0.107 (band at 600 um 0.070-0.289). Pass rules fixed in
  notes/mena_pass_criteria.md (P1 in-band >= 80% and rho >= 0.8; 4B hybrid
  non-inferior on >= 70% and physics VE >= 0.8; step 9 rho >= 0.5, p < 0.05,
  first cell in predicted top 3). runs/mena_compare.py written, NOT run; it
  refuses without the tag. tests/test_mena.py PASS (synthetic only).

2026-12-05 — Item 16b, magnetic follow-up (runs/magnetic_signature.py; the
time-after-pulse part was missing from item 16 and is added here).
  Feed vs medium at 10 um depth: rho 20 um B 93.5 nT = vertical feed 67.5 nT
  + medium 25.9 nT (vector sum); 200 um 9.28 = 4.90 + 4.38. Stimulus/spike
  ratio at 20 um: electric 1084; magnetic with the vertical feed 4521,
  horizontal feed in the chip plane (2 um deep, 1.2 mm, ASSUMED) 2454, medium
  only (no feed field at all) 1255. At 200 um: 104 vs 449 / 306 / 212. The
  magnetic ratio is larger (worse) than the electric one in every case.
  Time after the pulse (interface tau 14.3 us; source at 0 V after): both the
  medium potential and B follow the same current i(t), so their ratios keep a
  constant proportion. Artifact below the spike after (rho 20 / 50 / 100 um):
  electric raw 90 / 77 / 67 us; electric through a 300 Hz first-order AC
  coupling 217 / 71 / 64 us; magnetic vertical feed 110 / 97 / 87, horizontal
  92-102 / 84-91 / 76-82, medium only 92 / 84 / 76 us. Only next to the pad
  (20 um) and only against a 300 Hz AC-coupled electric recording does the
  magnetic artifact clear sooner (by ~110 us). Not modelled: the recording
  electrodes' own electrochemical recovery and amplifier saturation recovery
  (electric only), and the magnetometer's own bandwidth.
  tests/test_magnetic.py extended (semi-infinite wire, high-pass tail, the
  follow-up block); PASS.

> **Dec 26, 2026 correction:** for the NV entries from here on, some numbers below are out of date (axon field about 15 pT at 10 um, not 21 to 22; the 215,000 stimuli and the 3.4x vs 1,121x comparison do not hold). The original numbers are kept here as a record. Corrected numbers: `notes/QUANTUM_RECHECK.md`.

2026-12-05 — NV ideas 3 + 4 (SIMULATED; src/nv_uses.py, runs/nv_uses.py). Stimulus/axon ratios, axon 10 um above the chip, NV 10 um below. Idea 3 (direction): with a vertical feed the stimulus field direction is fixed in time, so reading the component perpendicular to it removes the stimulus up to the alignment error. Tangential axon, 1 deg alignment (0.1 deg in brackets), vs electric: rho 20 um 78.9 (7.9) vs 1084; 50 um 31.7 vs 430; 100 um 15.8 vs 213; 200 um 7.8 vs 104. A 45 deg axon keeps 0.71 of its signal; a radial axon with a vertical feed keeps nothing. Horizontal in-chip feed, tangential, 1 deg: 46.9 / 20.9 / 10.9 / 5.6. Best single NV <111> axis: horizontal feed 297 / 69 / 46 / 43.5 (vertical feed: no gain). At 100 um axon depth the trick loses to electric. Idea 4a (paired feed + return 17.5 um apart, tangential): electric 507 / 113 / 32 / 8.7; |B| vertical pair 2093 / 466 / 134 / 36; horizontal pair 1058 / 284 / 88 / 24.5; best NV axis with the horizontal pair 191 / 9.5 / 0.03 / 0.58 (the 0.03 is a near-null, fragile). Idea 4b (gradiometer, spots 10 um apart): helps only far from the pad (vertical feed 34.8 at 200 um vs electric 104; 149.5 at 100 um vs 213); worse than one spot near the pad.

2026-12-05 — NV idea 1, current camera (SIMULATED; src/nv_camera.py, runs/nv_camera.py). NEGATIVE: a magnetic camera under the insulating chip cannot locate the return. With the pad, a return wire tip anywhere in the bath and vertical leads, the field below the chip is mu0 I / (2 pi rho) for every return position (volume currents in a half-space give no Bz outside; the vertical wires give none either, so the return-dependent part is zero). Numerically the return-dependent part is 0.1-0.4% of the pad field on the finest grid and falls with refinement (1.5-2.5% -> 0.25-1.2% -> 0.11-0.44%). The camera sees only wires.

2026-12-05 — NV idea 2, NV as artifact reference (SIMULATED; src/nv_reference.py, runs/nv_reference.py; eta 15 pT/rtHz from Barry et al. 2016, PNAS 113:14133, lower values hypothetical). 400 trials, 5% trial-to-trial R/C variation, ASSUMED recording-electrode tail 1% / 1 ms, S1 rule (k = 5 MAD). F1 at 5 uV noise, physics + tail vs NV-informed + tail: 20 um 0.37 vs 0.31 (15 pT), 0.36 vs 0.36 (0.3 pT); 50 um 0.61 vs 0.42 (15 pT), 0.60 vs 0.61 (0.3 pT); 100 um 0.77 vs 0.47 (15 pT), 0.72 vs 0.70 (0.3 pT). Subtracting the raw NV trace injects ~0.5 mV of noise (F1 <= 0.12 everywhere). Result: at today's sensitivity NV makes removal worse; even 50x better it only ties, because the current waveform is already well known from the circuit and the limits are the recording tail and noise, not the current.

2026-12-05 — NV idea 5, averaging (SIMULATED; runs/nv_averaging.py). Spike-triggered averaging, 1 ms matched window, SNR 5, 10 Hz stimulation (ASSUMED). eta 15 pT/rtHz: axon at 10 um (20.7 pT) 13,160 trials (22 min); 30 um (4.7 pT) 258,597 (7.2 h); 100 um (0.56 pT) 17.7 M (20 days). eta 1 pT/rtHz: 59 / 1,150 / 78,886 trials. eta 0.3: 6 / 104 / 7,100.

2026-12-05 — NV feasibility, Aim 4 extension (SIMULATED; src/nv_feasibility.py, runs/nv_feasibility.py, notes/NV_METHODS.md). Yashwin's "yes go for it" + coordinator's robustness additions. Axon 1 um above the chip, NV point sensor 10 um below, tangential axon, unless stated.
- Why the direction gain is the same at every distance: with a vertical feed both stimuli fall as 1/rho, so electric/magnetic = B_ax/(sigma mu0 phi_ax) = 0.256 (independent of rho and I); the direction ratio is pure leakage R_mag sin(delta) for a tangential axon, so the gain over electric is 0.256/sin(delta) = 14.7x at 1 deg. Normalisation/physics identity, not robustness.
- Angle sweep (vertical feed, rho 20 um): 0.01 deg 0.74, 0.1 deg 7.4, 1 deg 74, 5 deg 371 (electric 1121). Leak at 1 deg = 93 nT sin 1 deg = 1.6 nT = 74x the 21.9 pT axon.
- Direction calibrated from the data (100 pulses of 400 us): delta 0.05-0.8 deg, ratio 3.42 at every rho = eta / (B_ax sqrt(T N)), independent of the stimulus. Floor if 1% of the stimulus field is not proportional to i(t): 17.5 at 20 um, 4.4 at 100 um (horizontal feed).
- Radial axon: direction channel holds no axon signal (point sensor).
- Matched noise (electric 50 nV/rtHz ASSUMED = 5 uV in 10 kHz; NV 15 pT/rtHz): single-shot SNR electric 4.85, NV 0.011. Trials for SNR 5: electric 2, NV 215,000 (6 h at 10 Hz). NV spike field lasts t_eff ~ 54 us, so runs/nv_averaging.py (1 ms) was optimistic by ~16x. Better sensors: 958 trials at 1 pT/rtHz, 87 at 0.3. Best case (standoff 5 um, 0.3 pT/rtHz): 23 trials.
- Sensor size (10 um standoff): point 21.9 pT; 13x50x50 um 6.3 pT; Barry 13x200x2000 0.098 pT (220x down); Barry-size trials for SNR 5: ~9e8. Stimulus direction spread over a Barry sensor 50-70 deg, but the linear sensor nulls the mean vector, so the spread does not break the null; the axon averaging does.
- Baseline (point, rho 20 / 100 um, tangential): electric 1121 / 225; electric paired 524 / 33.5; |B| 1754 / 441; direction 1 deg 30.6 / 7.7; direction calibrated 3.4 / 3.4; gradiometer 858 / 75; paired feed 703 / 59; combinations with calibrated direction 3.4-3.9. All magnetic channels need >= 2e5 trials.
- Dynamic range: largest stimulus at any NV 421 nT; linear range 1.78 uT (0.1 MHz) / 17.8 uT (1 MHz), headroom 4-42x.
- Maps (5 um pixels, 200 um square): 88-100% of the axon pattern survives fitting out the stimulus (with an unknown pad position) - the patterns are separable; the limit is noise.
- Benchmarks: our 28.8 pT peak-to-peak at 10 um vs ~36 pT simulated by Parashar et al. (arXiv:2004.14802); Barry 2016's 4.1 nT from an invertebrate giant axon is ~2e4x our mammalian axon averaged over their sensor.
