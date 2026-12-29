# Computation guide (research plan v16): what to run, in what order

Every script prints what it wrote. `--quick` versions are for testing only.
Times are for the MacBook (16 GB). Assumed numbers and their basis:
notes/ASSUMPTIONS.md.

## 0. One-time setup and checks
    xcode-select -p || xcode-select --install     # C++ compiler (Mac only, once)
    pip install "git+https://github.com/wagenadl/salpa@8c06ce7#subdirectory=python"
                                     # SALPA, the author's original code, built from his source at
                                     # commit 8c06ce7 (PyPI has no Mac build; on Linux/Windows
                                     # `pip install salpa` is the same code). Python >= 3.12.
                                     # Without it the SALPA arm is skipped with a message.
    python run_tests.py              # ~10 min, all should PASS (68 tests)
    python run_tests.py --all        # + slow checks (~35 min more)

## 1. Aim 1 (Parts 1-2): the solver and the array
| Plan step | Command | Output |
|---|---|---|
| 2 anisotropic verification | `python tests/test_anisotropic.py` | results/anisotropic_verification.json |
| 2 MaxOne at 9:1:1 | `python runs/anisotropic_maxone.py` (~3 min) | results/runs/anisotropic/ |
| 7-13 blind prediction v1 | already committed + tagged `provisional-prediction-v1` | results/predictions/ |
| published chip specs (item 5, Dec 5) | notes/chip_specs.md; `python tests/test_chip_specs.py`. New runs default to the Ballini 2014 pad 9.3 x 5.4 um (`maxone.NEW_RUN_CHIP`); provisional-prediction-v1 outputs untouched. Dual-mode chip (Shadmani 2019): `CHIPS["DualMode (Shadmani 2019, 3x7.5)"]` | - |
| pad size 8.75x12 vs 5x9 um | `python runs/pad_size_sensitivity.py` (~3 min) | results/runs/pad_size/ |
| stimulator output resistance 0-100 kOhm | `python runs/stimulator_sweep.py` (~2 min) | results/runs/stimulator_sweep/ |
| report for Dr. Muller: predicted space constant (Hub Nov 29, deliverable 1) | `python runs/space_constant.py` (~30-40 min, ~6 GB) | results/runs/space_constant/ (summary.json, profiles.csv, table.csv, outline.md), figures/runs/space_constant/ |
| 15 prediction v2 | after Dr. Muller replies: edit PROVISIONAL in src/maxone.py, `python runs/predict_array.py --label prediction-v2`, commit, `git tag prediction-v2` BEFORE opening his recordings | results/runs/prediction-v2/ |

## 2. Phantom -- the PRIMARY validation (Nov 15). Predictions BEFORE Nov 21
Three separate blind predictions, each with its own git tag, each tagged before its data exist:
`phantom-prediction-v1` (field: Parts 6-7), `phantom-interface-prediction-v1` (pulse transient),
`aniso-prediction-v1` (anisotropic block, last).

### 2a. Before the first session
0. (P1, Dec 5) `python runs/quasistatic_check.py [notes/phantom_setup.json]`: omega eps/sigma, eps/sigma,
   skin depth and wavelength vs the tank for aCSF and the salines at 10 and 100 kHz (seconds).
1. Copy `notes/phantom_setup_template.json` to `notes/phantom_setup.json` and replace every ASSUMED
   value with the measured one:
   - `instrument` (Dec 5): the Analog Discovery 3 is described already (14-bit; +-2.5 V range, 0.336 mV
     step; +-25 V range; 1 MOhm || 24 pF; generator +-5 V; 100 kOhm ~ 50 uA, 47 kOhm ~ 106 uA). The
     current is MEASURED on channel 2 (electrode side of the series resistor, +-25 V range, not through
     the preamp). REQUIRED before a committed run: `instrument.preamp` gain, input impedance, input
     noise, bandwidth and coupling ("DC", or "AC" plus its measured `highpass_corner_Hz`), and
     `uncertainties.probe_height_sd_mm` (the measured repeatability of the depth stop).
     `runs/phantom_predict.py` refuses (REFUSED ...) until they are filled; `--quick` uses stand-ins.
   - `part6`: tank, fill depth, plate, stimulating disk (8 mm, Nov 16), return wire, far reference
     wire, the 15 recording distances measured from the disk CENTRE (0, 1, 2, 3 mm are over the
     disk; 3.5, 4.0, 4.5 mm are the lid's offset hole row at the disk edge). To redo the disk-size choice: `python runs/disk_size_design.py notes/phantom_setup.json`
   - `experiments`: delete any layout that will not be built. E1 = disk flush in the plate,
     E2 = same electrode in a tube with no plate, E3_return_top = mesh across the tank just under
     the surface (modelled as a solid sheet), E3_return_ring = wire ring on the plate.
   - `part7`: container, agar sphere, stimulating positions, return INSIDE the saline, traverse.
   - `uncertainties`: how well each input is known (these make the bands).
2. If the scope is available before tagging, measure the noise floor first (stimulus OFF, a few
   saved traces): `python runs/scope_noise.py data/phantom/raw/noise_*.csv --vdiv 0.002`
   and put its numbers in `instrument` and `part7.voltage_noise_V`.
3. Part 7 spacing (step 66): `python runs/traverse_design.py notes/phantom_setup.json`
4. `python runs/phantom_predict.py notes/phantom_setup.json --label phantom-prediction-v1`
   (~10 min, ~4.5 GB). Every prediction is a band in mV per uA. It also writes
   `pass_criteria.json`: the rules of `notes/phantom_pass_criteria.md` resolved for this geometry,
   including which simple models get a verdict (A3: the referenced point source; A4: the
   uniform-current disk only if it has >= 3 discriminating near-zone positions) and the
   v1.1 rule and a DESCRIPTIVE sensitivity table for the planned on-the-day inputs (fill depth,
   return and reference wire positions and exposed heights, probe tip height). Optional, on other grids:
   `python runs/phantom_sensitivity.py results/phantom_predictions/phantom-prediction-v1 --grids 8,4,2`
5. Commit and tag BEFORE any measurement (the pass-criteria file goes in the same commit):
       git add notes/phantom_setup.json notes/phantom_pass_criteria.md results/phantom_predictions figures/phantom_predictions
       git commit -m "Phantom blind prediction v1 + pass criteria"
       git tag phantom-prediction-v1 && git push && git push --tags
6. On the day, BEFORE the first reading, EVERY time: measure the fill depth, the return and reference
   wire positions and exposed heights, and the probe tip height; put the measured values in
   `notes/phantom_setup.json`; rerun step 4 with `--label phantom-prediction-v1.1`; commit; and tag
   `phantom-prediction-v1.1`. Do this whatever the size of the differences (no threshold). Compare
   the readings with v1.1. (Conductivity, temperature and pH are not rerun inputs: they enter through
   V = I G / sigma at compare time.)

### 2b. At school
- Save every scope trace raw (never edit a raw file). One reading for the measurements CSV:
  `python runs/scope_plateau.py data/phantom/raw/<files for one position>.csv [--vdiv 0.002]`
  It prints plateau_V, plateau_V_sd, n_traces and noise_floor_V (8-bit quantization included).
- Fill copies of `notes/phantom_*_template.csv` in `data/phantom/`. Measurement rows have a
  `layout` column (E1_distance, ...) and a `condition` column (A = ground at the return,
  B = ground at the far reference wire). Solutions (Dec 5): saline_9g, saline_4.5g, acsf; each reading has a `solution` column and each
  session records sigma, temperature and pH at its start and end (sessions template). aCSF recipe
  in `notes/phantom_setup_template.json` (saline_concentrations.solutions.acsf). Rule 1 runs per solution.
  The sessions CSV has a `solution` column (S1, S2, ...): repeat readings of one layout,
  condition, solution and position are averaged before Rules 1-3 (A2), so n counts positions.
- Compare: `python runs/phantom_compare.py results/phantom_predictions/phantom-prediction-v1 data/phantom/measurements.csv data/phantom/sessions.csv data/phantom/reciprocity.csv`
  It applies the committed criteria and prints the verdicts (simple models without a verdict
  role are printed as "descriptive, no verdict").

### 2c. Interface (constant-phase element), its own blind prediction
Order on the day: (1) impedance sweep, electrode in the cell and lifted out, with the wiring that
will be used for pulses; (2) predict, commit, tag; (3) only then record pulse traces.
    python runs/interface_predict.py data/phantom/impedance.csv notes/phantom_setup.json \
        results/phantom_predictions/phantom-prediction-v1 --sigma <measured> --label phantom-interface-prediction-v1
    git add results/interface_predictions figures/interface_predictions && git commit -m "Interface: blind pulse-transient prediction"
    git tag phantom-interface-prediction-v1 && git push && git push --tags
    python runs/interface_compare.py results/interface_predictions/phantom-interface-prediction-v1 --phase-us 200 data/phantom/raw/pulse_200us_*.csv
Verdict on the plateau droop only (A1, Dec 2); the rise time is printed as a value or "not resolved", no verdict.
(`python runs/interface_predict.py --demo` shows the output on a made-up sweep.)

### 2d. Anisotropic block (experiment 8, built last), its own blind prediction
    python runs/aniso_design.py                      # ~2 min: which slots give which ratio
    python runs/aniso_predict.py notes/phantom_setup.json --label aniso-prediction-v1
                                                     # ~30 min, ~7 GB: close every other program
Then commit and `git tag aniso-prediction-v1` before the block is measured. The block in the setup
file (`anisotropic`): 1 mm plates and gaps, slots 1 or 3 mm wide (odd), slot pitch an even number
of mm, staggered. Defaults: 3 mm slots every 8 mm (2.9:1, built first) and 1 mm slots every 10 mm
(9.2:1; delete this variant if it is not printed). The block's top is ABOVE the water, so this
experiment uses its own shallow fill and its own 0.5 mm electrode (`anisotropic.tank_overrides`).

## 3. Aim 2 (Part 4)
| Plan step | Command | Output |
|---|---|---|
| 18 saturation map | `python runs/saturation_map.py` (~3 min); stimulator end of the band: `--rsrc 100000` | results/runs/saturation[_rsrc100k]/ |
| 19-31 budget study, 9 arms (Dec 5: + hybrid = physics + small learned correction), budgets 1/2/3/5/10/20, variability sweep, spike-absorption check, S1 precision/recall/F1 per SNR at one threshold | `caffeinate -i python runs/aim2_budget.py` (~2-3 h; leave it running). Checks itself against the previous summary.json: the original arms must be unchanged. Uses the frozen `notes/aim2_split.json` -- never delete it | results/runs/aim2_budget/ |
| 33 latency classes | `python runs/aim2_latency_classes.py` | results/runs/aim2_budget/latency_classes.json |
| (Nov 10 exploration) | `python runs/aim2_recovery.py` | results/runs/aim2/ |
| 32 real artifacts + software spikes (one scope channel) | `python runs/aim2_scope.py data/phantom/raw/artifact_*.csv --phase-us 200 --template results/interface_predictions/phantom-interface-prediction-v1/probe_trace_200us.csv` (seconds). Needs 40-60 single sweeps (NOT scope-averaged), stimulus on, at one probe position, with a time base giving 1, 2, 2.5, 5 or 10 us per sample and at least 0.3 ms before the pulse and 1.5 ms after it. `--demo` runs it on made-up traces | results/runs/aim2_scope/ |

## 4. Aim 3 (Part 5)
FIRST, once: commit `notes/aim3_criteria.md` and `notes/aim3_criteria.json`, then `git tag aim3-criteria-v1`
and push the tag. Every new Aim 3 run below reads that file and records the commit it ran on; none may
run before the tag.
| Plan step | Command | Output |
|---|---|---|
| 34-38 thresholds vs distance, membranes | `python runs/aim3_activation.py` (~30-60 min) | results/runs/aim3/ |
| 38-43 maps, sweeps, resolvability, Jaccard, Ronchi | `python runs/aim3_maps.py` (~45-60 min) | results/runs/aim3_maps/ |
| Hub #5 activation-criterion sensitivity | `python runs/aim3_criteria_sensitivity.py` (~15 min) | results/runs/aim3_criteria/ |
| Hub #1 numerical trust: dt and dx convergence, stiff-ODE (BDF) cross-check; `--radau` optional | `python runs/aim3_numerics.py` (~1 h) | results/runs/aim3_numerics/, figures/runs/aim3_numerics/ |

## 5. Part 3 (PARKED Nov 15: only if Dr. Muller sends recordings; prediction v2 waits for his reply)
Convert his file to `data/array/areas.csv` (col,row,area_Vs,clipped), then
`python runs/array_compare.py results/runs/prediction-v2 data/array/areas.csv`.
Keep his raw files OUT of the public repo (data/array/ is git-ignored).

## 6. Dec 5 computation items (7-18): what to run
| Item | Command | Output |
|---|---|---|
| 7 strength-duration (PW 20-1000 us), Weiss/Lapicque vs Ranck 1975 | `python runs/strength_duration.py` (~30 min) | results/runs/strength_duration/, figures/runs/strength_duration/ |
| 8 numerics: dt/4, dx/4 order + GCI, BDF and Radau, rtol/atol 1e-5..1e-9 | `python runs/aim3_numerics.py` (hours with Radau; `--no-radau` skips it) | results/runs/aim3_numerics/ |
| 9 AF map, variants (a) (b), AF-threshold / full-threshold, +-20% shaded | `python runs/af_map.py` | results/runs/af_map/ |
| 10 P4 peak AF vs height: point, uniform disk, Newman disk, solved pad | `python runs/af_peak_height.py` | results/runs/af_peak_height/ |
| 11 P3 h sweep 1/2/3.5/5 mm, collapse, layer series; phantom E4 top mesh 20/40 mm | `python runs/space_constant.py` (~40 min) | results/runs/space_constant/ |
| 11b row of electrodes under a plate: closed formula (lost notebook p. 253) vs the saved item-11 profiles; theory vs simulation, post hoc | `python runs/row_formula.py` (seconds) | results/runs/row_formula/, figures/runs/row_formula/ |
| 12 P2 EIS: WaveForms impedance export -> R_s + [R_ct || CPE] with SDs; predicted R_s | `python runs/eis_fit.py FILE.csv` | results/eis/<label>/ |
| 13 R1 uncertainty budget (per input, per reading) | written by `python runs/phantom_predict.py` | results/phantom_predictions/<label>/part6_<exp>_uncertainty_budget.csv |
| 14 R2 resistor-network calibration (ladder 1k/100/10/1/1 Ohm, 47 kOhm, 5 V) | copy notes/calibration_network_template.json, fill measured values, `python runs/calibrate_network.py FILE` | results/calibration/<label>/ |
| 15 probes 6E.1-6E.3, RC chain; 6F inverse-test rule | `python runs/probe_predict.py`; `python runs/inverse_test.py` | results/probe_predictions/, results/inverse_test/ |
| 16 P5 + R5 magnetic signature (Biot-Savart, NV sensitivity) | `python runs/magnetic_signature.py` | results/runs/magnetic_signature/ |
| NV 3 + 4 (SIMULATED) field direction, NV axes, paired feed, gradiometer | `python runs/nv_uses.py` | results/runs/nv_uses/ |
| NV 1 (SIMULATED) current camera under the chip: can it locate the return? (no) | `python runs/nv_camera.py` | results/runs/nv_camera/ |
| NV 2 (SIMULATED) NV as artifact reference vs physics template, eta sweep | `python runs/nv_reference.py` | results/runs/nv_reference/ |
| NV 5 (SIMULATED) averaging / trials for the axon field | `python runs/nv_averaging.py` | results/runs/nv_averaging/ |
| NV feasibility (SIMULATED, Aim 4 extension): sensor size, angle sweep, matched-noise baseline, dynamic range, maps; definitions in notes/NV_METHODS.md | `python runs/nv_feasibility.py` (~14 min) | results/runs/nv_feasibility/ |
| NV re-check, Dec 26 (SIMULATED): corrected axon field, sensor comparison, ring pad; replaces the numbers in the NV rows above | scripts in `runs/quantum_recheck/`, order in notes/QUANTUM_RECHECK.md (needs numba) | results/runs/quantum_recheck/ |
| 17 Shadmani 2019 saturation radius (published 5 electrodes, 67.5 um) | `python runs/shadmani_saturation.py [--amplitude-mV A --range-mV R]` | results/runs/shadmani_saturation/ |
| 18 Kolber CytoView MEA 48: normalized artifact, band over grounds | `python runs/kolber_predict.py --draft` (refused without the plate schematic's ground) | results/runs/kolber_DRAFT/ |
| step 28 two-probe 1 nF mismatch: loader + Wilcoxon comparison | `python runs/mismatch_compare.py --demo`; data: `--data DIR` (refused until R_in is filled and mismatch-prediction-v1 is tagged) | results/runs/mismatch_demo/ |
| 6 mena-prediction-v1 (3C.1-3C.2, 4B, step 9): spatial artifact band, hybrid rule, cell order rule | `python runs/mena_predict.py` (done; commit, then `git tag mena-prediction-v1`); after the tag only: `python runs/mena_compare.py DIR [--observed-thresholds FILE.csv]` | results/mena_predictions/mena-prediction-v1/; rules notes/mena_pass_criteria.md |

## Never
- overwrite a committed prediction (the scripts refuse; use a new --label)
- edit raw data in place
- change a parameter after looking at measurements without labelling the
  result "fitted" and keeping the blind one
- copy SALPA's source into this repository (it is GPL; it is installed with pip)
