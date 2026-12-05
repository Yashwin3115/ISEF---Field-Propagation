# mena-prediction-v1: pass criteria (fixed Dec 5, 2026, before the tag)

Data: Mena et al. 2017 (PLOS Comput Biol 13:e1005842), repository
gomena/spike_separation_artifacts @ 898e8c2 (MIT). Before the tag only
Utils/getElectrodeCoords.m, README.md and LICENCE were downloaded
(hashes in data/mena_geometry/SOURCE.md). Art0.mat and Data.mat were never
downloaded or opened. The machine-readable rules are `RULE` in src/mena.py,
copied into results/mena_predictions/mena-prediction-v1/prediction.json;
runs/mena_compare.py refuses if they differ, or if the tag does not exist.

## Shape questions, settled from the README only
- `Art0(j, e, t)`: J = 34 stimulus amplitudes, E = 512, T = 55.
- `TracesAll(j, n_j, t, e)`: n_j = 51 trials per amplitude. The electrode axis
  is LAST here but second in Art0.
- 24 EIs `templates`, each V(e, t); stimulating electrode 404; `listAmps`.
- The compare script records the actual shapes and stops if Art0 is not
  (J, 512, T).

## Model (assumed)
Insulating array plane, homogeneous conductor above. Electrode 404 as an
equipotential disk of radius 5 um. The bath return and the recording
reference are unknown, so the prediction is a BAND over 5 returns (distant
ground; rings of 3 and 6 mm in the array plane; a wire 2 mm above; a wire
3 mm to the side and 1 mm up) x 2 references (a separate distant reference;
the reference at the return, the return's access resistance as a 0.25 mm
sphere), widened by +-2 x 5% electrode gain spread. Amplitudes are
normalized to the mean of the 6 nearest neighbours of electrode 404 (60 and
67 um). Nominal at 60 / 120 / 300 / 600 um: 1.08 / 0.54 / 0.215 / 0.107.

## P1: spatial artifact pattern (3C.1-3C.2)
For each amplitude j of Art0: t* = the sample where the mean |Art0| over the
6 neighbours peaks; measured amplitude = |Art0(j, e, t*)| / mean over the 6
neighbours. Scored electrodes: within 600 um of electrode 404, not 404
itself, predicted nominal >= 0.05 (153 electrodes).
**Pass:** median over amplitudes of the in-band fraction >= 0.80 AND median
Spearman rho (predicted nominal vs measured) >= 0.80.

## 4B: hybrid method
Calibration = even amplitude indices, test = odd. Hybrid = physics pattern x
per-electrode gains (fitted on calibration, normalized to median 1, clipped
to 1 +- 3 x 5%) + rank-2 correction from the calibration residuals.
Comparator = rank-3 low-rank basis from the calibration amplitudes. On each
test amplitude both fit time courses only.
**Pass:** hybrid residual RMS <= 1.02 x low-rank residual on >= 70% of the
test amplitudes AND the physics term alone explains >= 80% of the variance
(median over test amplitudes).
Synthetic test (tests/test_mena.py, 5% gain spread, 10% unmodelled
component): a true pattern from the band passes; electrode-shuffled
patterns fail.

## Step 9: which of the 24 cells respond first
Prediction (a rule, because cell positions exist only in the recorded EIs):
a cell's footprint is the set of electrodes where its EI peak-to-peak is
>= 10% of its own maximum (electrode 404's own value ignored). Cells are
ranked by the smallest distance from electrode 404 to their footprint;
nearest = first to respond (threshold rises monotonically with distance in
every model here; Aim 3: 1 : 2.6 : 8.5 at 0, 10, 20 um).
Observed: the 50% activation amplitude per cell (inf if never reached
within listAmps), e.g. from the authors' Example.m, supplied as a CSV.
**Pass:** Spearman rho >= 0.5 with permutation p < 0.05 AND the first cell
to respond is among the predicted top 3.

## Order of operations
1. Commit the prediction (runs/mena_predict.py output) and this file.
2. Yashwin: `git tag mena-prediction-v1` and push the tag.
3. Only then download Art0.mat / Data.mat and run
   `python runs/mena_compare.py DIR [--observed-thresholds FILE.csv]`.
