# mena-prediction-v1.1: the same frozen test on the artifact centred on electrode 404

**Written:** Dec 5, 2026, before any v1.1 score was computed. Yashwin chose this ("both", 22:24 UTC).

## Why v1.1 exists

The v1 compare scored the prediction against `Art0.mat`. Art0's artifact is centred on electrode 316, not 404 (results/mena_comparison/mena-prediction-v1/NOTES.md). So v1 compared a pattern centred on 404 with data centred 808 um away. The v1 verdicts (P1 FAIL, 4B FAIL) stay on record as "invalid: wrong stimulating electrode".

## What v1.1 changes

Only the data source changes. Everything else is identical to the tagged v1.

- **Data:** `Data.mat` variable `Art`, shape (29, 512, 55), read as (j, e, t). Its stimulating electrode is `stimElecs` = 404, the electrode the prediction was made for.
- **What was seen before writing this:** only the ranks of its 8 largest electrodes (404 and its neighbours). No band, Spearman or fit values were computed on it.

## Unchanged from v1

- **Prediction:** results/mena_predictions/mena-prediction-v1/prediction.json (geometry only).
- **Rules:** the `RULE` dict in src/mena.py. runs/mena_compare_v1_1.py refuses if `RULE` differs from the tagged prediction.
- **P1:** the procedure and thresholds in notes/mena_pass_criteria.md, i.e. in-band fraction >= 0.80 and Spearman >= 0.80, with medians over amplitudes.
- **4B:** even amplitudes for calibration, odd for test; rank 2; gains clipped; non-inferior on >= 70% of test amplitudes; physics VE >= 0.80.

## Caveat, stated before the run

The repository does not say how `Art` was made. It may be the authors' artifact estimate rather than a raw average. Either way it is an artifact tensor for electrode 404 stimulation, which is what the prediction describes.

## Order

1. Commit this file and runs/mena_compare_v1_1.py.
2. Yashwin tags this commit `mena-prediction-v1.1` and pushes the tag.
3. Run `python runs/mena_compare_v1_1.py data/mena_data`. It refuses without the tag.
