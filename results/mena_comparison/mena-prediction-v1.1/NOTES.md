# mena-prediction-v1.1 compare (Dec 5, 2026)

- **Tag check:** at 2026-12-05T22:38:31Z, origin has `00c117599d21… refs/tags/mena-prediction-v1.1` (pushed by Yashwin).
- **Run:** `python runs/mena_compare_v1_1.py data/mena_data`, with the frozen v1 prediction and rules applied to Data.mat `Art`. `Art` is (29, 512, 55) and its stimulating electrode is 404.

## Verdicts

**P1: FAIL.**
- Median in-band fraction 0.039 (needed 0.80).
- Median Spearman is NaN under the rule as coded, because amplitude 0 of `Art` is all zeros. Leaving that amplitude out, the median is 0.75 (needed 0.80).
- Per amplitude, Spearman rises with stimulus amplitude: from about 0.2–0.5 at low amplitudes to 0.84–0.88 at the top six.

**4B: FAIL.**
- The hybrid method is non-inferior on 29% of test amplitudes (needed 70%).
- The physics term explains a median of 34% of the variance (needed 80%). Per amplitude it rises from 1% to 61% with amplitude.

## What the numbers say (looked at after the verdict; the verdict does not change)

The artifact is largest at 404 and falls off with distance in the predicted order, which is why the rank correlation is high at large amplitudes. But it falls off **much faster** than the predicted roughly 1/r law.

Measured vs predicted amplitude, normalized to the 6 nearest neighbours, at amplitude index 20:

| Distance from 404 | Measured | Predicted (nominal) | Band |
|---|---|---|---|
| 100–150 um | 0.31 | 0.54 | 0.47–0.68 |
| 150–250 um | 0.11 | 0.30 | 0.25–0.46 |
| 250–400 um | 0.012 | 0.20 | 0.15–0.37 |
| 400–600 um | 0.006 | 0.13 | 0.09–0.31 |

Possible reasons. None of these has been tested, and each would need its own pre-registered prediction:
1. **Referencing.** If the recording is referenced locally or to the array average, the slowly varying 1/r far field cancels and only the steep near field remains. The band included a distant reference and a reference at the return, but not a common-average or local reference.
2. **What `Art` is.** `Art` may be the authors' processed artifact estimate rather than the raw potential.
3. **Timing.** t* is sample 6 (0.3 ms). On this system the recorded artifact at that time may be the amplifier's recovery transient after the pulse, not the quasi-static potential during it.
