# mena-prediction-v1 compare: result and a provenance problem (Dec 5, 2026)

- **Tag check.** At 2026-12-05T20:42:06Z, `git ls-remote --tags origin` showed mena-prediction-v1 at e88c6b4. The data were downloaded after that (data/mena_data/SOURCE.md has the hashes).
- **Run.** `python runs/mena_compare.py data/mena_data` at 7ee4d41: the committed rules, with the loader fix for the actual file layout. Art0.mat holds `Arts0` (34 x 511 x 55) plus `els`; one electrode (316, 1-based) is absent.

## Verdicts under the committed rules

| Test | Result | Key numbers | Pass needs |
|---|---|---|---|
| P1 (spatial pattern) | **FAIL** | median in-band fraction 0.023; median Spearman -0.21 | 0.80 and 0.80 |
| 4B (hybrid) | **FAIL** | non-inferior on 29% of test amplitudes; median physics VE 0.083 | 70% and 0.80 |
| Step 9 | **NOT RUN** | — | — |

Step 9 needs the observed 50% activation thresholds from the authors' Example.m (MATLAB). Neither MATLAB nor Octave is on this machine.

## Why the P1 and 4B failures do not test the physics

This diagnostic was done after the verdict. It does not change the verdict.

**Art0.mat is not centred on electrode 404.**
- At every amplitude, the largest |Arts0| values sit on electrodes 308, 324, 312, 73, 320 and 65. Those are exactly the six nearest neighbours (60 and 67 um) of the absent electrode 316, which is 808 um from 404.
- So Art0's stimulating electrode is 316, and it is left out of `els` for that reason.
- The prediction was centred on 404, taken from the README's "Stimulating electrode indexes stimElecs (here, 404)". That line describes Data.mat, not Art0.mat.
- The README gives Art0 as J = 34; Data.mat has 29 amplitudes. These are different stimulation series.

**Data.mat does have an artifact centred on 404.** Its variable `Art` is (29, 512, 55), and the top electrodes are 404 and its neighbours.

## Possible follow-ups (Yashwin decides; not run)

**v1.1:** the same committed rules, unchanged, applied to Data.mat `Art` (stimulating electrode 404, as predicted). Write the spec, commit it, tag it, then run.
- Only the ranks of the 8 largest electrodes of `Art` have been looked at. No band or Spearman values have been computed on it.

**Step 9:** install Octave (a download that needs his approval), run Example.m for the per-cell thresholds, then run the compare with `--observed-thresholds`.

## Step 9 (run later on Dec 5, after Yashwin's "both" and "ok micromamba")

### Observed thresholds

- **Tools.** Octave 10.3.0 (conda-forge, installed in ~/octave-env with micromamba; no admin rights needed). The authors' code is in data/mena_code at the pinned commit, with hashes in SOURCE.md.
- **Driver.** runs/mena_step9_octave.m runs Example.m's pipeline (InitializeArrayRobust on Art0, then DoSpikeSortingLargeScale on Data.mat, with tarray [0 7:33] as in Example.m).
- **Compatibility shims** (runs/octave_shims):
  - optimoptions mapped to optimset;
  - nansum, nanmean, nanvar, nanmax, nanmin;
  - a lower-case copy of MakeActionPotential.m;
  - one line in a copy of SpikeSortingAllCases.m: ArtF starts as an empty 0 x 512 x 55 array, because Octave mis-sizes MATLAB's implicit creation. No other change.
- **Threshold rule.** The fraction of the 51 trials with a spike at each amplitude; the 50% amplitude is linearly interpolated (observed_thresholds.csv, activation_curves.csv).
- **Result.** Only **cell 18** (1-based) reaches 50%, at 1.556 (listAmps units). The other 23 cells never reach it (Inf).
- **Discrepancy with the authors.** Example.m's comment says only neuron 17 was activated. This Octave reproduction gives 18, and cell 17 never exceeds 0.10. The cause is unknown: possibly Octave's fminunc vs MATLAB's trust-region, or the comment refers to another version. It cannot be checked without MATLAB.

### Verdict under the committed rule: FAIL

| Criterion | Result | Needed |
|---|---|---|
| Spearman | 0.33 | >= 0.5 |
| Permutation p | 0.086 | < 0.05 |
| Responding cell in the predicted top 3 | **YES** | yes |

The predicted order (footprint distance to 404) is: cells 19 and 18 tied at 60 um, then 20 at 162 um. So the one activated cell is (tied) the nearest predicted.

### Caveat found after the verdict

With a single responding cell, the Spearman criterion cannot be met. The largest attainable rho, with the responder at the nearest predicted cell, is 0.331. The rule fixed before the tag assumed several responders. The verdict stays FAIL. The informative result is that the only activated cell is the one the rule ranks first (tied).
