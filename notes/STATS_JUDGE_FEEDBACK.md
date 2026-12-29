# Statistics added after the Dec 10 fair (judge feedback, Dec 2026)

Judges asked for: (1) what we did vs existing data, (2) independent / dependent /
controlled variables, (3) model vs baseline with a statistical test, (4) fits to
known curves with R². Everything below was computed AFTER the Mena blind test
(mena-prediction-v1.1) and changes none of its verdicts. alpha = 0.05 for every
test, set before running.

Scripts (run in this order): `runs/stats_mena.py DIR` (DIR holds Data.mat),
`runs/stats_aim2_paired.py`, `runs/stats_solver_aim3.py`, `runs/stats_figures.py`.
Results: `results/stats/*/summary.json`. Figures: `figures/board/stats/S1–S5`.

## 1. Mena retina recordings (REAL, public, existing data; post-hoc)

153 scored electrodes, 28 stimulus levels (0.22–2.9 µA), 51 trials each. Checked:
the authors' `Art` is exactly the plain mean of the 51 raw trials (not processed),
which rules out "maybe Art was processed" as the reason for the faster falloff.

| Analysis | Result |
|---|---|
| Spearman ρ, our model | median 0.75 (bootstrap 95% CI 0.72–0.76; best level 0.88) |
| Baselines: plain distance, point source 1/r | median 0.75 and 0.75: **the same ranking**. For one pad on a flat array, every model's prediction falls steadily with distance, so the rank test cannot tell them apart. |
| Split-half noise ceiling | 0.89 → the data could support ρ ≈ 0.89, so the gap from 0.75 is model error, not noise |
| Randomization test (10,000 shuffled layouts) | p < 0.001 (chance 95th percentile ρ = 0.11) |
| Log-log slope, t-test H₀: slope = −1.00 (model) | at 1.3 µA: slope −2.74, 95% CI −3.03 to −2.44 (trial bootstrap −3.50 to −2.44), t(151) = −11.7, p < 0.001, r² = 0.69. Median over 28 levels −2.22 (bootstrap CI −2.48 to −2.13). 22 of 28 levels reject −1. |
| Slope vs current | −0.3 to −1.1 (point-source-like or flatter) at the 6 lowest currents, where ρ is also low and noisy, steepening to −2.5 to −3 above ~0.4 µA. Suggests something that grows with current (amplifier/recording effects), but untested. |
| Curve fits, median R² (log scale) | point source A/r 0.44; exponential 0.60; power law 0.66 (n ≈ 2.2, best by AIC at 23/28 levels); our locked model with no fitting −0.97 (worse than a flat line on magnitude) |
| Ablation | All 9 return/reference variants and the bare point source: ρ 0.750–0.752, R² −0.7 to −2.1. Disk shape and return path do not matter at ≥ 60 µm. EXPLORATORY: model + common-average referencing: ρ 0.71, R² +0.23 (better magnitude). Supports the referencing idea; post-hoc, needs its own blind test. |

**Plain-English takeaway:** the model gets the ORDER right far beyond chance, but the
real artifact fades about twice as fast (power ~2.2 instead of 1). Plain distance
does exactly as well at ordering, so on this dataset the model's value is not in
ranking. Our model is NOT better than point source on these data; the two make the
same prediction here.

Note on the slope t-test: it treats electrodes as independent, which neighbours
are not, so the trial-bootstrap CI is the safer interval. Both exclude −1.

## 2. Aim 2 artifact removal (SIMULATED, our test bench)

Same S1 setting as Dec 5 (629 electrodes, noise 5 µV, SNR 25, one detector
threshold for all methods). Rebuilt with the same code and seeds; the pooled F1 of
every method matches the committed Dec 5 values exactly. F1 per test pulse (20):

| Physics template vs | mean F1 | difference (95% CI) | matched-pairs t(19) | p (one-sided, Bonferroni ×6) | wins |
|---|---|---|---|---|---|
| blanking 1 ms | 0.90 vs 0.76 | +0.138 (+0.129 to +0.148) | 31.2 | < 0.001 | 20/20 |
| low-rank per-pulse (data-only) | 0.90 vs 0.87 | +0.033 (+0.027 to +0.040) | 10.6 | < 0.001 | 20/20 |
| low-rank fixed | 0.90 vs 0.87 | +0.029 (+0.023 to +0.035) | 9.4 | < 0.001 | 20/20 |
| per-channel average | 0.90 vs 0.65 | +0.252 | 47.1 | < 0.001 | 20/20 |
| no correction | 0.90 vs 0.34 | +0.564 | 135.9 | < 0.001 | 20/20 |
| physics per-pulse | 0.90 vs 0.90 | 0.000 | −1.0 | n.s. | 1/20 |

Wilcoxon signed-rank (backup, no normality needed) agrees: p < 0.001 for all
except physics per-pulse. Caveat: simulated data are cleaner than real recordings,
so the t-values are large; the size of the difference matters more than p.

## 3. Solver vs exact formulas (SIMULATED)

| Check | R² | max error |
|---|---|---|
| Point source in a box, 7 distances | 0.9999 | 0.9% |
| MaxOne fluid layer vs exact image series, 220 distances | > 0.9999 | 0.6% |
| 2h/π decay, exponential fit to the solver's tail (1 mm fluid) | 0.9995 | fitted length within 0.1% of the exact series |

## 4. Aim 3 threshold, disk vs point shortcut (SIMULATED)

| sideways offset (µm) | 0 | 5 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|---|
| solved field (mV) | 105 | 110 | 291 | 623 | 1088 | 2459 |
| point shortcut (mV) | 25 | 131 | 352 | 690 | 1159 | 2534 |
| ratio | 4.1 (≈5.0 grid-refined) | 0.84 | 0.83 | 0.90 | 0.94 | 0.97 |

The ~5× gap is only for an axon directly over the pad, where the point formula
blows up. From 5 µm to the side, the shortcut is within 3–17%. Six positions
are too few for a test, so this stays a table. Say "~5× directly over the pad".

## Board text (paste-ready; no mentor/institution names, "quantum sensor" only)

**What we did vs existing data**
The retina recordings are existing public data, recorded and shared by Mena et al.
(2017). We did not collect them. We built the 3D field model and all the code,
locked our predictions in a timestamped file before downloading the data, and did
every analysis. The artifact-removal (Aim 2) and axon (Aim 3) results come from
simulations we wrote and ran. Saline-tank measurements are our own (planned, January).

**Variables**
- Independent: distance from the stimulating electrode; stimulus current/voltage;
  electrode model (real disk vs point source); artifact-removal method; axon position.
- Dependent: artifact size at each electrode; ranking agreement (Spearman ρ);
  spike-detection F1; activation threshold (mV).
- Controlled: electrode layout and spacing; fluid conductivity (1.5 S/m); pulse shape
  (biphasic, 200 µs per phase); noise level; one detection threshold for every
  method; axon at 37 °C with the same channel parameters.

**Statistics (one box)**
- Model vs baselines, real data: ranking far above chance (randomization p < 0.001),
  but the same as plain distance (ρ 0.75 both). Noise ceiling 0.89.
- Fit to known curves, real data: the artifact falls off as r^−2.2 (95% CI −2.48 to
  −2.13), steeper than the r^−1 physics predicts (t-test p < 0.001). Power law
  R² 0.66 vs point source 0.44.
- Accuracy difference, simulation: physics template beats blanking on all 20 test
  pulses, F1 +0.14 (95% CI 0.13–0.15), matched-pairs t(19) = 31.2, p < 0.001.
- Solver vs exact formulas: R² > 0.999, max error < 1%.
- alpha = 0.05 set before running; all tests reported; Bonferroni where several.

## Things not to say
- "Our model outperformed point source on public data." Not true: same ranking,
  and both miss the magnitude. The model's wins are in simulation.
- "The 5× holds everywhere." Only directly over the pad.
- "Significant" about the Mena ranking vs distance. There is no difference to test.
