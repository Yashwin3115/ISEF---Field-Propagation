# Spike recovery: more cells, limits, and speed (Dec 30, 2026)

Status: EXPLORATORY. Known recordings, not blind. Changes no tagged file and no earlier verdict. Several tests were added after seeing results; they are marked "post hoc".

## Correction to the Dec 29 real-data result (read this first)
Yesterday the matched filter matched the authors' algorithm on the one retina cell that fires. That is still true, and it now holds pulse by pulse (all 1,479 pulses, F1 = 1.00, even with 5 calibration pulses per current). **But it is not evidence that artifact removal works.** With NO artifact removal at all, that cell is read just as well (F1 = 0.999 matched filter, 1.00 half-height threshold). On its electrodes the artifact is mostly over before the spike arrives, about 0.5 ms into the recording. The result shows the spike detector works on real spikes.

## Data and test design
- Mena et al. 2017 (public, primate retina): 24 cell shapes, one stimulating electrode, 51 repeats at 29 currents. Only cell 18 fires reliably, so real firing can be scored for one cell only.
- For the other cells, known spikes were added to real recordings (a HYBRID test). Only pulses where the authors' algorithm finds no spike of any cell were used, so no spike was added on top of a spike. That leaves 22 currents, up to 1.51 uA.
- Added spikes differ from the shape the detector knows: height 0.7 to 1.0, duration 5% SD, timing jitter 0.05 ms.
- Three places: the cell's own place (far from the stimulus for most cells: artifact only about 0.04 of the spike); moved beside the stimulating electrode (up to about 1.1 times the spike); moved onto the stimulating electrode (up to about 6 times the spike).
- Score: F1. Right means within 0.5 ms. The authors' labels are a reference, not the truth.

## 1. All 24 shapes, 10 calibration pulses at each current
| Method | Own place | Beside | On the stimulating electrode |
|---|---|---|---|
| Template subtraction + half-height threshold | 0.39 | 0.38 | 0.39 |
| Template subtraction + matched filter | 0.29 | 0.28 | 0.29 |
| Dr. Fried's recipe alone (average the spike-free pulses) | 0.46 | 0.44 | 0.45 |
| Artifact carried up from a lower current + matched filter | 1.00 | 1.00 | 0.98 |
| Same, also scaled with current | 0.99 | 1.00 | 0.97 |
| No removal, matched filter (separate run, firing chance 0.5) | 1.00 | 1.00 | 0.93 |
| No removal, half-height threshold (same) | 1.00 | 1.00 | 0.43 |

- Better than template subtraction for 24 of 24 shapes at all three places (p < 0.001).
- Why template subtraction fails: when most pulses make the cell fire, the average contains the spike, and subtracting it removes the spike too. More calibration pulses do not help (3 to 20 tested).
- **Scaling with current adds nothing here.** The gain comes from using a lower, quiet current.
- Precision, recall and false alarms (scaled, N = 10): own 0.997 / 0.989 / 0.1% of quiet pulses; beside 1.000 / 1.000 / 0.02%; on 0.991 / 0.956 / 0.3%. Median timing error 0.01 ms. Per cell and per current: `out/bench_*.npz`.
- On the stimulating electrode the score is about 1.00 up to 1.01 uA and about 0.94 above 1.1 uA, where the authors note the stimulator changes range and the artifact changes shape and sign.
- Against the authors' algorithm on the same added spikes (both see every pulse): beside, a tie (1.000 each). Own place, theirs is slightly better (0.998 vs 0.985; better on 16 cells, ours on 1). It uses more electrodes and all cells at once. Ours is not better than theirs.

## 2. When can a spike be recovered? (figure R1)
Real spike shapes, real noise, the real artifact shape from the stimulating electrode, enlarged up to 3,000 times the spike.
- What matters is (fraction of artifact left) x (artifact / spike). Recovery is safe while that stays below about 0.76 (half of the shapes) or 0.40 (the hardest 5%).
- At the 1,100x our solver gives near a pad, subtraction must be right to about 0.04 to 0.07%. The "0.091%" rule of thumb (1/1,100) is slightly too generous, because shapes overlap differently.
- The same rule held with 12,312 REAL template errors: leftover fitted size under 0.2 of a spike gave F1 = 1.00 (5th percentile 1.00); above 0.5 it failed.
- Noise matters less: F1 0.98 at 4 times the real noise with 5 to 10 calibration pulses, 0.87 to 0.89 at 8 times. Going from 1 to 50 calibration pulses changes little.
- Saturation: if the amplifier is blind until 0.3 ms or more after the spike's peak, the spike is gone (F1 0.13 or less). Until then recovery stays near 1.
- F1 of 0.67 is what always guessing "spike" scores in this test. Values near it mean no information.

## 3. Where scaling with current does help (figure R2, post hoc)
Artifact learned at ONE lower current, then real artifacts at higher currents, enlarged. Same stimulator range.
| Artifact / spike | Retina, scaled | Retina, not scaled | Mouse brain, scaled | Mouse brain, not scaled |
|---|---|---|---|---|
| about 1 | 1.00 | 1.00 | 1.00 | 0.89 |
| about 3 | 0.98 | 0.95 | 0.92 | 0.53 |
| about 5 | 0.91 | 0.85 | 0.82 | 0.37 |
| about 10 | 0.79 | 0.67 | 0.69 | 0.21 |
| about 19 | 0.68 | 0.53 | 0.59 | 0.14 |

- Scaling cuts the real template error on the stimulating electrode from 36% to 12% (medians). That buys about 3 times more artifact.
- From about 10x up, even the scaled version is close to guessing. So this method alone does NOT reach the 1,100x case.
- Across the 1.1 uA range change scaling fails (error over 100%). Recalibrate in each stimulator range.
- "Proportional to current" is a general property of fields in fluid, not something special to our solver.
- Tried and dropped: fitting spike size and artifact size together for each pulse. Almost the same as scaling (brain 0.93 vs 0.92 at 3x; retina slightly worse).

## 4. Does the spike's shape matter? 9,156 mouse brain units
Someck et al. 2023 (Commun Biol 6:950; zenodo 8286842, CC BY; mouse neocortex and hippocampus CA1, 20 kHz). HYBRID: brain spike shapes on retina noise and retina artifacts, heights made equal, channel layout different from ours.
- With clean subtraction every shape is recovered (F1 1.00).
- On the same footing, brain shapes tolerate about 3.5 times less leftover artifact than the retina shapes (0.30 vs 1.04). Likely reason, not proven: they were recorded with a wide filter (from 0.1 Hz), so they keep slow after-waves that look like the slow artifact tail.
- Upward spikes are a little harder (0.26), spikes with an early upward part a little easier (0.36), ordinary downward spikes 0.30. CA1 0.31, neocortex 0.28. Width hardly matters (rho 0.16). Total size across the 4 channels matters most (rho 0.79).
- Groups here are simple ones made for this test, not the paper's.

## 5. Closed loop: how soon can a spike be reported? (figure R2)
Recordings replayed sample by sample. Not a working device or implant.
- Real cell 18: reported at the spike's peak (0.5 ms into the recording) with F1 1.00.
- Added spikes on the stimulating electrode up to 1.01 uA: F1 0.999 at the peak + 0.04 ms.
- Up to 1.51 uA it drops to 0.77 to 0.87, and waiting about 0.5 ms helps (0.77 to 0.87).
- Computing: about 9 microseconds per pulse for one cell, 0.13 ms for 24 cells, on one core of a cloud server in Python. An implant chip is slower; not tested.
- For scale: deep brain stimulation at 130 pulses per second leaves 7.7 ms between pulses. This only says the timing is not the obstacle. DBS sensing uses larger group signals (the first evoked peak comes about 4 ms after a pulse), not single spikes, and the RNS epilepsy device detects patterns in brain-surface field recordings (PMC4598207), not single spikes.

## What can and cannot be said
- Can: the spike detector agrees with a published algorithm on real spikes; simple averaging fails when the cell fires on most pulses; there is a simple rule for how clean subtraction must be; scaling helps once the artifact is several times the spike.
- Cannot: that we beat the published algorithm; that real recordings prove our artifact removal; that our field solver predicted these artifacts; that this works at 1,100x; that this is a working closed-loop implant or a treatment for Parkinson's or epilepsy.

## Run
Needs Octave, numba, Mena's Data.mat and Art0.mat, and Someck's s_full_dataset.mat (see `paths.py`). About 15 to 20 minutes on 4 cores.

    MENA_DIR=... SOMECK_MAT=... bash runs/spike_recovery_bench/run_all.sh

## Sources
Mena 2017 (PLOS Comput Biol 13:e1005842); Someck 2023 (Commun Biol 6:950); Cai 2011, 2013; DBS rate and evoked-response timing from PMC7059818; epilepsy device detection from PMC4598207.
