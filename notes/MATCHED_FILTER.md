# Matched-filter spike recovery (Dec 29, 2026)

Source of the idea: Dr. Shelley Fried's email (Dec 29, 2026); Cai et al. 2011, J Neurophysiol 106:153 (Fig. 5); Cai et al. 2013, J Neural Eng 10:036009 (Fig. 1).
Status: EXPLORATORY. Done after the Dec 5 results; changes no earlier number, verdict or tagged file.

## Method
1. Average the repeats that have no spike to get the artifact. Subtract it.
2. Slide the cell's known spike shape along the trace. A fitted size above half the known spike counts as a spike.
3. Re-average the artifact from the repeats without a spike and repeat.
4. Our addition: when every repeat has a spike, there is no spike-free average. Scale up the spike-free artifact from a lower current (fields are proportional to current).

## Real recordings (Mena et al. 2017, public; cell 18, 51 repeats at each of 29 currents)

> **Dec 30, 2026 correction:** this cell can be read just as well with no artifact removal at all, so this section shows the spike detector works on real spikes, not that artifact removal works. Details: `notes/SPIKE_RECOVERY_BENCH.md`.

- Fraction of repeats with a spike equals the authors' own algorithm at all 29 currents. This compares two algorithms on the same data; there is no independent record of the true spikes.
- Independent check: electrode 403 was never used to decide. The recovered spike there matches the cell's known shape, r = 0.96 to 0.99 at the 5 currents where some repeats fire and some do not (shuffled labels: p < 0.001 each), and 0.97 to 0.99 at the 6 highest currents (step 4). Its size is 0.69 to 0.91 of the known shape.
- The recipe alone (steps 1-3) reports 0% at the 6 highest currents, where 90 to 100% of repeats fire. Step 4 fixes that.
- The spike's trough is 0.45 to 0.5 ms into the recording, so 1 ms blanking would remove it.
- Scaling error of step 4 between neighbouring currents: 7 to 12% at 0.83 to 1.61 uA, except 28% across the known breakpoint at 1.1 uA.
- Settings check: five electrode choices all give the same answer with the 0.5 cut-off. At 0.3 they differ by up to 0.08. At 0.7, electrode 403 alone fails and the set without 396 differs by up to 0.14.
- False alarms: across 24 cells at the 15 lowest currents, within 0.01 of the authors' rates.
- Changed after the first run: step 4 first took its spike-free level from the recipe alone, which mislabels all-spike levels as quiet, so currents from 2.0 up read 0%. It now uses its own decision. This was found by comparing with the authors' curve, so it is not blind.

## Simulation (Aim 2 S1 setting, physics template, 20 test pulses)
F1 score:

| noise (uV) | threshold k = 5 (Dec 5) | threshold tuned, 1 ms dead time | matched filter |
|---|---|---|---|
| 5 | 0.90 | 0.96 | 0.99 |
| 10 | 0.87 | 0.86 | 0.99 |
| 20 | 0.64 | 0.48 | 0.94 |
| 40 | 0.22 | 0.09 | 0.45 |

- Matched filter better on 20/20 pulses vs the Dec 5 detector at every noise level. Planned test vs the tuned threshold: p < 0.001 (Bonferroni x4), 19/20 or 20/20.
- Stress test (evoked spikes 15% slower, 20% smaller than the template): 0.99, 0.99, 0.90, 0.33. Still ahead at every noise level.
- Per-channel averaging stays poor (0.69 at 5 uV) because it averages evoked spikes into the artifact.
- Easier than tissue: one cell per electrode, fixed shape, white noise, one clean spike per training snippet.

## Limits
- One responding cell in one retina.
- On the real data the artifact comes from the recording itself, not from our field solver. Our physics enters only through step 4.
- Does not address why the measured artifact falls off faster with distance than the model.

## Run
    python tests/test_matched_filter.py
    python runs/aim2_matched_filter.py          (~3 min)
    python runs/mena_matched_filter.py DIR      (DIR holds Data.mat)
    python runs/matched_filter_figures.py
