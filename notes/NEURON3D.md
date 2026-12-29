# Aim 3 add-on: a whole real neuron in our field (Dec 28, 2026)

**Result.** The start of the axon (the axon initial segment) fires at the lowest voltage, 86 mV. Even with the pad
right under the cell body, the spike starts in the axon, 55 um away, and it takes about 1.9 V.
Everything here is simulated.

## The cell
A real rat cortical neuron that another lab grew on a 26,400-electrode, 17.5 um pitch chip, imaged and traced
(NeuroMorpho.Org, Buccino_Hierlemann_Cell2; Buccino et al. 2022, bioRxiv 10.1101/2022.08.03.502468).
Cell body 16 um across, 4.2 mm of dendrites, 9.5 mm of axon. Its axon grows out of a dendrite, about 45 um from the
centre of the cell body. We did not image it. Our part is the field, the neuron code and the runs.

## Method
Same solved field, pulse (200 us per phase, positive first), 37 C channels and firing rule as the main Aim 3 model.
About 3,000 compartments. New: cell body and dendrites with the channel densities of the same published model
(Mainen & Sejnowski 1996), and the outside of the cell body split into 16 rings, because the field differs between its
bottom and top. "Starts" = first place more than 50 mV above an identical run with sodium channels blocked, because a
strong pulse pushes the membrane above 0 mV even without a spike.

## Voltage needed (pad centred under each part)
| Pad under | Voltage | Spike starts in |
|---|---|---|
| start of the axon | 86 mV | start of the axon, under the pad |
| axon, 100 to 400 um along | 120 to 134 mV | axon, under the pad |
| cell body | about 1.9 V | start of the axon, 55 um away |
| dendrites, 30 / 60 / 100 um out | no spike up to 3 V | none |

Every electrode in a 24 x 26 patch (624): 293 can fire the cell below 3 V. All 293 spikes start in the axon or its
start, none in the cell body or dendrites. The most sensitive electrode (91 mV) sits under the start of the axon.
For 58 pads near axon tips less than 500 um of axon was left, so the check point was the tip.

## Checks
- Old straight axon through the new code: 104.7 and 291.5 mV (old code 104.7 and 291.2).
- NEURON 9 (standard simulator, original ModelDB channel files): 85.9 / 122.6 / 1838 mV and no spike, vs ours
  86.0 / 124.4 / 1971 mV and no spike. Within 0.2%, 1.5% and 7%.
- Time step 4x finer: 84.9 / 121.3 / 1897 mV. Compartments 2x finer, 32 soma rings: no change.
- Cell 0.1 / 0.5 / 2 / 5 um above the chip: start of axon 81 / 86 / 111 / 175 mV. It stays the easiest part.
- tests/test_neuron3d.py: same spike as src/neuron.py to 0.00001 mV; input conductance matches the exact cable formula.

## Why the start of the axon wins: channels, not shape
Same channels everywhere: 126 (start of axon), 128 (axon), 145 (dendrite), 151 mV (cell body), nearly equal.
So this result comes from where the sodium channels are, and those densities are an input from the literature.
Sodium in body + dendrites raised 10x / 20x / 30x / 40x (Kv 200):
- cell body 2048 / 2022 / 349 / 288 mV; from about 30x the spike starts in the cell body itself
- dendrite none / 315 / 199 / 187 mV
- start of axon stays at 91 mV (10x and 40x), still the lowest
Safe claim: "the start of the axon needs the least voltage". Not safe: "the cell body can never fire first".

## Against published measurements (post-hoc, nothing was fitted)
Radivojevic et al. 2016, Sci Rep 6:31332: rat cortical neurons, similar chip, same pulse shape. Most sensitive sites,
at the initial segment: about 40 to 90 mV (two extremes at 20 and 30). Cell body: generally above 400 mV, sometimes
none up to 1,000 mV. Ours: 86 mV and about 1.9 V (0.29 to 2.0 V over the sodium range).
This is agreement with numbers read BEFORE the run, not a blind test. Their pads were smaller (8.2 x 5.8 um),
and the paper does not say outright whether +-V is per phase; we read it as per phase.

## Limits
One cell. Heights above the chip are assumed (confocal z is too coarse). Simplified channels; no spines, calcium or
glia; the cell does not disturb the field. Very large voltages under the cell body (above about 1 V) would probably
damage a real membrane, so read 1.9 V as "far harder", not as a usable dose.

## Main numbers do not change
105 mV and about 5x stay the headline: they are the straight, compartment-converged axon. The 86 mV is this one cell.
Do not quote a point-source ratio from this run (the point formula was not refined here).

## Files
src/neuron3d.py, runs/aim3_neuron3d.py (sites | checks | map | movie), runs/aim3_neuron3d_crosscheck.py,
tests/test_neuron3d.py, data/neuromorpho/, results/runs/aim3_neuron3d/, figures/board/make_neuron3d*.py

## Board captions
- N2: "A real neuron's shape (Buccino et al. 2022) in our solved field. The start of the axon fires first, at 86 mV. Simulated; branches drawn thicker than life."
- C3: "Simulated on one real cell shape. *Radivojevic et al. 2016, similar chip, same pulse; arrow = above 400 mV."
- C4: "Simulated. All 293 electrodes that fire the cell start the spike in the axon, none in the body or dendrites."
- Photo credit: "Neuron shape: NeuroMorpho.Org, Buccino et al. 2022."
