# Firing prediction for the Kolber lab's sensory neurons (kolber-firing-v1)

Written Dec 28, 2026, before the students have received any recording from the lab. Lock it by tagging this commit `kolber-firing-v1`. After the tag, any change is a new version under a new tag.

This covers when the cells fire. The stimulus artifact pattern on the same plate is a separate prediction (`runs/kolber_predict.py`) that still needs the plate's ground positions.

## Setup assumed
From Dr. Fofie's Dec 3 email: Axion CytoView MEA 48, 50 µm PEDOT pads 350 µm apart, voltage-controlled biphasic pulses, cathodic first, 200 µs per phase, at 200, 400, 600, 800 and 1000 mV, 40 pulses each, one every 3 s, 37 °C. Cells: Anatomic RealDRG (catalog 1020-1M).

## Model
- **Channels:** Nav1.7, Nav1.8, delayed-rectifier K, A-type K and leak. Kinetics: Verma et al., arXiv:2001.04915, Appendix A.
- **Amounts:** set so a simulated voltage clamp gives the currents measured on RealDRG cells: sodium 300, TTX-resistant sodium 30, potassium 300 pA/pF (Stem Cell Res Ther 2024, 10.1186/s13287-024-03696-2).
- **Check not used for setting anything:** a 17 pF cell needs 100 pA to fire. Measured: 121 ± 16 pA.
- **Axon sodium is a guess.** With the cell-body amount of sodium, the axon does not conduct at 37 °C. The model therefore uses 2 to 10 times more Nav1.7 in the axon. This is the largest uncertainty.
- **Field:** exact solution for a disk electrode, checked against our solver (within about 1%).
- **Unknowns drawn at random** in 240 simulated cultures: axon sodium, potassium, temperature factor, axon resistance, electrode capacitance (10 to 200 nF), lead resistance (0 to 10 kΩ), medium conductivity (1.2 to 1.8 S/m). 189 were kept: their axons conduct at 0.1 to 1.0 m/s and stop when Nav1.7 is blocked.
- **"Fires":** a spike reaches 500 µm from the pad within 6 ms of pulse onset. The `aim3-criteria-v1` window (2 ms after the pulse) is too short for axons this slow.

## Results
| | Sensory channels | Old cortical channels |
|---|---|---|
| Axon over the pad center, 1 µm up | 280 mV | 108 mV |
| 3 µm up | 317 mV | 118 mV |
| 10 µm up | 478 mV | 158 mV |

| Lowest setting where at least 10% of nearby axons fire | 200 | 400 | 600 | 800 | 1000 | none |
|---|---|---|---|---|---|---|
| Simulated cultures (of 189) | 1 | 94 | 44 | 13 | 3 | 34 |

"Nearby" means within 50 µm of the pad center.

## Predictions
**Primary (P1).** Evoked firing first appears at **400 or 600 mV**, and not at 200 mV. 73% of simulated cultures do this. The old cortical model would fire at 200 mV, so the 200 mV setting tells the two models apart.

**Secondary**
- **P2.** More evoked spikes at 1000 mV than at 400 mV (true in 85% of simulated cultures).
- **P3.** Evoked spikes arrive later on farther electrodes, at a speed of 0.1 to 0.5 m/s. That is 0.7 to 3.5 ms for 350 µm.
- **P4.** If the TTX wells are run, TTX removes at least 90% of evoked spikes.

## How the data will be scored
1. **Start of the window:** the first time after the pulse when the cell-free wells show no threshold crossings, set from the cell-free wells alone, separately for each setting. **End:** 20 ms after pulse onset. If the window opens after 10 ms, that setting is "not scorable".
2. **Responding electrode** (never the stimulating one): spikes on at least 8 of 40 pulses, and more than in equal windows before the pulses (one-sided exact test, p < 0.01 divided by the number of electrodes tested).
3. **Responding well:** at least one responding electrode. The first setting is the lowest one that responds.
4. **Wells that count:** cell wells with spontaneous spikes on at least one electrode during the baseline.
5. **P1 passes** if the median first setting over those wells is 400 or 600 mV. A well that never responds counts as above 1000 mV.
6. **P1 fails** if the median is 200, 800, 1000 or never. An unscorable 200 mV setting makes P1 "not tested", not a pass.
7. **P2** compares evoked spikes per pulse at 1000 and 400 mV using the later of the two start times. **P3** uses the slope of median first-spike time against distance, and needs at least three responding electrodes at different distances. **P4** compares the same wells before and after TTX.

If the lab sends electrode impedances before the recordings, the prediction may be rerun and tagged v2 before any recording is opened.

## Published results known before this was written
Neither was used to set a number in the model, but both were known, so this is not a prediction made with no hints.
- **Supports it:** RealDRG axons on a MaxOne chip, 400 µs per phase: no responses at 300 mV, first at 500 mV, leveling off near 800 mV (bioRxiv 2025.01.08.631429). The axons sat in narrow channels, so voltages are not directly comparable.
- **Goes against it:** Anatomic sensory neurons grown with astrocytes on the same Axion 48-well plate: 800 mV, 600 µs per phase did not change firing within ±0.5 s (Front Cell Neurosci 2023, 10.3389/fncel.2023.1094070). No response at any setting is a real possibility (18% of simulated cultures).

## Limits
- The kinetics were published without a temperature. 22 °C is assumed.
- Axon width (0.3, 0.5 and 1.0 µm), height (1 to 10 µm) and electrode electrical values are assumptions, not measurements of these cells.
- Straight single axons only: no cell body, branches or axon initial segment.
- The 240-culture run uses a 5 µs time step, which puts thresholds about 3 to 8% higher than 2.5 µs does.
- Very strong pulses block some axons right over the pad in the model. Real membranes may be damaged instead.
- The percentages describe the simulated cultures. They are not the odds of being right.
