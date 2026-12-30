# Why the retina prediction missed (Dec 30, 2026)

**Status: EXPLORATORY.** The recordings were already seen. No locked prediction, tag or verdict changes: P1 is still a FAIL. Claude wrote this note, so use it to learn from, not as text for the board, abstract or Research Plan.

## Short answer
- **Shape.** The real falloff seems to get steeper farther out, which a layer above the chip can do and a plain power curve can't. By the rules we set, that is a lean, not a proof: the data can't fully rule out 1/r². If it is a layer, retina is a sensible candidate because it conducts much worse than salt water.
- **Not proven to be tissue.** A grounded sheet or a plain exponential curve fits as well as the layer. With the published tissue value and our 0.2 mm, the layer is not better than 1/r².
- **Size is not explained.** Our formula is about 20 times too big at the nearest pads. Adding the 0.2 mm tissue layer makes it about 400 times too big. Every "error" of 1.2 to 1.3x in this note is for shape, after the size was matched at the nearest pads.
- Two earlier ideas are now unlikely as the main cause: amplifier saturation, and the choice of reference.

![Size and shape](../results/stats/mena_falloff/size_and_shape.png)

## What the recordings show (stimulating pad 404)
1. **Size grows in a straight line with current.** On the six nearest pads, R² is 0.999 between 0.28 and 1.01 µA.
2. **The falloff shape hardly changes with current.** From 0.43 to 2.9 µA, pads at 114 µm read 0.31 to 0.35 of the nearest six (model: 0.57). Pads at 225 µm read 0.07 to 0.11 (model: 0.29).
3. **This corrects our earlier clue that the slope steepens with current.** The old method took absolute values, so noise flattened the slope at low currents. A simulation with one fixed falloff plus the real noise gives slopes of about -0.4 to -0.8 at the lowest currents, as measured (-0.3 to -1.1). It does not reproduce all of the steepening at high current (about -1.7 to -2.2 simulated, -2.2 to -3.0 measured).
4. **The faster falloff is real.** The cleaner method still gives a power of about 1.85, against 1 for our model.
5. **Pads at the same distance differ by roughly 20 to 40%.** We had assumed 5%. The differences repeat between low and high currents (r = 0.86). Even the best smooth curve puts only about 35% of pads within 10%, so the 80% in-band rule was out of reach for any distance-only model.

## Ruling causes in or out
| Cause | Verdict | Why |
|---|---|---|
| Amplifier saturation, or any distortion that is the same on every channel | Unlikely as main cause | If it only bent a 1/r signal, the artifact would depend on current/distance alone. Falling as distance^-2 would then need growth as current^2. Measured growth: current^1.0 to 1.1 out to 161 µm. |
| Same filter on every channel (including electrode impedance) | Cannot change the falloff | It rescales every pad equally. |
| Reference, average reference, or a distant return | Not enough alone | It only adds about the same constant to every pad. 1/r plus a fitted constant is clearly worse (AIC 808 against 722 to 738) and gives the wrong sign on 13 clear far pads. The earlier R² of +0.23 for average referencing does not hold up as the explanation. |
| Tissue layer under salt water | Fits, physically expected | See below. |
| Grounded sheet close above the chip | Fits with a constant | Needs a sheet about 0.15 mm up. The lab's published setup has a platinum ring about 1 cm away. |
| Filters or impedances that differ from pad to pad | Not testable here | May explain the pad-to-pad scatter. |

## The corrected model
Method of images for a layer of thickness h under salt water, the formula Ness et al. (2015) use for brain slices on chips. Fitted on 0.28 to 1.01 µA only. "Error" is the typical x-fold size error on pads clearly above noise.

| Model | Shape numbers fitted | Error, held-out pads | Error, higher currents | Error, second file (pad 316) |
|---|---|---|---|---|
| Ours, scaled to the nearest six pads | 0 | 2.5x (not held out) | 3.1x | 2.7x |
| Power law | 1 | 1.19x | 1.31x | 1.64x |
| Tissue layer, fitted | 2 | 1.20x | 1.24x | 1.55x |
| Tissue layer, published 17 ohm m, 0.2 mm | 0 | 1.22x (not held out) | 1.30x | 1.71x |

- The fitted layer is 0.11 mm thick and about 8 times worse at conducting than salt water.
- 17 ohm m is a rat retina value (Goldstein et al. 2026, a preprint, read only as an abstract summary). Our salt water is 0.67 ohm m, so that is about 25 times worse.
- The 0.2 mm is our choice from the 0.1 to 0.3 mm range. At 0.1 mm the error is 1.8 to 1.9x on this pad; at 0.3 mm it is 1.5 to 1.6x.
- The higher currents are a weak test, because the shape does not change with current.
- The second file is the authors' composite from other stimulating pads. It fades more slowly far out, and the tissue fit is only fair there (R² 0.41).

## Tissue layer or 1/r²? (added Dec 30)
Rules were written first: `SEPARATION_TEST_RULES.md`. The far constant (mean of pads beyond 900 µm) was removed the same way from the data and every model.

| Test | Result |
|---|---|
| A. Local power against distance | The falloff steepens: power 1.7 to 1.8 between 60 and 160 µm, then 3.6 (95% interval 3.0 to 4.8) between 160 and 400 µm at high currents. At low currents the outermost ring is lost in noise, so it is left out of the count. By our rule, 1/r and the fitted 1/r^p are rejected. **1/r² is not:** it misses in two ring steps at high currents but only one at low currents. Neither layer version is rejected in both ranges. |
| B. Hold out whole stimulating pads | **Not testable.** Only pad 404 has its own recordings. The second file is the authors' blend from other pads. The earlier fit carried over to it only fairly (1.55x, against 1.64x for a power law). |
| C. Signed differences between pads | The fitted layer beats 1/r^p at both current ranges. It beats 1/r² at low currents but not clearly at high ones. The published-value layer does not beat 1/r² at either. |
| D. Thickness and conductivity map | **Not identified.** Thickness comes out near 0.135 to 0.15 mm, but conductivity runs into the edge of the map (0.01 S/m or lower). Fits that keep the far pads give about 0.05 S/m instead. Don't quote 0.2 mm, or any of these, as a measured retina thickness. |
| E. Direction and position | There is a real pattern the models miss (p < 0.001 at both ranges). Neighbouring pads miss in the same direction (correlation about 0.5), and pads on one axis read higher. Uneven tissue, uneven contact or nerve fibre direction could do this. We can't tell which. |

**Verdict: the data lean toward a layer-type curve, but by our own rules they can't separate it from 1/r².** The fitted layer beats 1/r and the fitted 1/r^p. Against 1/r² it wins clearly only at low currents, and test A doesn't reject 1/r² in both ranges. The AIC table below favours the layer strongly, but it wasn't part of the rule and it overstates its certainty.

**Even if it is a layer, that doesn't show the layer is tissue.** Extra checks, added after seeing the results:

| Model (lower AIC is better) | Low currents | High currents |
|---|---|---|
| 1/r | 778 | 822 |
| 1/r² | 440 | 465 |
| Tissue, published value, 0.2 mm | 412 | 395 |
| 1/r^p, fitted | 401 | 380 |
| Tissue layer, fitted | 341 | 276 |
| Grounded sheet, fitted | 329 | 266 |
| Exponential, fitted | 330 | 257 |

- The order is nearly the same if each model gets its own free constant on all 511 pads.
- Test C's wins over 1/r^p hold when whole blocks of neighbouring pads are resampled together.
- AIC treats pads as independent. They aren't (test E), so these gaps look bigger than they really are.
- In simulated recordings with independent pads, a true power law was never mistaken for a layer by an AIC gap of 6 or more (60 tries each).
- Everything beyond about 250 µm depends on removing the far constant, whose cause we don't know.

## Could the suggested public datasets test this?
Only descriptions and papers were read. No recordings were downloaded.

| Dataset | What it is | Useful here? |
|---|---|---|
| G-Node 10.12751/g-node.0blveb (Höfling and Zeck) | Mouse retina on a CMOS MEA 5000: 4,225 recording pads 16 µm apart over about 1 mm. Raw files, 36 GB, CC BY-NC-SA | **Best of the four, for falloff in retina only.** Right scale. Some stimuli used a 5 × 5 block of pads. The paper removes the artifact from the raw trace, so it should be in the raw files. No salt-water-only recording is mentioned. The stimulus is slow and smooth, so we need a new model with a square source. Return and saturation are not stated |
| ERAASR example (O'Shea and Shenoy) | Monkey cortex, 24 contacts 100 µm apart in a line. Stimulating electrode is a separate needle 0.75 to 1.5 mm away | No. It is deep in tissue with no chip surface or salt water layer, and starts beyond our range |
| OpenNeuro ds004080 | Electrodes on the brain surface, 74 patients | No. Hospital-size electrodes, far larger than our 0.06 to 0.6 mm range. The page doesn't give spacing |
| OpenNeuro ds004457 | Electrodes in the brain, 5 patients, 6 mA pulses | No, for the same reason |

None can test tissue against salt water. That still needs USC or a similar lab.

## What we still cannot explain
- **Size (the biggest open problem).** The nearest pads read 62 to 79 µV per µA. Our formula gives about 1,640 µV per µA during the pulse, 21 to 26 times more. With 0.2 mm of tissue at 17 ohm m it gives about 33,000, over 400 times more. We never noticed because the test compared shapes only. Likely reason: the recorded peak comes about 0.3 ms in, after the 0.15 ms pulse this lab describes in related papers. The amplifiers can also be disconnected during the pulse. The settings for this exact recording were not found.
- **A small constant signal** (about 2% of the nearest pads) on all pads out to 1.6 mm. It makes the measured curve level off past about 400 µm, where the tissue curve keeps dropping. The layer model alone does not produce it. A reference effect could.
- **Ranking.** Every model here falls steadily with distance, so none can beat plain distance on ranking.

## Correction to notes/STATS_JUDGE_FEEDBACK.md
It says the data were "not processed". `Art` is the plain mean of the 51 trials, but the trials had already had the lowest-current average subtracted: at the lowest current the trial mean is exactly 0 while single trials reach 162 µV. The paper describes this step. It does not cause the fast falloff.

## Blind test that would settle it
The deciding question is **tissue or no tissue**. Predicted size relative to 60 µm:

| Distance | Salt water only | 0.2 mm tissue, 17 ohm m |
|---|---|---|
| 120 µm | 0.50 | 0.39 |
| 180 µm | 0.33 | 0.20 |
| 300 µm | 0.20 | 0.065 |

- **USC MaxOne recordings** (not received): the best test, if they include a tissue slice and a chip with only saline. Ask for tissue type, thickness, reference, and whether amplifiers were connected during the pulse. A cell culture is too thin to act as this layer, so it should look like salt water only.
- **Kolber's cell-free wells** (not recorded): a no-tissue control. If the steep falloff shows up there too, the tissue idea is wrong. Pads are 350 µm apart, so the range differs from the table.
- Lock the numbers, the time sample and the pass rule before opening either. Judge on size error, use signed values and include a noise rule.

## Run
    python runs/mena_falloff_causes.py DIR results/stats/mena_falloff    (DIR holds Data.mat and Art0.mat; about 15 s)
    python runs/mena_falloff_figure.py results/stats/mena_falloff
    python runs/mena_slopes.py DIR results/stats/mena_falloff
    python runs/tissue_vs_power_tests.py results/stats/mena_falloff OUT.json low      (also: high, power)
    python runs/tissue_vs_power_robust.py results/stats/mena_falloff OUT.json low     (also: high)

The noise simulation (point 3), the pad-spread checks (point 5) and the current-power test: the first two are in runs/scratch_noise_and_spread_checks.py (working copy with hard-coded paths), the last is in the script above.

## Sources
- Mena et al. 2017: https://pmc.ncbi.nlm.nih.gov/articles/PMC5703587/
- Ness et al. 2015, slice on a chip: https://pmc.ncbi.nlm.nih.gov/articles/PMC4626530/
- Same lab's pulse, filter and ground: https://www.biorxiv.org/content/10.1101/275958v3.full
- Amplifier disconnect: https://www.beggslab.com/uploads/1/0/1/7/101719922/18hottowyetal2010.pdf
- Rat retina resistivity: https://doi.org/10.64898/2026.10.13.756866
- CMOS MEA paper: https://link.springer.com/10.1038/s41598-020-61899-y and data page https://doi.gin.g-node.org/10.12751/g-node.0blveb
- ERAASR: https://pmc.ncbi.nlm.nih.gov/articles/PMC5833982
- OpenNeuro: https://openneuro.org/datasets/ds004080 and https://openneuro.org/datasets/ds004457 (README files read on GitHub)
