# How big is the point-source error, and does it hold across neurons? (Dec 30, 2026)

Simulation only, exploratory, nothing measured. READ SECTION 10 before quoting the headline: a fuller membrane model raises it. Code: runs/aim3_ratio/. Results: results/runs/aim3_ratio/.
"Ratio" = threshold with the real pad / threshold with the point formula, same current.

## 1. The 5x number
| Version of the main neuron, axon centered over the pad, 1 um up | Ratio |
|---|---|
| Dec 11 headline (solver grid, 8 cells per half pad) | 5.0 |
| Solver grid 4 / 8 / 16 / 28 cells per half pad | 5.29 / 5.01 / 4.88 / 4.83 |
| Independent boundary-element pad, 28 and 48 cells a side | 4.75 / 4.75 |
| Same, with the electrode coating (capacitive layer) spread over the pad | 3.9 |
| Same, uniform current over the pad | 3.8 |
The old code reproduces exactly (104.7 and 21.0 mV). The 5.0 had the axon grid refined but not the field grid.
The refined metal pad fires the axon at about 100 mV, not 105.
The coating result assumes one capacitance spread evenly (300 kOhm at 1 kHz). A metal pad pushes most current out at its edges;
the coating makes the current more even within about 20 us.

## 2. Across 400 neurons (metal pad)
Ranges, all varied together: diameter 0.2 to 1.5 um; axial resistivity 70 to 290 ohm cm; capacitance 0.5 to 1.3 uF/cm2;
axon sodium 4000 to 16000 (model units, half to double ours); initial segment 1.5 to 10 times the axon's sodium;
segment start 0 to 30 um; length 10 to 50 um. The gap under the axon stays 0.5 um, so thin axons sit closer.
| Sideways distance | Middle neuron | Middle 95% | All |
|---|---|---|---|
| 0 um | 6.3 | 3.8 to 10.7 | 3.2 to 14.4 |
| 2 um | 2.20 | 1.9 to 2.6 | 1.8 to 3.1 |
| 5 um | 0.77 | 0.74 to 0.84 | 0.74 to 0.85 |
| 10 um | 0.82 | 0.79 to 0.85 | 0.78 to 0.86 |
Diameter does almost all of it (rank correlation -0.94), partly because thin axons sit closer. Holding the axon center at 1 um,
0.2 to 1.5 um diameter gives 6.1 to 4.5. Real pad thresholds: 71 to 191 mV.
For the main neuron the error crosses 1 at about 4 um sideways, which is still over the pad (half width 6 um that way).
Percentages describe these ranges, not real cells: the ranges are ours, and equal weight inside them is an assumption.
Differences from aim3-criteria-v1: 4 ms window after the pulse so slow thin axons count, 2 us time step (changes the ratio by 2%).

Range sources: diameter, hippocampal CA3-CA1 axons 0.11 to 0.30 um (PMC6792846), cortical 0.08 to 0.4 um (quoted in bioRxiv 2023.02.28.530461),
initial segments 1 to 1.5 um (eLife 53432). Resistivity, 70 to 100 (Stuart and Spruston 1998), human 203 to 293 (Eyal 2016).
Capacitance, 0.9 (Gentet 2000), 0.5 human (Eyal 2016), up to 1.5 (Stuart and Spruston 1998). Sodium, initial segment about 2500 pS/um2 (Kole 2008),
hot spot to far axon about 4 to 1 (Schmidt-Hieber and Bischofberger 2010); much larger contrasts are also used in models (eLife 53432).
Segment position, start 1.5 to 20 um (Hamada 2016), up to 17 um shift (Grubb and Burrone 2010). Our model's sodium units are not patch densities,
so the sodium range is a spread around the model value and not a measured range.

## 3. The formula
On the axis above a disk of radius a, height z, insulating plane, far return:
- curvature (activating function) ratio: even current (1+a2/z2)^(3/2); metal disk (1+a2/z2)^2. Both check out by hand.
- at 1 um over our pad the metal version predicts about 1180x. The neuron gives about 5x. Curvature is the wrong quantity.
- why: along a passive axon, the push after a constant pulse of length T is (field voltage averaged over a stretch of axon) minus (field voltage).
  Current spreads tens of um along the axon in 0.2 ms, far wider than the pad, so the voltage itself sets the push.
- voltage ratio: metal disk (a/z)/arctan(a/z); even current a2 / (2z(sqrt(a2+z2)-z)). No fitted numbers.
| Test of (a/z)/arctan(a/z), centered | Typical miss | Worst miss |
|---|---|---|
| bare axon, pads 2 and 5.8 um radius, simple pulse | 2% | 16% |
| same, chip pulse | 4% | 14% |
| myelinated fiber, node over the pad, pads 5.8 and 25 um radius | 0.5% | 2.4% |
| the 400 neurons, over the center (pad's own voltage in place of the disk) | 17% too low | 37% (95th percentile) |
It fails for wide pads: at 15 and 50 um radius it is up to 50% too low for the simple pulse and 79% too low for the chip pulse, because the
field is then wider than the spreading distance. A passive-axon correction overshoots (median 73% too high on 100 of the neurons), so it is not used.

## 4. Myelinated fiber (McIntyre, Richardson and Grill 2002, ModelDB 3810, 5.7 um fiber)
Check: a 10 um fiber conducts at 51 m/s. Node over the MaxOne pad, 3.35 um up: ratio 1.66. Pad halfway between nodes: 1.00.
Flat disk with a deep brain stimulation contact's radius (635 um): 7.8x at 100 um, 2.8x at 300 um, 1.29x at 1 mm.
Zhang and Grill 2010 found median threshold errors of -5.7% to 0.7% (cathodic) for axons 0.7 to 3 mm from the center of a real, cylindrical contact,
and +64.8% for parallel axons by a longer contact. Ours is a flat disk, not their lead, so this agrees in direction (far = small, large contact = big)
and is not a replication.

## 5. Epilepsy sodium channel changes (SCN8A, Nav1.6)
Measured shifts put into half the axon's sodium channels: T767I (activation -10.8 mV; PMC4124819), R1872L, R1872Q, R1617Q (Wagnon 2016, PMC4748308).
Threshold over the pad: typical 100, R1617Q 90, R1872L 87, R1872Q 69 mV. Ratio stays 4.6 to 4.75. T767I made the model axon fire on its own
(the paper saw spontaneous firing in 6 of 15 cells). Not included: persistent current, inactivation slope, different current size (except a T767I check).
This is one channel property in one model axon. It is not a model of epilepsy, a patient or a treatment.

## 6. Other papers
- Grubb and Burrone 2010: sliding the initial segment 17 um away with the pad fixed changes the threshold from 112 to 137 mV (pad 10 um from the cell end),
  not at all at 26 um, and 116 to 98 mV at 60 um. The ratio moves by at most 12%.
- Bakkum 2013: their page gives no speeds in m/s, only relative differences (3.7-fold within a neuron). Our axons run 0.38 to 1.05 m/s for 0.2 to 1.5 um;
  published cortical range 0.1 to 2 m/s, average 0.46 (bioRxiv 2023.02.28.530461). Their electrodes saturated within about 100 um at 400 to 800 mV.
  We predict 10 to 41 mV there, but they don't state the input limit, so this is not a test yet.
- Tsai 2017: thresholds are for 2 x 2 groups of 14 um pads with no axon distances, so the rule can't be tested on it.

## 7. What is new (see section 9 for an update)
Not new: the disk and point voltages, the activating function (Rattay), "the axon mirrors the outside voltage" (Joucla and Yvert 2009), and that
point sources fail close to big electrodes (Zhang and Grill 2010 among others). We did not find the ratio (a/z)/arctan(a/z) written as a threshold
rule, or this test across neurons on a chip pad, in about 8 searches. That is not proof nobody did it. Several papers could only be read in part.

## 8. Membrane filter against the voltage rule (added Dec 30)
Filter: the same axon with its channels replaced by the leak alone. Predicted ratio = largest passive push from the point formula / largest from the disk,
over all positions and times. No fitted number. This is the exact passive response, so it includes the smoothing length
sqrt(2) lambda sqrt(1 - (T/tau)/(e^(T/tau) - 1)).
Test: 108 cases, metal disks 2, 5.8, 15 and 50 um radius, axons 0.2 and 1 um thick, heights 1 to 20 um, single negative current pulses 0.05, 0.2 and 1 ms.
| | Voltage rule, typical / worst miss | Filter, typical / worst miss |
|---|---|---|
| All 108 | 7% / 81% | 11% / 64% |
| Small pads (60) | 2% / 29% | 4% / 36% |
| Wide pads (48) | 23% / 81% | 24% / 64% |
| Wide pads, 0.2 um axon, 0.05 ms | 48% / 81% | 30% / 64% |
- The filter follows pulse width and axon thickness, which the voltage rule cannot (log correlation with the simulation 0.997 against 0.93).
- The filter was at or above the simulated error in all 108 cases (within 3%). For wide pads the true value sat between the voltage rule and the filter
  in 88% of cases. The filter as an upper limit is an observation from these cases, not a proof.
- Likely reason it overshoots (not tested): a spike needs a stretch of axon pushed, not one spot, and the point formula's push is very narrow.
Figure: figs/R4_filter.png. Code: runs/aim3_ratio/filter_test.py and filter_summary.py.

## 9. Two closer papers, and an update to "what is new"
**Werginz, Raghuram and Fried 2020** (J Neural Eng 17:045015, link confirmed, read except the end). They already compared a point source with 20 and
100 um wide disks (same arcsin disk formula as ours) on traced retinal ganglion cells, electrode 30 um above the cell body plane. The 20 um disk matched the point source
because "the distance to targeted neurons was larger than the size of the disk"; the 100 um disk did not. They explain it with the activating function.
So comparing point and disk electrodes on neurons, and "it fails when the pad is large compared with the distance", are THEIRS, not new.
Our voltage rule gives 1.04x and 1.62x for those two sizes at 30 um, the same direction. They give no rule for the ratio, no axon a few um above the pad,
and no diameter sweep that we could find.
**Wang, Aberra, Grill and Peterchev 2018** (J Neural Eng, 10.1088/1741-2552/aa8b7c; PMC5831264). The PMC6282940 link is a different paper (Ye and Ng, myelin).
We could only read a university summary and a later review (arXiv 2612.39977), not the paper. They stimulated axons with point and disk electrodes
30 um to 3 cm away, and found that the sideways push across an axon has a limited effect on thresholds, mostly for short pulses.
Their distances are farther than ours. Whether they report a disk to point ratio is NOT checked.

**A limit this exposes.** The cable used above leaves out the push across the axon's width. Section 10 tests it, and it matters.

**What we can still say we did not find published:** the ratio (a/z)/arctan(a/z) tested as a threshold rule, the test across 400 neurons on a chip pad a few um away,
and the filter as an upper limit. Say "we did not find it", and read Wang 2018 in full before saying even that to a judge.

## 10. The push across the axon (added Dec 30)
Each point of the membrane around the axon gets its own voltage and its own channels, and the cable feels their average current. Same idea as the
modified cable equation of Wang and others 2018, but the 2018 J Neural Eng paper would not load. We wrote it from the standard result for a thin insulating cylinder
(sideways field doubled, voltage change 2 x field x radius), which a later review also gives (arXiv 2612.39977, eq. 10).
"Uniform" uses one sideways field across the axon. "Full" follows the real field around the whole axon, which matters this close.
Main neuron, centered, 1 um up, 1 um thick:
| | No sideways push | Uniform | Full |
|---|---|---|---|
| Real pad with coating, threshold | 86 mV | 79 mV | 78 mV |
| Metal pad, threshold | 99.7 mV | 93.4 mV | 92.4 mV |
| Point formula, threshold (metal pad's current) | 21.0 mV | 14.1 mV | 12.4 mV |
| Ratio with coating | 3.9 | 5.3 | 6.1 |
| Ratio, metal pad | 4.7 | 6.6 | 7.5 |
| Ratio, even current | 3.8 | 5.1 | 5.8 |
The real pad moves by 7 to 9%. The point formula moves by about 41%, because its field near its center is unrealistically steep (about 150 mV across the axon, against 20 mV).
So the point formula looks worse, not better.
Metal pad elsewhere, no push then full: 2 um up 2.8, 3.4; 5 um up 1.57, 1.65; 2 um sideways 2.1, 2.5; 5 um sideways 0.81, 0.80; 10 um sideways 0.83, 0.82.
Thickness, metal pad: 0.2 um 9.5, 10.5; 0.5 um 6.6, 8.7; 1.5 um 3.8, 6.7. No initial segment: 4.3, 5.2.
Checks: with the push switched off it gives the earlier numbers; 8, 16 and 32 points around the axon agree; half the time step changes 7.5 to 7.7.
Consequences:
- 3.8x is the lowest value from any version of the main neuron. "At least about 4 times, centered over the pad" covers every version; the fuller model says about 6 to 7.5.
- The voltage rule and the filter (sections 3 and 8) were tested against the simpler cable. At 1 um up the rule gives 4.1 for the metal pad where the full version gives 7.5,
  so it is a rule for the cable model, good from about 5 um up. The 400 neurons were also run without the sideways push.
- The epilepsy and myelinated runs were not repeated with it.
Limits: the chip surface's reflection of the disturbance around the axon is left out, the point formula case is far from anything physical, and nothing is measured.
Code: runs/aim3_ratio/transverse.py.
