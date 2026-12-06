# Board text: copy and paste

For each box: click in the template box, delete the placeholder text (or the sample picture), then paste.

## Title bar (black)
Replace the placeholder text with:

```
Analytically Verified Finite-Volume Modeling of Stimulation Fields and Axonal Activation in High-Density Microelectrode Arrays, with Implications for Quantum Sensing
```

## Column 1 → Problem / Question
Replace the placeholder text with:

```
When a chip electrode stimulates neurons, a huge stimulus artifact hides the neurons' responses. Textbooks predict it with a point-source formula, φ = I/(2πσr).
How accurate is that formula on a 26,400-electrode chip? Can a full 3D model do better at predicting the artifact, which axons fire, and the magnetic field a quantum sensor would see?
```

## Column 1 → Hypothesis
Replace the placeholder text with:

```
• H1: Our 3D model beats the point source, most over the pad and far away; with a top-plate return the voltage decays with length 2h/π.
• H2: Subtracting the physics-predicted artifact recovers spikes sooner, with fewer calibration pulses.
• H3: Both models pick the same axons, but the point source gets the firing dose wrong.
• H4: The magnetic artifact is relatively smaller than the electric one (favouring quantum NV sensors).
```

## Column 1 → Materials & Methods
Replace the placeholder text with:

```
• Python 3D finite-volume solver (multigrid, up to 5.6 million cells)
• MaxOne chip: 26,400 electrodes, 17.5 µm pitch, real pad size, 3 return paths
• Hodgkin–Huxley-type mammalian axon at 37 °C (Mainen–Sejnowski)
• Checked against exact solutions; 67 automated tests
• Predictions git-tagged before any data was seen
• Tested on published recordings (Mena et al.)
• Biot–Savart magnetic model for NV-diamond sensors
```

## Column 1 → Background Research
Replace the placeholder text with:

```
• HD-MEAs stimulate and record on one chip (Ballini 2014; Ronchi 2019).
• The artifact is usually blanked or learned from many pulses (SALPA, Wagenaar 2002).
• The activating function (Rattay 1986) is the standard shortcut for predicting firing.
• NV-diamond sensors can measure neural magnetic fields (Barry et al. 2016, PNAS).
```

## Column 2 → Data
Delete the sample, insert picture: **T1_results_summary_table.png**

## Column 2 → Photos
Delete the sample, insert picture: **D1_array_and_artifact_schematic.png**

## Column 2 → Observations
Replace the placeholder text with:

```
• The point source is within ~1% of our model near the pad, then off by up to 33% far away.
• Over the pad, the point source says an axon fires at about ¼ of the real dose (~4.1×).
• Every fluid height collapses onto one curve (spread 0.28%).
• The stimulus magnetic field (93 nT) is ~4,500× an axon's field (21 pT).
• On real recordings, the artifact fell off much faster than predicted.
```

## Column 3 → Photos
Delete the sample, insert picture: **B7_model_geometry_mesh.png**

## Column 3 → Charts
Delete the sample, insert picture: **C1_aim2_artifact_removal_F1.png (delete the empty blue table first)**

## Column 3 → Graphs
Delete the sample, insert picture: **B3_threshold_4x.png (delete the sample bar chart first)**

## Column 4 → Data Analysis / Statistics
Replace the placeholder text with:

```
• Solver vs exact solutions: errors 0.2–0.9%; grid uncertainty 1.3–1.8%
• Point-source error: <1% at 1–5 pitches, 33% at 100 pitches
• Dose ratio over the pad converged: 3.71 → 4.11 → 4.09
• Spike detection F1 at SNR 25: physics 0.90 vs SALPA 0.33
• Activating-function shortcut: only 8 of 79 within ±20%
• Real data (pre-registered): failed on magnitude (3.9% in band) but rank order partly right (correlation up to 0.88)
```

## Column 4 → Conclusion
Replace the placeholder text with:

```
• The point-source formula works near the electrode but fails far away and over the pad.
• H1–H3 are supported in simulation. H4 is not: magnetic fields don't cancel (Ampère's law).
• Our pre-registered test on real recordings failed: real artifacts fall off faster than conduction alone predicts, and we report that honestly.
```

## Column 4 → Applications
Replace the placeholder text with:

```
• Better stimulation settings for retinal implants and closed-loop brain stimulators
• Fewer calibration pulses needed to remove artifacts
• Avoiding dose mistakes when choosing stimulation strength
• Design rules for future quantum (NV) neural sensors
```

## Column 4 → Future Research
Replace the placeholder text with:

```
• Saline tank (phantom) experiments to test the model directly
• Find why real artifacts fall off faster (referencing, amplifier recovery)
• NV sensing: the direction trick cuts the artifact ratio from ~1,100 to ~3.4, but needs ~215,000 stimuli with today's sensors
```

## Extra slide
Title: Extra Slide: More results. Insert 6 pictures in 2 rows of 3: B1_voltage_vs_distance.png, C2_mena_predicted_vs_measured.png, S1_github_tags.png (row 1); C3_magnetic_vs_electric_artifact.png, C4_nv_feasibility.png, S2_code_nv_uses.png (row 2). Or just paste BOARD_extra_slide.png as one full-slide picture.

## Extra slide → Caption under the GitHub tags screenshot
```
Pre-registered: each prediction was tagged on GitHub BEFORE we compared it with data (provisional-prediction-v1 Nov 10; aim3-criteria-v1 Dec 2; mena-prediction-v1 and v1.1 Dec 5).
```

## Extra slide → Caption under the code screenshot
```
Our code (Python): the NV-sensor math in src/nv_uses.py, one module of the solver we wrote and tested.
```

## Extra slide → Sources line (bottom of extra slide)
```
Sources: all simulations are ours. Recordings: Mena et al., gomena/spike_separation_artifacts (MIT licence). Magnetic benchmark: Barry et al. 2016, PNAS. AI assistance (Claude) was used for coding under our direction.
```
