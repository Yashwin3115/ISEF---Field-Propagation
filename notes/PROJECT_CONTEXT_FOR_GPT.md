# Project context briefing (for an AI assistant helping Brayden)

Paste this whole file into a new chat. It is self-contained: it describes the
project, what has been computed, every key number, what passed and failed, and
what is still to do. Status as of 2026-12-05. The numbers come from the
project's repository (field-propagation) and its validation log.

---

## 0. How to use this (instructions for the assistant)

- You are helping **Brayden Wang**, co-author with **Srinivas Yashwin
  Surisetty**, on an ISEF project. Help with understanding, presenting,
  writing, judging questions and poster/board text.
- **Do not invent numbers.** Every number you quote must come from this
  briefing. If something is not here, say it is not in the briefing.
- **Keep the honesty rules.** The project pre-registers predictions (saved
  with a git tag before the data is seen) and reports failures as clearly as
  successes. Never reword a FAIL as a pass, and never present a simulated
  result as a measured one.
- Labels used below:
  - **SIMULATED**: computed only.
  - **ASSUMED**: an input that has not been measured yet.
  - **PRE-REGISTERED**: tagged before the data.
  - **MEASURED / PUBLISHED DATA**: someone else's recordings.
- **AI-assistance disclosure.** Much of the code and analysis was written with
  an AI coding assistant (Claude) under the students' direction. The students
  chose the questions, the hypotheses and the pre-registration rules, and they
  checked and tagged the results. ISEF requires this to be disclosed; keep it
  disclosed.

---

## 1. Project identity

**Title:** Breakdown of the Point-Source Approximation for Electric and
Magnetic Stimulation Fields in High-Density Microelectrode Arrays Revealed by
Analytically Verified Finite-Volume Modeling, with Implications for Quantum
Sensing of Neural Activity

**People:**
- Students: Srinivas Yashwin Surisetty and Brayden Wang.
- Teacher supervisor: Mr. Scott Johnson.
- Sponsor: Mr. Will Cozart.
- Outside mentor: Dr. Lyle Muller (UT Dallas). He was contacted; some
  replies were late, so a school phantom was used instead of a lab.

**The problem.** High-density microelectrode arrays (HD-MEAs) can stimulate
and record nerve cells on the same chip. The MaxWell MaxOne has 26,400
electrodes at a 17.5 µm pitch. A stimulation pulse creates a huge **stimulus
artifact** on nearby recording electrodes, which hides the cells' responses
in the first milliseconds.

Today the artifact is either thrown away (blanking) or learned from many
calibration pulses. Textbook calculations treat the electrode as a **point
source**, φ = I/(2πσr). The project asks:
- When does that formula break down?
- Can a physics model of the real geometry predict the artifact well enough
  to remove it, to predict which axons fire, and to predict the pulse's
  **magnetic** field for quantum (NV-diamond) sensors?

**Why it matters.** Closed-loop devices such as retinal implants and
responsive brain stimulators must tell which cells responded to each pulse.
A physics-predicted artifact could mean fewer calibration pulses and safer
stimulation settings.

---

## 2. Research question and hypotheses (from the research plan)

**Research question:** How accurately does the 3D model predict the voltage
created by an electrode pulse, compared with the point-source formula? Can
that prediction be used to:
1. remove the artifact;
2. predict which nearby axons fire;
3. predict whether the pulse's magnetic field interferes less with quantum
   magnetic sensors than its voltage does with electrodes?

- **H1 (voltage).** The full model (real pad size, insulating chip,
  electrode–fluid interface, return electrode) predicts voltages better than
  the point source.
  - The biggest gains are expected directly over the electrode and far away,
    where the return path matters.
  - With a flat return plate above fluid of height h, the voltage changes
    from 1/r near the electrode to exponential decay far away, with decay
    length **2h/π**. Curves for all h then collapse onto one when distance
    is divided by h.
- **H2 (artifact removal).** Subtracting the physics-predicted artifact
  recovers spikes sooner and with fewer calibration pulses than blanking
  1 ms or learning the artifact from recordings.
- **H3 (which axons fire).** With the activating function (the second
  spatial derivative of the voltage along the axon) as the mechanism:
  - The full model and the point source pick the **same** axons but need
    **different** pulse strengths, because the point source overestimates
    the voltage right over the pad.
  - The activating-function shortcut, which ignores membrane charging, works
    only in a limited range. The project maps where it fails.
- **H4 (magnetic signature).** The fields of the fluid current, feed wire and
  return path partly cancel. So, relative to an axon's own signal, the
  artifact would be **smaller** sensed magnetically than recorded
  electrically.

**Commitment from the plan:** every prediction is time-stamped (git-tagged)
before the data it predicts is seen; a wrong hypothesis is reported as
clearly as a right one.

---

## 3. Methods (what was built)

### 3.1 Solver

- 3D finite-volume solver of ∇·(σ∇φ) = 0 (quasi-static conduction).
- Nonuniform grids with algebraic multigrid (Ruge–Stüben) plus conjugate
  gradient; up to ~5.6 million unknowns.
- Electrode types: voltage-mode pads, current-mode pads, floating pads, and
  return contacts.
- The insulating chip surface is the floor.
- Anisotropic conductivity is supported.

### 3.2 Verification against exact solutions (all PASS)

| Check | Result |
|---|---|
| 1D, 2D and 3D manufactured solutions | Machine precision |
| Disk on an insulating plane, potential on axis | 0.20% |
| Spreading resistance (4σa) | −0.17% |
| Current conservation | Exact |
| Far field = I/(2πσr) | 0.995–1.000 |
| Reciprocity (drive A read B = drive B read A) | Difference 1.5e-8 |
| Full array vs exact image/Bessel series (top-plate return), 22,459 electrodes | Max 0.79% |
| Anisotropic point source | Second order; 0.06% on the finest grid |
| Grid convergence (pad, 3 grids) | First order (the pad edge is singular); GCI 1.3–1.8% |

On the grid convergence: results are reported as Richardson-extrapolated
values with a GCI.

### 3.3 MaxOne model

- 26,400 electrodes, 17.5 µm pitch, array 3.85 × 2.10 mm.
- Pads:
  - Datasheet: 8.75 × 12 µm.
  - Published, now the default for new runs: 5.4 × 9.3 µm (Ballini 2014,
    IEEE JSSC).
  - DualMode chip: 3 × 7.5 µm (Shadmani 2019).
- σ = 1.5 S/m; 3.5 mm of fluid in a 19 mm well.
- Return paths compared: top plate, well wall, periphery ring.
- Electrode–fluid interface: series R plus capacitance (and a constant-phase
  element), with a biphasic pulse.

### 3.4 Neuron model

- Mammalian 37 °C Mainen–Sejnowski channels (ModelDB 2488); 1 µm axon,
  1 µm compartments.
- The classic squid Hodgkin–Huxley model was tested and rejected: its
  kinetics are too slow and it heat-blocks above ~28 °C.
- Checks:
  - Squid axon speed 18.7 m/s (HH 1952: 18.8).
  - Passive cable vs exact 0.065%.
- Activation criterion, pre-registered (tag aim3-criteria-v1): a propagated
  spike crossing 0 mV at ≥ 500 µm from the pad within 2.0 ms of the pulse
  end.

### 3.5 Phantom (tank) experiments, designed but NOT yet measured

- Tank of saline (9 g/L and 4.5 g/L) plus one artificial-CSF session.
- Disk electrode, return wire, reference wire.
- Analog Discovery 3 with a ×100 preamp.
- Agar-block (two-layer) experiment.
- Top-mesh return at 20 and 40 mm fills (the 2h/π test).
- EIS fitting, a resistor-network calibration, a three-tip second-difference
  probe, an inverse test, and a two-probe mismatch test.
- Pass criteria were written and amended **before** any measurement.
- Rule: on the day, the measured inputs are fed back in, the prediction is
  re-run and tagged (phantom-prediction-v1 / v1.1) **before** the first
  reading.

### 3.6 Quasi-static check

ωε/σ at 100 kHz = 2.9e-4, and the skin depth is ≥ 1.28 m. The conduction
(Poisson) model is therefore valid.

---

## 4. Results by hypothesis

### H1: point source vs full model (SIMULATED, MaxOne)

**Median error of the point source vs the full model** (centre pad; 1 pitch
= 17.5 µm):

| Distance | Top plate | Well wall | Periphery ring |
|---|---|---|---|
| 1–2 pitches | −0.5% | −1.2% | −0.9% |
| 5–10 pitches | +2.9% | −0.9% | +0.5% |
| 20–50 pitches | +15.1% | −4.7% | +3.4% |
| 50–100 pitches | +32.7% | −8.1% | +12.4% |
| 100–250 pitches | +55.4% | −10.7% | +34.4% |

- **Finding:** the point source is within ~1% out to 5 pitches (~90 µm) for
  every return. Beyond ~10 pitches its error depends on the return path and
  grows to tens of percent. Near the array edge with a periphery return it is
  off by 3–11% even at 1–5 pitches.
- Near the pad the prediction does not depend on the unknown return path; far
  away the return path dominates it (return spread 0.5% at 1 pitch, 52% at
  100 pitches).

**Directly over the pad, for axons:** the point source badly overstates the
drive. Converged threshold dose ratio (full / point) = **≈ 4.1×**
(dx-refinement 3.71 → 4.11 → 4.09).
- An earlier 3.7× figure was not converged: the point-source threshold
  depends on compartment length.

**2h/π law (top-plate return, SIMULATED):**
- Solver vs the exact layer series: within 0.58% (h = 1–3.5 mm) and 2.3%
  (5 mm).
- Tail fit over r/h 1.5–3:
  - h = 1 mm: 0.879 × 2h/π.
  - h = 2 mm: 0.849 × 2h/π.
  - This matches the exact series in the same window (ratio 1.0008, 1.0003).
    The ~0.88 factor is expected from the K0 r^(−1/2) term, not an error.
- Collapse of φσr vs r/h across 4 heights: median spread 0.28%, max 2.1%.
- **H1's 2h/π claim is supported in simulation.** The phantom test of it
  (20 vs 40 mm fills) is not yet done.

**Other H1-related findings (SIMULATED):**
- Floating neighbour pads: ±4% on the 8 nearest pads; < 0.1% beyond the
  first ring.
- Anisotropy 9:1:1: artifact ×1.79 → ×2.85 along the fast axis
  (verification only).
- Smaller published pad: R_sol 26.9 → 40.8 kΩ; peak artifact −34%.
- Stimulator output resistance 0–100 kΩ: neighbour artifact 224 → 47 mV.
  Saturated fraction of the array at ±3 mV: 40–65% (ideal source) →
  2.5–2.9% (100 kΩ).
- Saturation map, 500 mV, ideal source: at ±1 mV, 100% of electrodes
  saturate; ±3 mV 40–65%; ±10 mV 5–6%; ±30 mV 0.6%. **The amplifier input
  range decides how much of the array is usable.**
- Phantom insight: in the tank, at 20 mm, 81% of the reading is the return
  wire's own spreading resistance. The return must be modelled, or a separate
  reference wire used.

**Status of H1:**
- Supported in simulation, against exact solutions.
- Not yet tested against our own measurements (phantom pending).
- Partly tested against published data (Mena, below), where it **failed**.

### H2: artifact removal (SIMULATED, synthetic recordings)

Calibration-budget study, 8 arms plus a hybrid arm. Score: recall of evoked
spikes < 1 ms at ≤ 2 false detections per electrode per second, ±3 mV range,
300 Hz high-pass.

**By variability level:**

| Method | none | low | medium | high |
|---|---|---|---|---|
| Physics per-pulse | 0.96 | 0.96 | 0.95 | 0.91 |
| Physics fixed (20 calibration pulses) | 0.96 | 0.93 | 0.80 | 0.71 |
| Low-rank learned, fixed | 0.84–0.91 | 0.81–0.88 | 0.79 | 0.70–0.73 |
| SALPA (original code) | 0.86 | 0.84 | 0.83 | 0.73 |
| Blanking 1 ms | 0.13 | 0.13 | 0.12 | 0.11 |

- **Per-channel average:** 0.44 → 0.31. It gets worse with more pulses
  because it absorbs the time-locked spikes.
- **Earliest recovery:** physics 0.25 ms; learned methods 1–2 ms.
- **Physics advantage, fixed vs fixed:** +0.05–0.12 at no variability. At
  medium/high variability it shrinks to ~0 but never goes below 0.
- **Hybrid** (physics + learned low-rank correction): it always chose rank 0,
  i.e. pure physics. Production S1 at SNR 25: F1 physics 0.90, hybrid 0.90,
  low-rank 0.87, blanking 0.76, per-channel 0.65, no correction 0.34,
  SALPA 0.33.
- **Stress test** (12 wrong templates): periphery-ring templates fail (0.84).
  Failures are attributed to the spatial pattern, and the method correctly
  names the true return.
- **Limitation:** all synthetic. On real published data the physics spatial
  pattern did **not** fit (Mena v1.1, below).

### H3: which axons fire (SIMULATED)

**Thresholds** (mV, 1 µm axon, 300 kΩ interface):

| Axon height | Offset 0 | 10 µm | 20 µm | 30 µm |
|---|---|---|---|---|
| 1 µm above | 126 | 325 | 1052 | 2188 |
| 15 µm above | 768 | 968 | 1611 | 2730 |

- At 500 mV only axons within ~10 µm of the pad fire. Threshold grows as
  ~distance^1.7–1.8.
- **Same axons, different dose:**
  - Firing maps, full vs point field: Jaccard 0.87–1.00, centroid shift
    ≤ 1.1 µm.
  - Threshold directly over the pad: full model ≈ 4.1× the point source
    (converged).
  - From 5 µm outward the two agree within ~20%.
  - **H3's "same axons, different strengths" is supported (simulated).**
- **The activating-function shortcut fails broadly:**
  - Variant (a), one calibration point: 8/79 points within ±20% (ratio
    0.80–8.90).
  - Variant (b), per-pulse-width calibration: 4/76.
  - The peak AF ratio at 1 µm (point/solved 40.5) overstates the dose error
    by ~10×. Membrane charging and spatial integration bring it down to 4.1×.
- **Strength–duration:**
  - Over the pad: rheobase 1.12 µA, chronaxie 90.7 µs.
  - At 10 µm: 114.6 µs; at 20 µm: 176.6 µs.
  - This sits within Ranck 1975's 50–100 µs range for myelinated CNS axons.
    It is a plausibility check only, because our axon is unmyelinated.
- **Numerics:** BDF = Radau to 0.000% (122.939 mV); dt→0 limit −0.05%;
  production dt +1.3%.
- **Initial segment:** pad under it 106 mV vs 125 mV under the shaft
  (consistent with Ronchi et al. 2019).

**Step 9 vs published data (Mena):** see section 5. The result was
inconclusive / FAIL by the pre-registered rule.

### H4: magnetic signature and quantum (NV-diamond) sensing (SIMULATED)

**Item 16, assumed vertical feed wire:**

> **Dec 26, 2026 correction:** some numbers below are out of date (axon field about 15 pT at 10 um, not 21 to 22; the 215,000 stimuli and the 3.4x vs 1,121x comparison do not hold). This covers all the magnetic / NV numbers from here on. The original numbers are kept here as a record. Corrected numbers: `notes/QUANTUM_RECHECK.md`.

| Signal | Value |
|---|---|
| Stimulus at threshold 126 mV | 9.33 µA |
| B_stim at 20 µm | 93.5 nT (Ampère gives 93.3) |
| B_axon at 10 µm depth | 20.7 pT |
| B_axon at 30 µm depth | 4.7 pT |

- Stimulus/axon ratio: electric 1084, magnetic 4521.
- **H4 is NOT supported.** The magnetic artifact is relatively **larger**
  than the electric one.

**Why (a theorem we found):**
- Below an insulating chip with a vertical feed, the field is simply
  B = μ0I/(2πρ) (Ampère).
- Volume currents in the fluid produce no Bz outside, and the return position
  is invisible.
- So the cancellation H4 assumed does not happen.
- This was also confirmed as a negative result for the "NV camera can locate
  the return" idea: the return-dependent part is < 0.5%.

**Aim 4 extension: NV feasibility study** (SIMULATED; notes/NV_METHODS.md).
Defaults: point sensor, 10 µm axon at 1 µm, tangential geometry,
η = 15 pT/√Hz.

Stimulus/axon ratio by channel:

| Channel | 20 µm | 100 µm |
|---|---|---|
| Electric | 1121 | 225 |
| Electric, paired electrodes | 524 | 33.5 |
| \|B\| (horizontal feed) | 1754 | 441 |
| NV directional (perpendicular), at 1° misalignment | 30.6 | 7.7 |
| Directional, calibrated angle | **3.42** | **3.42** |
| Gradiometer | 858 | 75 |
| Paired feed | 703 | 59 |

- **Directional channel.** The stimulus field is almost purely in one
  direction, so an NV axis aligned to null it rejects the artifact.
  - Electric/magnetic = 0.256 (independent of distance), so the gain is
    0.256/sinδ: ~14.7× better than electric at 1°.
  - Angle sweep, vertical feed at 20 µm: 0.01° → 0.74; 0.1° → 7.4;
    1° → 74; 5° → 371.
  - Limited by a non-proportional floor of 1%: 17.5 at 20 µm, 4.4 at 100 µm.
- **SNR.**
  - Single-shot: electric 4.85, NV 0.011.
  - Trials needed for SNR 5: ~215,000 (~6 h at 10 Hz) at 15 pT/√Hz; 958 at
    1 pT; 87 at 0.3 pT; best case 23 (5 µm axon depth, 0.3 pT).
  - An earlier 1 ms estimate was ~16× too optimistic.
- **Sensor size.** Point 21.9 pT; 13×50×50 µm 6.3 pT; a Barry-size sensor
  0.098 pT. The mean-vector null still holds.
- **Dynamic range:** max stimulus 421 nT vs a linear range of 1.78–17.8 µT
  (headroom 4–42×).
- **Maps:** 88–100% orthogonal, so stimulus and axon maps are separable.
- **Benchmarks:**
  - Our 28.8 pT peak-to-peak vs ~36 pT (Parashar et al., arXiv:2004.14802).
  - Barry et al. 2016 (PNAS) measured 4.1 nT from a giant invertebrate axon,
    ~2×10⁴ larger than our mammalian case.

**What H4 / Aim 4 says overall:**
- The original H4 (natural cancellation) is false.
- An *engineered* NV direction null could reduce the artifact ratio from
  ~1000 to ~3–30 under ideal assumptions.
- But today's sensitivity needs thousands to hundreds of thousands of
  averaged trials.
- **Quantum sensing contributes a clear negative result plus a design
  prediction, not a recording.**

---

## 5. Test against published data: Mena et al. (MaxOne-like array, spike sorting with artifacts)

- **Data and code:** gomena/spike_separation_artifacts @ commit 898e8c2
  (MIT). Stimulating electrode 404. Files Art0.mat and Data.mat, with
  sha256 hashes recorded.
- **Pre-registration:**
  - Tag mena-prediction-v1 (commit e88c6b4) before the data was downloaded.
  - Pass rules in notes/mena_pass_criteria.md:
    - **P1:** ≥ 80% of electrodes in the band AND Spearman ρ ≥ 0.8.
    - **4B:** the hybrid method is non-inferior on ≥ 70% and physics
      variance explained ≥ 0.8.
    - **Step 9:** ρ ≥ 0.5, p < 0.05, and the first cell in the predicted
      top 3.
- **Predicted normalized artifact:** 1.08 / 0.54 / 0.215 / 0.107 at
  60 / 120 / 300 / 600 µm (~1/r).

**v1 result:** P1 FAIL (in-band 0.023, ρ −0.21); 4B FAIL (0.29, VE 0.083).
- **Invalid:** Art0.mat turned out to be centred on a different electrode
  (316, which is absent), so v1 compared against the wrong source.
- This was disclosed, not hidden.

**v1.1** (tag mena-prediction-v1.1, commit 00c1175, frozen v1 rules applied
to Data.mat `Art` for electrode 404):
- **P1 FAIL:** in-band 0.039.
  - Per-amplitude rank correlation reaches 0.88 at high amplitude.
  - The median ρ is NaN because amplitude 0 is all zeros; it is 0.75
    excluding that amplitude.
- **4B FAIL:** 28.6% non-inferior; VE 0.34.
- **Key observation:** the measured artifact falls off **much faster than
  1/r** (e.g. 0.012 vs predicted 0.20 at ~300 µm). The *ordering* of
  electrodes is often right; the *shape of the falloff* is wrong.
- Candidate explanations, **untested** (would be a new pre-registered v2):
  - referencing / common-mode removal in the recording;
  - `Art` being a processed estimate rather than the raw artifact;
  - the chosen time point landing on amplifier recovery.

**Step 9** (authors' own MATLAB pipeline, run in Octave with compatibility
shims and one documented line):
- Only one cell responded: cell 18, threshold 1.556.
- Predicted nearest: cells 19 and 18, tied at 60 µm.
- Spearman 0.33, p 0.086, so **FAIL** by the rule.
- With a single responder, 0.331 is the maximum attainable, so the test had
  almost no power.

**How to present Mena:**
- "Our pre-registered prediction failed on real data. The data show a much
  steeper falloff than a conduction-only model predicts. We identified
  testable reasons and did not change the rules after seeing the data."
- This is a strength for judges (honest pre-registration), not something to
  hide.

---

## 6. Pre-registration tags

| Tag | Commit | What it freezes |
|---|---|---|
| provisional-prediction-v1 | 70d60ed | Blind MaxOne array prediction (pad-to-return 27.4 kΩ; 6.04–6.07 mV/µA at 1 pitch, etc.) |
| aim3-criteria-v1 | 20dd93a | Axon activation criterion |
| mena-prediction-v1 | e88c6b4 | Mena prediction + pass rules (before download) |
| mena-prediction-v1.1 | 00c1175 | Corrected electrode / data variable, same rules |
| phantom-prediction-v1 / v1.1 | not yet | To be tagged from the measured setup, then re-run on the day before readings |
| mismatch-prediction-v1 | not yet | Two-probe test |

---

## 7. Other completed items (all with automated tests; 67 tests pass)

**Published-chip and published-data predictions:**
- **Shadmani 2019 saturation radius** (DualMode chip, measured 67.5 µm): the
  stimulus amplitude and input range are unknown, so we give a family of
  outputs, not a verdict. Example: (200 mV, ±10 mV) → 5 ± 1 electrodes.
- **Kolber CytoView MEA 48** (16 PEDOT electrodes): DRAFT. The ground
  location decides the pattern: far electrode 0.14–0.27 of the nearest with a
  side-wall ground vs 0.91–0.95 with a floor pad. Not compared with data.

**Phantom tooling:**
- Phantom uncertainty budget per input (position, height, wires, meter,
  temperature, current, gain).
- EIS fit (R_s + [R_ct ∥ CPE]).
- Resistor-network calibration.
- Three-tip probe plus RC "axon chain".
- Inverse-location test: 27 trials, pass at ≥ 14 correct, p = 0.036.
- Two-probe mismatch test: demo only.

**Phantom measurement chain:**
- Analog Discovery 3 (14-bit; 3.36 µV step at ×100).
- Preamp specs are REQUIRED blanks: committed runs are refused until they are
  measured.

---

## 8. What is NOT done yet

1. **Phantom (tank) measurements.** These are the main test of H1, the 2h/π
   test, the agar interface and the interface droop.
   - Needs: measured setup inputs → tag phantom-prediction-v1 → on the day,
     re-run and tag v1.1 → measure → run the committed compare scripts.
2. **Kolber and Lee Miller data:** not opened (blind), and they need the
   students' OK.
3. **Optional Mena v2:** a pre-registered test of the referencing / processing
   explanation.
4. **ISEF board:** poster figures and a readiness audit were offered.
5. **Research plan text updates.**
   - H4 should be reported as not supported.
   - Aim 4 (NV feasibility) should be described as a simulated extension.
   - The Mena results should be reported as FAIL with the explanation.

---

## 9. Honest limitations (say these before a judge does)

- Most results are **simulated**. The model is verified against exact math,
  but the only real-data test so far (Mena) **failed** on the falloff shape.
- Several inputs are **ASSUMED**: return path, interface impedance, amplifier
  range and high-pass, membrane density, and the NV feed-wire geometry
  (vertical vs horizontal matters a lot).
- The axon model is unmyelinated with a generic channel set; the chronaxie
  comparison is plausibility only.
- The Aim 2 advantage depends on low pulse-to-pulse variability; at high
  variability it shrinks to ~0.
- The NV results assume ideal angle calibration and today's best
  sensitivities. They are feasibility estimates, not a demonstration.
- Mena step 9 had one responding cell, so it had no statistical power.

## 10. Suggested one-paragraph summary

We built a 3D finite-volume model of electric stimulation on a 26,400-electrode
chip and verified it against exact solutions to better than 1–2%. The
point-source formula is accurate within ~90 µm of the electrode, but it fails
by tens of percent farther out, depending on where the current returns. Right
over the pad it overstates the drive to an axon about fourfold, while still
predicting the same axons fire. With a flat return plate, the voltage decays
with length 2h/π, as theory predicts. A physics-based artifact template
recovered spikes earlier and with fewer calibration pulses in synthetic tests.
Our pre-registered prediction on real published recordings failed: the real
artifact falls off much faster than conduction alone predicts, and we have
identified testable reasons. Magnetically, the pulse's field does not cancel
as we hypothesized (a theorem we derived). However, a quantum diamond sensor
aligned to null the stimulus direction could, in principle, cut the artifact
ratio from ~1000 to ~3, at the cost of heavy averaging with today's
sensitivity. Tank measurements to test the model directly are next.
