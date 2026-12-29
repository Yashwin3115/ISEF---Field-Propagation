# Logbook entries: quantum (magnetic / NV) and Mena

Drafts for the handwritten logbook, from the repo's commits and log notes. All on Dec 5, 2026 (times CST, from the commits). Rewrite them in your own words. Keep the numbers and the order of events, especially that each tag came before its data.

---

## QUANTUM / MAGNETIC (H4, Aim 4)

> **Dec 26, 2026 correction:** some numbers below are out of date (axon field about 15 pT at 10 um, not 21 to 22; the 215,000 stimuli and the 3.4x vs 1,121x comparison do not hold). This includes the 13,160 trials. The original numbers are kept here as a record. Corrected numbers: `notes/QUANTUM_RECHECK.md`.

**Dec 5, 2026 (morning): H4 test, magnetic artifact vs electric artifact**
- Goal: test H4. Is the stimulus artifact smaller, relative to the neuron's signal, for a magnetic sensor than for an electrode?
- Method: wrote a Biot–Savart magnetic-field code (src/magnetic.py) for the currents in the fluid and the feed wire.
  - Check: it matches Ampère's law below the chip (B = μ0I/2πρ) within 0.033%.
  - NV sensitivity 15 pT/√Hz (Barry et al. 2016).
- Results (SIMULATED; 20 µm from the pad, axon 10 µm deep, at threshold 126 mV → 9.33 µA):
  - Stimulus field 93.5 nT (Ampère predicts 93.3).
  - Axon's field 20.7 pT.
  - Artifact ÷ signal: electric 1,084×, magnetic 4,521×.
- **Conclusion: H4 NOT supported.** The magnetic artifact is relatively *bigger*. Why: the feed wire's field does not cancel (Ampère's law).
- Caveat: depends on the ASSUMED vertical feed wire.

**Dec 5 (early afternoon): magnetic follow-up (is it just the feed wire?)**
- Split the field into feed wire vs medium: 93.5 nT ≈ 67.5 nT (feed) + 25.9 nT (medium), added as vectors.
- Artifact ÷ signal at 20 µm: electric 1,084; magnetic 4,521 (vertical feed), 2,454 (horizontal in-chip feed, ASSUMED), 1,255 (medium only, no feed at all).
- **Magnetic is worse than electric in every case, even with no feed wire.**
- Time after the pulse: magnetic clears faster only right next to the pad (20 µm), and only against a 300 Hz AC-coupled electrode, by about 110 µs.

**Dec 5 (afternoon): can a quantum (NV) sensor still help? Five ideas, all SIMULATED**
1. **Current camera under the chip:** NEGATIVE. Below an insulating chip, the field is μ0I/2πρ wherever the return is (return-dependent part 0.1–0.4%, shrinking with a finer grid). The camera only sees wires.
2. **NV as an artifact reference:** at today's sensitivity it makes removal *worse*. Even 50× better, it only ties the physics template, because the current waveform is already known from the circuit.
3. **Read the field direction:**
   - Why it works: the stimulus field points one fixed way, so read the component perpendicular to it.
   - Results at 20 µm, compared with 1,084 for the electric artifact: 1° alignment error gives a ratio of 78.9; 0.1° gives 7.9.
   - **This is the one idea that works.**
4. **Paired feed wires, gradiometer:** help only far from the pad; worse near it.
5. **Averaging:** many repeated trials are needed. At 15 pT/√Hz and 10 µm: 13,160 trials (1 ms window).
   - Later corrected: the window was too optimistic, see the next entry.

**Dec 5 (afternoon): Aim 4 NV feasibility study (SIMULATED extension; notes/NV_METHODS.md)**
- Direction trick with alignment error δ: ratio = leak ∝ sin δ. Angle sweep at 20 µm:
  - 0.1° → 7.4
  - 1° → 74
  - 5° → 371
  - electric 1,121 for comparison
- Calibrating the direction from 100 pulses gives a ratio ≈ **3.4** at every distance, compared with ~1,100 electric.
- **Noise is the problem:**
  - Single-trial SNR: electrode 4.85, NV 0.011.
  - Trials for SNR 5: electrode 2; NV **215,429** (~6 h at 10 Hz).
  - The NV spike field lasts only ~54 µs, so the earlier 1 ms estimate was ~16× too optimistic.
- Better sensors: 958 trials at 1 pT/√Hz; 87 at 0.3 pT/√Hz; 23 in the best case (0.3 pT/√Hz, 5 µm away).
- Sensor size: a Barry-2016-sized sensor averages the axon field down ~220× (~9×10⁸ trials). It must be small and close.
- Dynamic range is OK (largest field 421 nT vs 1.78–17.8 µT linear range). Maps: 88–100% of the axon pattern is separable from the stimulus.
- Benchmark: our 28.8 pT peak-to-peak at 10 µm vs ~36 pT simulated by Parashar et al.
- **Conclusion:** NV direction-reading removes almost all of the artifact (≈3.4 vs ≈1,100), but today's sensors are ~50× too noisy. Future: 0.3 pT/√Hz within ~5 µm of the axon.

---

## MENA (blind test on real recordings)

**Dec 5 (before noon): made the prediction BEFORE seeing the data**
- Got Yashwin's OK, then downloaded ONLY the electrode-coordinate code, README and licence from Mena et al.'s public repo (gomena/spike_separation_artifacts, commit 898e8c2, MIT). No recordings.
- Predicted the artifact at each electrode (normalised to the 6 nearest neighbours of stimulating electrode 404), with a band over 5 return paths × 2 references.
  - Nominal values at 60 / 120 / 300 / 600 µm: 1.08 / 0.54 / 0.215 / 0.107.
- Pass rules written first (notes/mena_pass_criteria.md):
  - **P1:** ≥80% of electrodes in the band AND rank correlation ρ ≥ 0.8.
  - **4B:** the hybrid method is non-inferior on ≥70% of test amplitudes, and physics explains ≥80% of the variance.
  - **Step 9:** ρ ≥ 0.5, p < 0.05, and the first cell to fire is in our top 3.
- **Tagged mena-prediction-v1 (commit e88c6b4) at 12:00 and pushed it.** Checked the tag was on GitHub before downloading any data.

**Dec 5 (afternoon): v1 compare, FAIL, but against the wrong electrode**
- Downloaded Art0.mat and Data.mat and recorded their sha256 hashes.
- Ran the committed compare (only fix: the loader for the real file layout; rules unchanged).
  - P1 FAIL: in-band 0.023, ρ −0.21.
  - 4B FAIL: 29%, variance explained 0.083.
- **Found a problem (after the verdict):** Art0.mat's artifact is centred on electrode 316, not 404 (808 µm away). The README's "404" referred to Data.mat. So v1 compared against the wrong stimulating electrode.
- v1 result kept on record and marked "invalid: wrong electrode". Not deleted or hidden.

**Dec 5 (16:25): v1.1, same frozen rules on the right data**
- Wrote a spec (notes/mena_v1_1_spec.md). The only change: use Data.mat `Art`, which is centred on 404. Rules identical, and the script refuses if they differ.
- Before tagging, I had looked only at which 8 electrodes were largest. No scores.
- **Tagged mena-prediction-v1.1 (commit 00c1175) before running the compare.**

**Dec 5 (16:36): step 9, which cells fire?**
- Ran the authors' own MATLAB pipeline in Octave (installed with OK; small compatibility shims, one documented line).
- Only ONE cell responded: cell 18, threshold 1.556. We predicted cells 19 and 18 as nearest (tied at 60 µm).
- Spearman 0.33, p 0.086 → **FAIL** by the rule. With one responder, 0.33 is the maximum possible, so this test had almost no power.

**Dec 5 (16:39): v1.1 result, FAIL**
- **P1 FAIL:** only 3.9% of electrodes in the band.
  - Rank correlation reaches 0.88 at high amplitude; median 0.75 excluding the all-zero amplitude, still under 0.8.
- **4B FAIL:** 28.6% non-inferior; variance explained 0.34.
- **Key observation:** the real artifact falls off MUCH faster than 1/r (≈0.012 measured vs 0.20 predicted at ~300 µm). The ordering is often right; the falloff shape is wrong.
- Possible reasons (NOT tested; would need a new pre-registered v2):
  1. referencing / common-mode removal in the recording;
  2. `Art` being a processed estimate, not the raw artifact;
  3. the time point landing on amplifier recovery.
- **Decision:** don't change the model or the rules after seeing the data. Report the FAIL. The solver itself is verified, so the gap points to the recording electronics. Next: phantom tank test, where we control the electronics.
