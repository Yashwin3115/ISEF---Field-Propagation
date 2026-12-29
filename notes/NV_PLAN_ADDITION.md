# Aim 4 (computational extension): when can NV-diamond magnetometry compete with electrodes? (draft for Yashwin)

> **Dec 26, 2026 correction:** some numbers below are out of date (axon field about 15 pT at 10 um, not 21 to 22; the 215,000 stimuli and the 3.4x vs 1,121x comparison do not hold). The original numbers are kept here as a record. Corrected numbers: `notes/QUANTUM_RECHECK.md`.

Paste or adapt. Aims 1-3, the activating-function work and the strength-duration analysis are unchanged. All results here are SIMULATED (definitions and equations: notes/NV_METHODS.md).

**Aim 4.** Evaluate, with the same validated field model, whether NV-diamond vector magnetometry can distinguish a neuron's action potential from the stimulation artifact, and identify the conditions under which it can or cannot compete with electrical recording.

**Hypothesis.** The stimulus and the axon produce magnetic fields with different directions and spatial patterns, so a vector magnetometer can suppress the stimulus far more than an electrode can; whether the axon is then detectable depends on sensor noise, sensor size and standoff.

**Methods.** Biot-Savart fields of the stimulation current (exact for a conductor bounded by the insulating chip) and of the Aim 3 axon's spike; an NV sensor 5-100 um below the chip, as a point or a finite volume, with 15 pT/sqrt(Hz) noise (Barry et al. 2016, PNAS) and better hypothetical values; artifact-to-signal ratios (peak stimulus / peak spike in the same channel), single-shot matched-filter SNR at matched noise, and trials needed for SNR 5; misalignment 0.01-5 deg; axon height, standoff, orientation and distance sweeps; gradiometer, paired feed/return, 2D field maps; dynamic range.

**Results.**
1. Direction selectivity works on the artifact: at 1 deg alignment the artifact ratio falls from 1121 (electrode) to 74 at 20 um, a 14.7x gain that is the same at every distance because it equals 0.256/sin(angle) (a physics identity). Calibrating the stimulus direction from the data brings the ratio to ~3.4 regardless of distance. It fails for an axon running straight out from the pad.
2. The spatial patterns are separable: 88-100% of the axon's field map survives fitting out the stimulus map.
3. Noise, not the artifact, decides: per stimulus the electrode detects the spike at SNR 4.9 and the NV sensor at 0.011, so NV needs ~215,000 repeated stimuli (6 h at 10 Hz) versus 2. A realistic sensor volume (13x200x2000 um, Barry 2016) shrinks the axon's field 220x.
4. NV becomes competitive only with a point-like sensor within ~5 um of the axon at ~0.3 pT/sqrt(Hz) (about 23 stimuli), roughly 50x better than today's best.
5. Two ideas fail for physical reasons: a field camera under the chip cannot locate the return electrode (the field there is the same for every return position), and NV as an artifact reference does not beat the physics template.

**Conclusion.** Quantum vector magnetometry removes the stimulus artifact far better than an electrode, but for mammalian axons it is limited by sensor noise and size; the project gives the quantitative conditions (sensitivity, standoff, sensor size, axon geometry) a future NV sensor must meet. The direction principle is classical vector magnetometry; NV is the technology that can do it within ~10 um of the chip.
