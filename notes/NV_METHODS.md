# NV feasibility: definitions, equations, assumptions (SIMULATED)

> **Dec 26, 2026 correction:** some numbers below are out of date (axon field about 15 pT at 10 um, not 21 to 22; the 215,000 stimuli and the 3.4x vs 1,121x comparison do not hold). The original numbers are kept here as a record. Corrected numbers: `notes/QUANTUM_RECHECK.md`.

Code: `src/nv_feasibility.py`, `runs/nv_feasibility.py` → `results/runs/nv_feasibility/nv_feasibility.json`.
Earlier NV runs (`runs/nv_uses.py`, `nv_camera.py`, `nv_reference.py`, `nv_averaging.py`) use the same physics; where numbers differ, this note says why.

## 1. Geometry and sources

- **Chip and fluid.** The chip surface is z = 0 and insulating. Fluid (σ = 1.5 S/m) fills z > 0. The sensor is below the chip (z < 0).
- **Axon.**
  - The Aim 3 axon: Mainen–Sejnowski, 37 °C, Na 8000 pS/µm², 1 µm diameter, 2 mm long.
  - It runs straight along +x at height z0 above the chip (1, 3, 10 µm), centred over the sensor.
  - The field is Biot–Savart of the axial currents I_a of the spike snapshot, taken when the spike peaks over the middle.
  - The spike travels at cv = 0.856 m/s, so at a fixed point the field over time is the snapshot shifted: B(p, t) = B_snap(p − cv·t·x̂).
  - Simplification: the fluid return currents of the axon are not included. This is the same as in item 16.
- **Stimulus.**
  - A monopolar pad on the chip at horizontal distance ρ from the sensor centre, with a distant return.
  - Peak current I = 9.33 µA: the Aim 3 threshold through the series R_sol + C_dl circuit.
  - The axon orientation sets where the pad sits:
    - tangential: pad on −y, so the axon runs around the pad;
    - radial: pad on −x, so the axon runs away from the pad;
    - 45°.
- **Field below the chip.** This is exact for a conducting half-space bounded by an insulating plane. The fluid's volume currents give no B_z outside the plane (see `src/nv_camera.py`).
  - Vertical feed: B = μ0 I / (2π ρ_p) φ̂, where ρ_p is the horizontal distance to the pad (Ampère).
  - Horizontal feed: B = Ampère − B(semi-infinite vertical wire under the pad) + B(feed polyline). The polyline runs down 2 µm, then 1.2 mm in the chip plane away from the sensor, then straight down.
  - Paired feed/return: a second pad at −I, 17.5 µm further out on the same line. Its feed runs beside the first.
- **Time course of the stimulus.** All stimulus currents are proportional to the circuit current i(t). So the stimulus field at any point is a fixed vector times i(t), and its **direction does not change in time**. This is the quasi-static model, checked in item 16 (P1).

## 2. Sensor

- **Shape.** A box with sides L_x (along the axon) × L_y (across) × L_z (thickness), with its top face at depth d below the chip (d = 5, 10, 30, 100 µm).
- **Sizes.**
  - point;
  - 13 × 50 × 50 µm;
  - Barry 2016 size, 13 × 200 × 2000 µm, with the long side along the axon or across it.
- **Output.** A linear NV ensemble reports the **volume-mean field vector**. This holds because the field shifts are ≤ 0.15 µT, i.e. ≤ 4 kHz, which is far inside an ODMR linewidth of 0.1–1 MHz (assumed).
- **Noise.** White, η = 15 pT/√Hz per field component (Barry et al. 2016). Better values (1 and 0.3 pT/√Hz) are hypothetical.
- **Single NV axis.** The four ⟨111⟩ axes of a (100) diamond. Vector readout means reading all three components.

## 3. Ratios (all are "stimulus artifact / axon signal"; lower = cleaner)

All ratios share the same time points and bandwidth:

- **Numerator:** the stimulus at the peak circuit current, i.e. the instant of largest artifact during the pulse.
- **Denominator:** the peak over time of the axon spike in the same channel.

Both are instantaneous values of the noise-free waveforms, so the ratios do not depend on bandwidth. Noise and bandwidth enter only through the SNR (section 4).

| Name | Numerator | Denominator |
|---|---|---|
| electric | \|φ_stim\| at an electrode on the chip under the sensor centre: I / (2πσρ) (paired: I/(2πσ)·(1/ρ − 1/(ρ+s))) | max_t \|φ_axon(t)\| at that electrode, φ = Σ i_m / (2πσ r) |
| magnitude \|B\| | \|B̄_s\| (sensor-mean stimulus vector) | max_t \|B̄_a(t)\| |
| direction (δ) | \|B̄_s\| sin δ | max_t \|B̄_a,⊥(t)\|, the axon part perpendicular to ê = B̄_s/\|B̄_s\| |
| direction, calibrated | the same, with δ = δ_cal (eq. 3) | the same |
| gradiometer | \|B̄_s(spot 1) − B̄_s(spot 2)\|, spots 20 µm apart across the axon | max_t \|ΔB̄_a(t)\| |
| combinations | the direction rule applied to the gradiometer or paired-feed vector | the same |

## 4. Equations

**(1) Directional projection.** The vector sensor reads B_⊥ = B − (B·ê)ê, where ê is the stimulus direction. If the readout is misaligned by δ, the stimulus leaks in as |B_s| sin δ. The axon keeps |B_a,⊥| = |B_a| sin(angle between B_a and ê). So:

  R_dir(δ) = |B_s| sin δ / max_t |B_a,⊥(t)| = R_mag · sin δ / f_⊥, where f_⊥ = max|B_a,⊥| / max|B_a|.

- Tangential axon: f_⊥ = 1, so the ratio is **pure leakage**, R_mag sin δ. For example 4381 × sin 1° = 76.5, and 4381 × sin 0.1° = 7.6.
- Radial axon (point sensor): f_⊥ = 0, so the channel holds no axon signal.

**(2) Why the gain over electric is the same at every distance.** With a vertical feed, both stimuli fall as 1/ρ: φ_s = I/(2πσρ) and B_s = μ0 I/(2πρ). So:

  R_el / R_mag = (φ_s/φ_a) / (B_s/B_a) = B_a / (σ μ0 φ_a) ≈ 0.256 (this model).

This is independent of ρ and of I. It is set only by the axon (its peak B per peak φ) and by σ. The gain of the direction channel over electric is therefore 0.256 · f_⊥ / sin δ:

- 14.7× at 1°;
- 147× at 0.1°.

It is set by δ and that ratio, not by geometry. A horizontal feed or a sensor volume changes R_mag, so the gain changes there.

**(3) Calibrated angle.** The stimulus is huge, so its direction can be measured from the data itself. Over N pulses of duration T_on, each perpendicular component has noise η/√(T_on N). This gives:

  δ_cal ≈ η / (|B_s| √(T_on N)),   so   R_dir,cal = η / (max|B_a,⊥| √(T_on N)).

This **does not depend on the stimulus at all**. At η = 15 pT/√Hz, T_on = 400 µs, N = 100: R ≈ 3.4–3.5 for a point sensor at 10 µm. For N = 10⁴ it is 10× lower.

**(4) Floor at δ → 0.** What is left when δ → 0:

- (a) any part of the stimulus field whose direction is not fixed in time: a fraction f_np of the field not proportional to i(t), e.g. a capacitive side path. The floor is f_np · R_mag / f_⊥, reported for f_np = 10⁻³ and 10⁻² (ASSUMED);
- (b) the axon's own parallel component (f_⊥ < 1);
- (c) a non-uniform stimulus direction over the sensor. For a linear sensor this does **not** limit the null, because the sensor reports one mean vector and the null is applied to that vector. The direction spread over the sensor is reported anyway. It would matter only if different parts of the sensor were nulled with one fixed direction measured elsewhere.

**(5) Single-shot SNR (matched filter, white noise).**

  SNR_1 = √(Σ_c ∫ B_c(t)² dt) / η

summed over the components c the channel reads. Electric uses e_n = 50 nV/√Hz (ASSUMED: 5 µV rms over 10 kHz, the S1 5 µV level).

The number of trials (spike-triggered averages) for SNR 5 is N = (5/SNR_1)².

The effective duration is t_eff = (SNR_1 η / max|B|)². For the 10 µm point sensor this is ≈ 60 µs, not the 1 ms assumed in `runs/nv_averaging.py`. **That earlier run was optimistic by ~16× in trials.**

**(6) Dynamic range.** The readout stays linear while γ|B| ≪ Γ/2 (γ = 28.025 GHz/T, Γ = ODMR linewidth, ASSUMED 0.1 or 1 MHz). The linear range is Γ/(2γ): 1.78 µT or 17.8 µT. It is compared with the largest stimulus field at any NV in the sensor.

**(7) Map separability.**

- The camera grid is 41 × 41 pixels, 5 µm apart, at d = 10 µm.
- The axon map A is taken at its peak instant; the stimulus map S uses the horizontal feed.
- Fit A with free amplitudes of nuisance maps: S alone, or S, ∂S/∂x and ∂S/∂y (an unknown pad position).
- The orthogonal fraction = |residual| / |A|. A value of 1 means fully separable by pattern; 0 means indistinguishable.
- This metric is noise-free: it says whether the patterns differ, not whether the noise allows it.

## 5. Assumptions (all SIMULATED)

1. Quasi-static fields, linear circuit; the stimulus direction is fixed in time unless f_np > 0.
2. The axon is straight, isolated and in a uniform fluid. Only its axial currents produce B, as in item 16. Its return currents in the fluid are ignored.
3. Monopolar pad with a distant return. Paired case: return pad 17.5 µm away (MaxOne pitch).
4. NV noise is white at η per component. There is no 1/f noise, no bias-field drift and no temperature drift.
5. The ODMR linewidth (0.1–1 MHz), the electric noise density (50 nV/√Hz) and f_np are ASSUMED.
6. Pulse duration 400 µs (biphasic 200 µs/phase); N = 100 calibration pulses.

## 6. Sources

- Barry, J. F. et al. 2016, PNAS 113:14133 (doi 10.1073/pnas.1601513113): 15 pT/√Hz; NV volume 13 × 200 × 2000 µm about 10 µm from the sample; single-neuron action potentials from invertebrate giant axons (worm *M. infundibulum*, squid *L. pealeii*), with the 4.1 nT peak-to-peak value recorded in `results/runs/magnetic_signature`.
- Parashar, M. et al., arXiv:2004.14802 (axon-hillock currents, vector NV imaging): a simulated mammalian action potential gives about 36 pT peak-to-peak in their geometry.
- Zhang et al., Front. Neurosci. 2022 (doi 10.3389/fnins.2022.1034391), "Optimizing NV magnetometry for magnetoneurography and magnetomyography applications": sensitivity, dynamic range and bandwidth requirements, with simulated action potentials in a muscle phantom.
