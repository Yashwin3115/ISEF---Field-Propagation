# Space-constant report: factual outline (numbers from this run)

Run: space_constant, 2026-12-05. Settings PROVISIONAL (no lab confirmation). Synthetic, not measured.

## 1. Setup
- MaxOne layout, 17.5 µm pitch; stimulating pad MaxOne (5x9, Ronchi 2019) (default), 8.75 × 12 µm as sensitivity.
- Medium height 3.5 mm, σ = 1.5 S/m, insulating chip surface; three plausible returns (top plate, well wall, periphery ring), all assumed.
- Output: potential per unit current, φ/I, relative to the return, on the chip surface along the row through the pad.
## 2. Main result: the decay is not one exponential
- top_plate: φ/I at 1 pitch 6.01 kΩ (= mV per µA); falls to 1/e at 2.75 pitches and to 10% at 9.8 pitches; local slope at 2/10/50/100 pitches: -1.00 / -1.03 / -1.20 / -1.46. Exponential fits: 1-10: λ 4.3 pitches (R² 0.908); 10-50: λ 24.3 pitches (R² 0.966); 50-100: λ 55.6 pitches (R² 0.996); 100-200: λ 84.0 pitches (R² 0.998).
- well_wall: φ/I at 1 pitch 6.04 kΩ (= mV per µA); falls to 1/e at 2.77 pitches and to 10% at 10.2 pitches; local slope at 2/10/50/100 pitches: -1.00 / -0.99 / -0.94 / -0.93. Exponential fits: 1-10: λ 4.4 pitches (R² 0.905); 10-50: λ 27.7 pitches (R² 0.956); 50-100: λ 78.5 pitches (R² 0.991); 100-200: λ 150.4 pitches (R² 0.995).
- periphery: φ/I at 1 pitch 6.02 kΩ (= mV per µA); falls to 1/e at 2.76 pitches and to 10% at 10.0 pitches; local slope at 2/10/50/100 pitches: -1.00 / -1.00 / -1.03 / -4.92. Exponential fits: 1-10: λ 4.3 pitches (R² 0.906); 10-50: λ 26.4 pitches (R² 0.959); 50-100: λ 59.8 pitches (R² 0.999); 100-200: λ 14.2 pitches (R² 0.838).
- Point source for comparison: 1/e at 2.76 pitches, 10% at 10.0; its fitted λ grows with the window (1-10: 4.3, 10-50: 26.8, 50-100: 73.2, 100-200: 146.5 pitches).
- So a single space constant is not defined for a homogeneous medium: near the pad the decay is close to 1/r (a power law).
- Exception, top-plate return: a 3.5 mm layer with an insulating floor and grounded top has a true exponential tail, λ = 2h/π = 2228 µm (127 pitches). It is reached only far out: the single exponential term is 28% of φ at 10, 48% of φ at 25, 68% of φ at 50, 87% of φ at 100, 94% of φ at 150, 97% of φ at 200 pitches, so an exponential fitted over a nearer window gives a shorter λ. Solver vs exact layer series: max deviation 0.6% at 1-20 pitches, 0.3% at 50-200 pitches (the series has no side walls and a point instead of the pad).
- Periphery return: the profile stops at the ring (about 115 pitches from the centre pad); beyond it the potential is that of the return.
- Height sweep with the top-plate return (item 11): h 1.0 mm: solver vs exact layer series within 0.6% over 1-115 pitches, tail decay length 560 µm = 0.879 × 2h/π (exact layer series fitted the same way: 0.879 × 2h/π); h 2.0 mm: solver vs exact layer series within 0.6% over 1-187 pitches, tail decay length 1080 µm = 0.849 × 2h/π (exact layer series fitted the same way: 0.848 × 2h/π); h 3.5 mm: solver vs exact layer series within 0.6% over 1-220 pitches, tail beyond the sampled row; h 5.0 mm: solver vs exact layer series within 2.3% over 1-220 pitches, tail beyond the sampled row. φσr against r/h collapses across heights (median spread 0.3%); figure collapse.png.
## 3. Sensitivity
- Return arrangement, spread across the three: 1 pitches 0%, 2 pitches 1%, 5 pitches 2%, 10 pitches 5%, 20 pitches 10%, 50 pitches 25%, 100 pitches 52%, 150 pitches 74%, 200 pitches 95% (beyond about 115 pitches the periphery ring is behind the sampling line, so the spread there is between the top-plate and well-wall returns only).
- large pad 8.75x12 um | top_plate: 1/e at 2.74, 10% at 9.7 pitches; φ/I at 1 pitch 6.05 mV/µA.
- large pad 8.75x12 um | well_wall: 1/e at 2.76, 10% at 10.1 pitches; φ/I at 1 pitch 6.08 mV/µA.
- large pad 8.75x12 um | periphery: 1/e at 2.75, 10% at 9.9 pitches; φ/I at 1 pitch 6.06 mV/µA.
- medium height 2.0 mm | top_plate: 1/e at 2.74, 10% at 9.5 pitches; φ/I at 1 pitch 5.99 mV/µA.
- medium height 2.0 mm | well_wall: 1/e at 2.80, 10% at 10.8 pitches; φ/I at 1 pitch 6.07 mV/µA.
- medium height 2.0 mm | periphery: 1/e at 2.76, 10% at 10.0 pitches; φ/I at 1 pitch 6.03 mV/µA.
- medium height 5.0 mm | top_plate: 1/e at 2.75, 10% at 9.9 pitches; φ/I at 1 pitch 6.01 mV/µA.
- medium height 5.0 mm | well_wall: 1/e at 2.76, 10% at 10.0 pitches; φ/I at 1 pitch 6.03 mV/µA.
- medium height 5.0 mm | periphery: 1/e at 2.76, 10% at 10.0 pitches; φ/I at 1 pitch 6.02 mV/µA.
- medium height 1.0 mm | top_plate: 1/e at 2.71, 10% at 9.1 pitches; φ/I at 1 pitch 5.95 mV/µA.
- sigma 1.2 S/m | top_plate: 1/e at 2.75, 10% at 9.8 pitches; φ/I at 1 pitch 7.51 mV/µA.
- end pad (5, 60) | top_plate: 1/e at 2.75, 10% at 9.8 pitches; φ/I at 1 pitch 6.01 mV/µA.
- end pad (5, 60) | well_wall: 1/e at 2.77, 10% at 10.2 pitches; φ/I at 1 pitch 6.03 mV/µA.
- end pad (5, 60) | periphery: 1/e at 2.69, 10% at 9.0 pitches; φ/I at 1 pitch 5.90 mV/µA.
- Conductivity: φ·σ identical within 2.0e-04% (φ scales as 1/σ; the shape and every λ are unchanged).
- Interface on/off: the normalized decay is identical by construction (lumped interface). Amplitude at 500 mV, 200 µs/phase: interface on, peak current 24.4 µA (spike at each edge); off, flat 12.3 µA. Not modelled: a distributed interface that redistributes current over the pad (would matter only within about one pad size).
- Predicted peak artifact at 500 mV (interface on, instantaneous): top_plate: 147 mV at 1 pitch, 14.3 mV at 10, 0.99 mV at 100; well_wall: 148 mV at 1 pitch, 15.0 mV at 10, 1.65 mV at 100; periphery: 147 mV at 1 pitch, 14.7 mV at 10, 1.19 mV at 100.
## 4. Comparison
- Model vs point source I/(2πσr), top_plate: largest difference over 1-5 pitches 1.8%; difference first exceeds 5% at 15 and 20% at 59 pitches.
- Model vs point source I/(2πσr), well_wall: largest difference over 1-5 pitches 0.6%; difference first exceeds 5% at 39 and 20% at none within 220 pitches.
- Model vs point source I/(2πσr), periphery: largest difference over 1-5 pitches 0.6%; difference first exceeds 5% at 73 and 20% at 101 pitches.
- Shadmani et al. 2019: saturation within ~5 electrodes (67.5 um) without suppression, on the 2048-channel dual-mode chip (13.5 um pitch), with its own stimulation buffer and amplifier gain. Not the MaxOne; not a test of this prediction (plan Part 3B models that chip). See results/runs/saturation/ for the MaxOne saturation map under the assumed amplifier range.
## 5. Validation status (honest)
- Solver verified against exact solutions (1D-3D, disk on an insulating plane, half-space far field), grid convergence with GCI, current conservation and reciprocity: automated test suite (43 tests as of Nov 30).
- Grid uncertainty of these profiles: top_plate median 0.10%, max 0.68%; well_wall median 0.09%, max 0.65%; periphery median 1.96%, max 11.85% (the periphery maximum is next to the ring, where φ itself goes to zero, so a relative uncertainty is large there).
- Blind-tagged: the array prediction provisional-prediction-v1 (Nov 10). Nothing here has been compared with a MaxOne recording.
- The decay will be measured in our saline phantom (planned January 2027) and compared with a prediction tagged beforehand.
## 6. What would test it
- A single-pad stimulation recorded on all electrodes with the stimulation settings, return/reference arrangement and medium height stated.
