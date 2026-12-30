# Can a quantum sensor check where the pulse goes? (Dec 29, 2026)
SIMULATED, EXPLORATORY, idea chosen after the Dec 26 results. Rules were written before running (QUANTUM_CURRENT_MAP_RULES.md). **Overall: MISS.**

| Rule | Result |
|---|---|
| P1: see the pulse in 100 pulses or fewer | PASS. 0.1 mm above the pad's surface at 9.33 uA: diamond (2016) 1, TMR probe 11, endoscope diamond 42 |
| P2: tell our model from the point-source formula in 1,000 or fewer | FAIL. Best case about 770,000 (2 mm up, 2016 diamond), about 21 h at 10/s |
| P3: tell all three return paths apart in 1,000 or fewer | FAIL. Top plate vs side walls: about 79,000 at best. Only the nearby ring return is easy: about 170 at 0.1 mm |
| Electrodes, same questions | 1 to 2 pulses for P2, under 1 pulse's worth of noise for P3 |

At the lower 1.31 uA pulse, the magnetic counts are about 50x higher.

## Why
- **Under the chip it can never work.** Ampere's law gives mu0 I / (2 pi r) whatever the return path or pad shape. The repo had already shown this for the return.
- **In the fluid, the models barely differ magnetically.** At 9.33 uA, 2 mm up and 2 mm out, the full model gives 0.313 nT and the point-source formula 0.273 nT. Unknown feed-wire field, current and position absorb most of that gap.
- These counts are optimistic. The best sensor is a 2 mm insulating diamond chip, which could not sit in the fluid without changing the current. The endoscope head is 6 mm wide. The probe's own disturbance is not modelled.

## Added after the miss
Under the chip, the field depends only on the delivered current, so diamond could read that current to about 2% in one 9.33 uA pulse (15% at 1.31 uA; noise only, vertical feed). A series resistor already does this, so it is not an advantage.

## Checks
Ampere series vs direct Biot-Savart: within 0.9%. Fast linear fit vs full nonlinear fit: 11 of 12 cases within 3%, one within 16%.

## Simplifications
Flat layer 3.5 mm deep; side return treated as far away; ring return as a circle of radius 1.6 mm; positions 0.2 to 5 mm. Electrode test: unknown conductivity and offset, 2.5 uV noise per pulse; saturation, probe drift and interface effects not modelled. With 1% electrode gain scatter instead of noise, it still separates model from formula at 16 sigma.

## Earlier work
Diamond current mapping exists for graphene and circuits. MRI already maps injected current in tissue (MRCDI). A 2026 fiber diamond probe reached 91 pT/rtHz (arXiv 2606.18871). No novelty claim here.
