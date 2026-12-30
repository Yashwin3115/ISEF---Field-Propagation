# Rules set BEFORE running (Dec 29, 2026)
Question: can a quantum/magnetic sensor measure the pulse's own field well enough to check where the model says the current goes? SIMULATED, EXPLORATORY, chosen after the Dec 26 results.

Pulse: 9.33 uA peak (existing Aim 3 value) and 1.31 uA (current-controlled threshold), 400 us, 10 pulses/s.
Sensors: published noise and size only; field averaged over the sensor.
Nuisances fitted, not assumed known: current (10% prior), sensor sideways position (5 um prior), height (5 um prior), feed-wire field amplitude (free).
"Sees" = SNR 5. "Tells apart" = 5 sigma after fitting every nuisance.

PASS needs all of:
 P1 one sensor sees the pulse in 100 pulses or fewer.
 P2 it tells the full model (disk, real return) from the point-source formula in 1,000 pulses or fewer (under 2 min), feed wire included.
 P3 it tells the three return paths apart in 1,000 pulses or fewer.
Under-chip and in-fluid placements are judged separately. Repo already proves returns look identical under the chip, so P3 is expected to fail there.
Fair comparison: the same questions for an on-chip electrode (5 uV noise, unknown conductivity, 20 uV/channel offsets NOT modelled). If the electrode does it in fewer pulses, say so.
A miss is reported as a miss.
