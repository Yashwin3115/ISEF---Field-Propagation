# Aim 3 add-on: axon initial segment (Dec 12, 2026)

Script: `runs/aim3_ais.py` (new; no old file changed). Output: `results/runs/aim3_ais/summary.json`,
`figures/runs/aim3_ais/ais_threshold.png`. Full run ~20 min (3.7 M-unknown production field);
`--plot` redraws the figure from summary.json.

## What was added
A neuron-like axon (1 um, 1 mm, 1 um above the chip, sealed soma end, Mainen-Sejnowski 37 C) with an
AIS at Na 30000 pS/um^2 (rest of the axon Na 8000, the 4.1x membrane):
- base: 5-45 um from the soma (Grubb & Burrone 2010, Nature 465:1070: cultured hippocampal AIS ends ~34 um out)
- short: 5-25 um
- distal: 30-70 um (Jeng et al. 2011, J Neural Eng 8:036022: retinal ganglion cell sodium band, 40 um long, starting 30 um out)
- uniform axon (no AIS) as the control.
Density ratio 30000/8000 from Mainen et al. 1995 (Neuron 15:1427) / Mainen & Sejnowski 1996 (Nature 382:363).
The pad was moved along the axon (-40 to 300 um from the soma) and sideways (0, 10, 20 um).
Criterion: aim3-criteria-v1 primary (spike reaches 500 um down the axon), with the 1.5x block check (no blocks).

## Results (simulation only, solved disk field)
- Pad right under the AIS: lowest threshold 101 mV vs 125 mV for the plain axon at the same spot (~19% lower).
  Short AIS: 110 mV (~12% lower).
- The AIS benefit is local: pad 5-10 um past the AIS end gives the plain-axon value again (123-125 mV).
- Sideways distance matters far more: at 40 um along, threshold 101 / 274 / 979 mV at 0 / 10 / 20 um
  (plain axon 126 / 335 / 1172). The AIS is a 16-19% cut at every distance.
- Where it fires first: with the pad under the AIS the spike starts inside the AIS, under the pad.
  Pad behind the soma: spike starts at the soma end.
- 4.1x ratio: the AIS does not change it. At 10 and 20 um sideways, full/point = 0.83 and 0.94 with or without
  an AIS. Right under the axon the point formula is nearly singular at 1 um height, so its value jumps with
  compartment alignment (19-34 mV); keep quoting the dx-converged 4.1x from runs/aim3_numerics.py.
- Agrees with the Nov 26 Ronchi check in runs/aim3_maps.py (AIS 105 mV vs shaft 125 mV).

## Limits
No soma compartment (a real soma loads the AIS); one Na ratio (3.75x); straight axon flat on the chip;
MaxOne settings still provisional. Nothing here is measured.

## Addition to the Muller data request (after the top ask: raw stim recordings + their settings)
> If possible, could you also share spontaneous activity from the same cultures on the MaxOne
> (a few minutes per neuron, with the electrode map and sampling rate)? Averaging each neuron's spikes gives
> its "footprint", and the largest negative signal sits near the axon initial segment
> (Bakkum et al. 2019, Adv Biosyst, doi 10.1002/adbi.201800308). That would let us measure the
> electrode-to-AIS distance for each neuron and test our predicted thresholds against your stimulation data.
> If any of those cultures were stained for ankyrin-G after recording, those images would help too.
