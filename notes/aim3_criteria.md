# Aim 3 activation criterion (aim3-criteria-v1)

Fixed before any new Aim 3 run (Hub #5, Nov 30, 2026). The machine-readable copy is `notes/aim3_criteria.json`, which the scripts read. This file and the JSON are committed and tagged `aim3-criteria-v1` before the #1, #3, #4 and #5 runs. Neither may change after the tag; a change is a new version under a new tag. The same criterion is used for any future Kolber or Mena neuron analysis.

## Primary criterion: a propagated action potential
An axon is **activated** by a pulse if its membrane potential rises above **0 mV**:
- **where:** at a compartment **at least 500 µm along the axon** from the compartment nearest the stimulating pad. This is checked in each direction the axon extends that far. For a neuron-like axon (soma, initial segment, axon), it is checked 500 µm down the axon from the soma end.
- **when:** at any time from pulse onset until **2.0 ms after the end of the last phase**.

**Why these values:**
- 0 mV is crossed only by a regenerative spike, never by the passive response to the pulse.
- 500 µm is far enough that the field there is negligible. The potential falls as about 1/r, so at 500 µm it is about 1/30 of its value at 15 µm. A crossing there means the spike propagated.
- The window covers propagation over 500 µm at the slowest conduction in the model (≥ 0.5 m/s gives ≤ 1 ms), with margin.

## Threshold search
- **Method:** bisection on the pulse amplitude, keeping the pulse shape, from 0 to 3.0 V, with 11 iterations (1.5 mV resolution). The threshold is the upper end of the final bracket.
- **No activation:** if 3.0 V does not activate the axon, the threshold is reported as "> 3 V".
- **Block check (new in v1):** after the search, the axon is run at 1.5 × threshold. If it is not activated there, the threshold is flagged as non-monotonic.

## Sensitivity (reported, never used to choose a result)
- **Crossing level:** −20 mV and +20 mV, same site and window.
- **Local only:** 0 mV at the compartment nearest the pad, with no propagation required.
- **Window:** 1.5 ms and 2.5 ms after the pulse ends.

For each alternative, the report gives the threshold change at the representative positions and the change in the 3.7× point-source figure.

## What the existing results used
The Nov 10–26 Aim 3 results already used a propagated criterion at 0 mV and 500 µm:
- **`runs/aim3_activation.py`:** compartments 500 µm on either side of the axon centre (over the pad), within 3 ms. The pulse starts at 0.1 ms, so this is 2.5 ms after a 200 µs-per-phase pulse ends.
- **`runs/aim3_maps.py`:** 500 µm down the axon from the soma end, within 2 ms (1.5 ms after the pulse ends).

Neither had the block check. The v1 criterion differs from them only in the window (2.0 ms) and the block check. The sensitivity run reports whether that changes any existing number.
