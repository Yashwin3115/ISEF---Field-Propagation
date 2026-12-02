# Phantom pass criteria (fixed BEFORE any measurement)

Written Nov 15, 2026; Rule 3 added Nov 16, 2026; amendments A1-A5 and the v1.1 tolerances added
Dec 2, 2026 (all before any measurement). Committed under the same git tag as the blind
predictions (`phantom-prediction-v1`). The numbers these rules use are the
constants in `src/phantom_criteria.py` (RULES). `runs/phantom_predict.py`
resolves them for the measured geometry into `pass_criteria.json` next to the
predictions (and records this file's SHA-256 there); `runs/phantom_compare.py`
only applies them. Nothing in this file may change after the tag.

## Words
- **Reading:** one row of the measurements CSV: the plateau of N averaged
  traces at one position, in one layout, under one referencing condition, in
  one session.
- **Averaged reading (A2, Dec 2):** before Rules 1-3 are applied, all
  readings of the same (layout, referencing condition, solution, position)
  are averaged into ONE reading (as V·σ/I, so repeats at other currents,
  pulse widths or sessions in the same saline average correctly; converted
  back at the mean current and conductivity). The solution is the
  `solution` column of the sessions CSV (a session without one is its own
  solution). n in Rules 1-3 counts averaged readings, i.e. positions, not
  raw rows. The averaged reading's noise term is the quadrature sum of the
  rms noise floor / √n and the standard error of the repeats (SD / √n), so
  the spread between repeats is carried into its band. The paired checks
  below (A − B, reciprocity, linearity, the two salines, the layout ratios)
  and the decay-exponent bootstrap keep using the individual readings.
- **Band:** the committed 95% prediction band for that reading. It comes from
  a Monte Carlo over the measured inputs (probe position and height, electrode
  diameter, reference-wire position) with the grid uncertainty drawn in the
  same samples.
- **Covered:** the reading lies inside its band after the band is widened by
  what was measured on the day: each half-width in quadrature with
  2·sqrt(u_sigma² + u_I² + u_gain²)·|V_pred|, then by 2 × the reading's
  noise floor (from `runs/scope_plateau.py`, quantization included).
- **k_min(n):** the smallest number of covered readings out of n that is
  still consistent with a true 95% band: the largest k with
  P(X ≥ k | n, 0.95) ≥ 0.95 (binomial). Examples: 11 of 13; 23 of 26.
- **Simple model:** the model the full model is tested against.
  - Distance series (A3, Dec 2): Rules 2 and 3 give a verdict ONLY against
    the fairest point source: the "referenced" formula, the same point source
    minus its own value at the reference wire (half space for a disk in a
    plate, full space for a post). The plan's control I/(4πσr), the other
    point-source formulas and the equipotential disk are reported
    descriptively (errors, closer fraction, p), with no verdict.
  - Uniform-current disk (A4, Dec 2): a disk of radius a on the insulating
    plane carrying a uniform current density I/(πa²) (each element a point
    source on the plane; on its axis V(z) = I/(πσa²)·(√(a²+z²) − z)). It is a
    new simple model beside the equipotential disk (which is kept). It gets a
    Rule 2/3 verdict only if, at commit time, it has 3 or more discriminating
    positions NEAR the electrode (within 1.5 disk radii); otherwise it is
    labelled descriptive in `pass_criteria.json`. Each simple model's
    `role` ("verdict" or "descriptive") is written there before any data
    exist.
  - Plate ratio: "exactly 2 at every distance".
  - Return ratios: "exactly 1 at every distance" (no dependence on where the
    return electrode is).
  - Part 7: "no interface" (the ratio a uniform medium would give at the same
    four points).
- **Discriminating position:** a position where, at commit time, the simple
  model's prediction lies outside the full model's band widened by the
  expected measurement uncertainty. These positions are listed in
  `pass_criteria.json` before any data exist.

## Rule 1: does the full model pass?
For each layout and referencing condition, with repeats averaged (A2): the
full model **passes** if at least k_min(n) of its n averaged readings are
covered. Derived ratios use the same rule on their own committed bands.

## Rule 2: does the simple model fail?
Applied only to the verdict-bearing simple models (A3, A4). Only averaged
readings at the simple model's discriminating positions count. The simple
model **fails** if the full model is closer to the data in at least
75% of those readings and, when there are 6 or more of them, a one-sided
paired Wilcoxon signed-rank test on the absolute errors gives p < 0.05.
If a simple model has fewer than 3 discriminating positions in a layout, the
layout is declared **not able to test it**. That is decided at commit time.

## Rule 3: near the electrode and far from it are judged separately
The hypothesis says the improvement is concentrated nearest the electrode.
So Rule 2 is applied three times for each verdict-bearing simple model: on all its
discriminating positions, on those **near** the electrode (within 1.5 disk
radii of the disk centre: the finite-electrode test), and on those **far**
from it (the tank and return test). Each of the two zones needs 3 or more
discriminating positions of its own, or it is declared not able to test the
model. A result that holds only far from the electrode is reported as
support for the tank and return model, not for the finite-electrode model.

## The four outcomes (all reported as they fall)
| Full model | Simple model | Stated result |
|---|---|---|
| passes | fails | The hypothesis is supported in this experiment. |
| passes | does not fail | The experiment could not tell the models apart. |
| passes | not testable | The full model is consistent with the data; no comparison is claimed. |
| does not pass | (any) | The full model is rejected here. Reported as a failed blind prediction. |

A later refit (for example an adjusted geometry) is allowed only as a
separate result labelled "fitted", shown beside the blind result, never in
its place.

## Checks with no model input
- **Reciprocity** (any layout): swapping the driven pair and the measured
  pair changes V/I by no more than sqrt(0.02² + (2·√2·noise/|V|)²).
- **A − B difference:** covered by its band (Rule 1), and its spread across
  positions within a session is no more than
  sqrt(0.02² + (2·√2·2·noise/|V_A − V_B|)²). The prediction is zero spread.
- **Two saline concentrations:** for the same layout, position and condition,
  (V·σ/I) in the two salines has ratio 1 within the committed repositioning
  band widened by both sessions' uncertainties (Rule 1 on those ratios).
- **Linearity:** V/I at two currents agrees within the two readings' bands.

## Part 7
The full model **passes** if the measured gradient ratio lies inside the
committed band (positions and grid), corrected to the measured
conductivities and widened by the session's noise and conductivity
uncertainties. "No interface" **fails** if its ratio lies outside the
measured ratio's band of the same width. The gap between the
finite-spacing slope prediction (the slope between two probe points a
finite distance apart, as measured; A5) and the ideal ratio σ_out/σ_in is reported
separately and is not a pass condition.

## Interface (separate tag, `phantom-interface-prediction-v1`)
The pulse-transient prediction is made from the impedance sweep alone and
tagged before any pulse trace is opened. The verdict is on the plateau
**droop only** (A1, Dec 2): it **passes** if the measured droop lies inside
its committed band widened by twice the measured droop's own noise. The rise
time is reported descriptively, as its value or "not resolved" (within 3
sample intervals of the scope), with no verdict.

## v1.1 tolerances on the on-the-day inputs (Dec 2)
`phantom-prediction-v1` is tagged from the dry measurements plus the PLANNED
fill depth, return and reference wire positions and exposed heights, and
probe tip height. Each of these has a tolerance, written to
`pass_criteria.json` (`v1_1_tolerances`) by `runs/phantom_predict.py`. If a
value measured on the day differs from the planned one by more than its
tolerance, the prediction is rerun with the measured value and tagged
`phantom-prediction-v1.1` BEFORE the first reading.
- **Definition:** the input change that moves any committed Part 6
  prediction (G_A or G_B at any position, or the A − B difference, in any
  layout) by 10% of that reading's committed band half-width. Computed by
  central differences on grid x4 (re-solved for fill depth and the return
  wire; read off the same solution for the reference wire and the tip
  height), against the committed bands; `runs/phantom_tolerances.py`
  repeats it on other grids to show x4 is adequate.
- **Rounding:** down to 0.5 mm. Both the computed and the rounded value are
  recorded. A rounded value of 0 means any measurable change triggers the
  rerun.
- **Inputs:** fill depth; return wire x, y, exposed bottom and top heights
  (wire returns only); reference wire x, y, exposed bottom and top heights;
  probe tip height (whole tip shifted).
- **Not tolerance inputs:** conductivity, temperature and pH. They enter
  through V = I·G/σ at compare time.

## What is not a pass condition
The decay exponent, RMSE values, the descriptive simple models (A3), the
interface rise time (A1) and figures are descriptive. They are reported, but
no verdict depends on them.
