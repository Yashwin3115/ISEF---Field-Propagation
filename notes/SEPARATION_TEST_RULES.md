# Rules for telling a tissue layer from 1/r² (written Dec 30, 2026, before running these tests)

Exploratory: the recordings were already seen, and earlier fits on them are in RETINA_FALLOFF.md. So these rules stop us from choosing the rule after the result; they don't make this a blind test.

**Same handling for every model.** The far constant is removed the same way in the data and in every model: subtract the mean of all pads beyond 900 µm. Then one size factor is fitted. Models: 1/r, 1/r², 1/r^p (p fitted), tissue layer (thickness and conductivity fitted), tissue layer at the published 17 ohm m and our chosen 0.2 mm (nothing fitted).
**Data:** artifact per µA on each pad, low currents (0.28 to 1.01 µA) and high currents (1.1 to 2.9 µA), pads within 600 µm. Pad-to-pad spread allowed: 30%.

- **A. Local power against distance.** Local power between neighbouring distance rings, with 95% intervals from resampling pads. A model is *rejected* if it falls outside the interval in 2 or more ring steps in both current ranges. *Curvature is seen* only if the outer power (160 to 400 µm) minus the inner power (60 to 160 µm) has a 95% interval above 0 in both ranges.
- **B. Whole stimulating pads held out.** Only possible if the files have more than one stimulating pad with raw data. Otherwise: not testable.
- **C. Signed pairwise differences.** All pad pairs, sectors held out, same weights for every model. One model *beats* another only if the 95% interval (resampling pads) of the error difference excludes 0 in both current ranges.
- **D. Thickness and conductivity map.** The pair is *identified* only if the 95% region spans less than a factor of 2 in both.
- **E. Direction and position.** Residuals from the tissue layer and from 1/r^p. A pattern *counts* only if p < 0.05 in both current ranges (shuffling pads within distance rings).
- **Overall.** We say the data *separate* tissue from a power law only if A rejects one and not the other, or C has one beating the other. Otherwise: the data can't separate them.
- **Power check.** Simulate recordings from each model with the same pads and spread, and report how often a fit picks the right one by an AIC gap of 6 or more.
Wed Dec 30 08:24:03 UTC 2026
