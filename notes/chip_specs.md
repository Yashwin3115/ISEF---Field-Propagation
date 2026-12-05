# Published chip specifications (Dec 5, item 5)

Read on Dec 5, 2026 from the open-access author manuscripts on PubMed Central. Specs are as published; any orientation not stated is marked ASSUMED.

| chip key in `src/maxone.py` | electrode | pitch | electrodes | sensing area | coating | impedance | source |
|---|---|---|---|---|---|---|---|
| `MaxOne` (user guide, provisional) | 8.75 × 12.00 µm | 17.5 µm | 220 × 120 = 26,400 | 3.85 × 2.10 mm | Pt black | 300–600 kΩ at 1 kHz | MaxOne User Guide v2.1 |
| `MaxOne (Ballini 2014, 9.3x5.4)` | 9.3 × 5.4 µm (passivation opening) | 17.5 µm | 26,400 | 3.85 × 2.10 mm | platinum | not stated; the MaxOne range is reused | Ballini et al. 2014, IEEE JSSC 49(11):2705, doi 10.1109/JSSC.2014.2359219, PMC5424881 (Sec. VI.C, II.B) |
| `DualMode (Shadmani 2019, 3x7.5)` | 3 × 7.5 µm | 13.5 µm | 332 × 180 = 59,760 | 4.48 × 2.43 mm | Pt black | 450 kΩ, phase 55° ("kHz range") | Shadmani et al. 2019, IEEE TBME 66(9):2481, doi 10.1109/TBME.2018.2890530, PMC6711758 (Sec. II, IV) |

Shadmani 2019 also reports a measured saturation radius of up to 5 electrodes (67.5 µm) from the stimulation site (Fig. 10 caption). That number is the comparison for item 17.

ASSUMED: the long side of each pad lies along y (rows), the same as the user-guide pad. The papers do not state this.

Not read: Dragas et al. 2017 (PMC5447818; PMC showed a browser check) and Müller et al. 2015 Lab Chip (HTTP 403). The dual-mode chip numbers above come from Shadmani 2019, which describes the same chip.

**Default for NEW runs:** `maxone.NEW_RUN_CHIP` is the published small pad (Ballini 2014, 9.3 × 5.4 µm). `maxone.PROVISIONAL` is unchanged (`MaxOne`, 8.75 × 12 µm). The provisional-prediction-v1 scripts and their committed outputs are therefore untouched; `tests/test_chip_specs.py` checks this against the tag.
