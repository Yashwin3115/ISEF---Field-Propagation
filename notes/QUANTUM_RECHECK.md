# Quantum re-check: corrected numbers (Dec 26, 2026)

SIMULATED and EXPLORATORY. Run after the original early-December quantum results. The old notes, code and result files keep their original numbers as a record; each old note now points here. Use the numbers below, not the old ones.

## Old number, corrected number
| Quantity | Early December | Corrected | Why |
|---|---|---|---|
| Axon's peak field at 10 um | 20.7 to 21.9 pT | 15.0 pT | the axon's return currents in the fluid were left out |
| Stimuli to see one axon (SNR 5) | 215,000 (also 13,160 in an earlier run) | actual 2016 diamond, one readout: about 1.4 billion; same diamond, pixel readout: 2.6 million; best diamond case: about 15,100 | the old figure used a large diamond's noise at a single point |
| Artifact, magnetic vs electrode at 20 um | 3.4x vs 1,121x | raw vs raw: 2,454 to 4,521x magnetic vs 1,121x electrode | 3.4x was after calibration, 1,121x was raw; with the 15 pT field, 3.4x becomes about 5x |

## Headline
1. **Artifact: a real improvement.** Stimulate with a small disk and a ring return around it, with the two feed lines stacked. By Ampere's law the pulse's magnetic field below the chip cancels, while the axon's does not. With 0.2 um random build error and the sensor 5 um down, the artifact is about 2.7x one spike at 20 um (electrode, same pad: 77x) and 0.47x at 50 um (electrode: 2.2x). It needs no direction trick, so it also works when the axon runs straight out from the pad, where the direction trick fails.
2. **Noise: better, but electrodes still win.** Best single-axon case: about 15,000 stimuli (old figure 215,000), still 1 to 2 for an electrode.
3. **Bundles are the realistic target.** 100 axons with 0.3 ms timing spread: about 460 to 560 stimuli (about 1 minute at 10 Hz). Perfectly in step: about 5 to 60.

## Corrections to the existing quantum numbers
- **Axon field is weaker.** The old model left out the axon's return currents in the fluid. With them (exact half-space formula, checked against a direct surface integral to 7 digits) the peak at 10 um is 15.0 pT, not 22.
- **The 215,000 figure assumed a sensor nobody can build.** 15 pT/rtHz came from a 13 x 200 x 2000 um diamond but was applied to a single point. Noise gets worse as the sensor shrinks. The actual 2016 device, one readout: about 1.4 billion stimuli. The same diamond with pixel readout and a matched filter: 2.6 million.
- **"3.4x vs 1,121x" is not like for like.** 3.4x is after calibration on 100 pulses; 1,121x is raw. Give the electrode the same noise-limited calibration and it reaches about 0.006x (if its amplifier does not saturate and the artifact repeats exactly). Raw vs raw at 20 um was 1,121 electric vs 2,454 to 4,521 magnetic. With the 15 pT field, 3.4x becomes about 5x.

## Sensors: stimuli needed for SNR 5
| Sensor | One axon | 100 axons, 0.3 ms spread |
|---|---|---|
| Electrode, one pad (50 nV/rtHz assumed) | 1.4 | 1 |
| Diamond 2015, echo mode, 5 um | 15,100 | 562 |
| Diamond 2024 grade, 5 um | 321,000 | 461 |
| SQUID microscope, 250 um loop, 100 um | 1.1 million | 458 |
| Diamond 2016 grade, 5 um | 2.6 million | 4,050 |
| Atomic magnetometer, best case (10 fT, 1 mm; my assumption) | 370 million | 38,200 |
| TMR 2026 (68 pT/rtHz) | 444 million | 462,000 |
| Silicon carbide 2016 | 5.6 billion | 8.6 million |
| hBN foil | 310 billion | 4.6 billion |
| EYFP protein | 3e18 | 2e16 |

Not scored: quantum dots (a 2013 theory paper predicts about 15% brightness change per spike; I found no working neuron recording), Rydberg atoms (glass or sapphire cell with 3 mm walls, response measured around 1 to 100 Hz: too slow and too far).

## Saline tank
100 uA gives about 0.7 nT at 30 mm. A TMR9001-class chip (150 pT/rtHz at 1 Hz) would reach SNR about 7 in 60 s, ignoring mains hum and room noise. It would test the PULSE's field and the ring-cancelling idea, not neuron detection. DigiKey lists the TMR9001 as no longer available; the TMR9082 was $489 (page copy from Oct 13). Not in the approved Research Plan.

## Assumptions and limits
- Diamond rows assume every pixel is read separately and noise averages as 1/sqrt(volume). The 2015 demo used 25 kW/cm2 of laser light: heating and light damage to cells are not modelled and could rule it out.
- The axon sits on the diamond or 1 to 10 um from it, so this means electrodes patterned on diamond, not a stock MaxOne.
- Ring pad: uniform current on each metal part, 0.2 um random offset, straight 1.2 mm feed. A ring wired from one side only is not covered. Firing thresholds 1.3 to 1.7 uA (current-controlled 200 us per phase), so they differ from the 9.33 uA peak of the voltage pulse in the earlier work.
- Axon: the earlier uniform 1 um axon, not the newer one with an initial segment.
- I found no prior paper on this ring layout for magnetic sensing, but the search was short. Do not call it new yet.

## Sources
Barry 2016 (PNAS 113:14133); Wolf 2015 (arXiv 1411.6553); Barry 2024 (arXiv 2305.06269); Simin 2016 SiC (arXiv 1511.04663); hBN foils (arXiv 2611.41751); EYFP qubit (PMC12408351); TMR 2026 (PMC13545272); TMR 2024 (arXiv 2406.15411); GMR rat recordings (bioRxiv 2023.06.30.547194); SQUID microscope (OSTI 20722208); frog nerve OPM (arXiv 1601.03273); Rydberg (arXiv 2603.23751); quantum dots (Marshall & Schnitzer 2013, ACS Nano).

## Code and files
Code: `runs/quantum_recheck/`. Results: `results/runs/quantum_recheck/`. Needs numba as well as the usual packages (`pip install numba`).

Run from the repo folder, in this order:

```
python runs/quantum_recheck/t1.py       # axon field, checked against a direct integral
python runs/quantum_recheck/kern.py     # sensor response (48 MB file, not in git)
python runs/quantum_recheck/score.py    # sensor table, scores.json (can take over 7 minutes)
python runs/quantum_recheck/echo.py     # diamond echo mode, printed (saved as echo.out)
python runs/quantum_recheck/silent.py   # pad shapes, silent.json
python runs/quantum_recheck/thr.py mono # firing threshold; also run with a, b and c
python runs/quantum_recheck/final.py    # artifact ratios, silent_final.json
python runs/quantum_recheck/fig.py      # figure
```

Dec 29: everything was re-run from this folder and gave the same numbers, with one fix. The first saved scores.json had the diamond echo rows from a wrong echo time (100 us). The file here was regenerated with the right one (50 us) and agrees with echo.out.
