Run inside this folder: `python field_cache.py`, then `python sweep.py -1 1` (one change at a time),
`python sweep.py 0 3`, `1 3`, `2 3` (400 neurons, three parts at once), `python rule.py`, `python epi.py`,
`python extra.py`, `python ana.py`, `python grid_check.py 8|16|28|bem`.
Myelinated fiber: `cd mrg && nrnivmodl && python m1.py 5.78` (also 25, 635; `check` for the speed test). Needs `pip install neuron numba`.
AXNODE.mod is McIntyre, Richardson and Grill's own file (ModelDB 3810). Outputs land here; saved copies are in results/runs/aim3_ratio.
`figures.py` draws the three figures and writes to figures/board/ratio.
