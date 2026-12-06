"""Visualization run for the board ("From pulse to spike"). NOT a prediction.

Uses the Aim 3 production set-up unchanged (src/aim3_setup.py): solved MaxOne
field (top-plate return), biphasic 200 us/phase pulse through the interface
circuit, 1 um Mainen-Sejnowski 37 C axon, 2 mm long, 1 um above the chip,
straight over the stimulating pad. Finds this axon's threshold, then runs it at
1.2 x threshold and stores the full V(x, t), plus the field on the chip surface
and on a vertical slice, for figures/board/make_hero.py.

    python runs/hero_pulse_to_spike.py
Output: results/runs/hero_pulse_to_spike/hero.npz, summary.json
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from aim3_setup import (production_field, make_axon, unit_current, profiles, load_criteria, criterion,
                        check_sites, pulse_end_ms, LENGTH, Z0)
from neuron import thresholds
from maxone import um

OUT = ROOT / "results" / "runs" / "hero_pulse_to_spike"
OUT.mkdir(parents=True, exist_ok=True)
N_COMP, DT, T_END, FACTOR = 1000, 0.001, 3.0, 1.2

t0 = time.time()
F = production_field()
print(f"field solved ({F['unknowns']} unknowns) in {time.time() - t0:.0f} s; R_sol {F['R_sol']:.0f} ohm")

Phi, Phi_pt = profiles(F, N_COMP, offsets_um=[0.0], z0=Z0)
iu = unit_current(F, DT, T_END)
crit = load_criteria()
cv = criterion(crit)
axon = make_axon(N_COMP, DT)
sites = check_sites(N_COMP, cv)
until = pulse_end_ms() + cv["window_after_pulse_end_ms"]
th = thresholds(axon, Phi, iu, T_END, sites, amp_max_V=3.0, iterations=11, fire_level_mV=0.0,
                fire_until_ms=until)
th_pt = thresholds(axon, Phi_pt, iu, T_END, sites, amp_max_V=3.0, iterations=11, fire_level_mV=0.0,
                   fire_until_ms=until)
print(f"threshold: solved field {th[0]:.4f} V, point source {th_pt[0]:.4f} V (ratio {th[0] / th_pt[0]:.2f})")

amp = FACTOR * th[0]
Phi_mV = Phi * 1e3


def Ve(s):
    if s >= len(iu) or (iu[s] == 0 and (s == 0 or iu[s - 1] == 0)):
        return None
    return Phi_mV * (amp * iu[s])


rec = axon.run(T_END, Ve_fn=Ve, record=list(range(N_COMP)), n_axons=1)
V = rec["traces"][:, :, 0]                      # (steps, n_comp) mV
t_ms = rec["t_ms"]
keep = slice(4, None, 5)                        # every 5 us
x_um = (np.arange(N_COMP) - (N_COMP - 1) / 2) * (LENGTH / N_COMP) / um

# field per volt of pulse at the peak of the first phase: V/A * peak current per volt
i_peak = float(np.max(np.abs(iu)))
scale_mV = amp * i_peak * 1e3                   # mV per (V/A) at peak, at this amplitude
sx, sy = F["sx"], F["sy"]
half = 180 * um
gx = np.linspace(sx - half, sx + half, 241)
gy = np.linspace(sy - half, sy + half, 241)
zmin = float(F["field"].grid[2][0])
zs = max(zmin, 0.0)
XX, YY = np.meshgrid(gx, gy, indexing="ij")
surf = F["field"](np.column_stack([XX.ravel(), YY.ravel(), np.full(XX.size, zs)])).reshape(XX.shape) * scale_mV
gz = np.linspace(zs, 70 * um, 141)
XZ, ZZ = np.meshgrid(gx, gz, indexing="ij")
slab = F["field"](np.column_stack([XZ.ravel(), np.full(XZ.size, sy), ZZ.ravel()])).reshape(XZ.shape) * scale_mV

fired = bool(np.any(V[:, sites] > 0))
np.savez_compressed(OUT / "hero.npz", V=V[keep].astype(np.float32), t_ms=t_ms[keep], x_um=x_um,
                    iu=iu, t_iu=(np.arange(len(iu)) + 0.5) * DT, amp=amp,
                    surf_mV=surf.astype(np.float32), gx_um=(gx - sx) / um, gy_um=(gy - sy) / um,
                    slab_mV=slab.astype(np.float32), gz_um=gz / um, phi_axon_mV=Phi_mV[:, 0] * amp * i_peak)
s = {"purpose": "visualization only (board figure), not a prediction", "threshold_V": float(th[0]),
     "threshold_point_source_V": float(th_pt[0]), "ratio": float(th[0] / th_pt[0]), "factor": FACTOR,
     "amplitude_V": float(amp), "fired_at_500um": fired, "peak_current_uA": i_peak * amp * 1e6,
     "R_sol_ohm": F["R_sol"], "unknowns": F["unknowns"], "n_comp": N_COMP, "dt_ms": DT,
     "runtime_s": round(time.time() - t0)}
(OUT / "summary.json").write_text(json.dumps(s, indent=2))
print(json.dumps(s, indent=2))
