"""Item 18 (Dec 5): the Kolber lab's Axion CytoView MEA 48 well, for a
normalized stimulus-artifact prediction.

Per the coordinator's brief: 16 PEDOT electrodes, 50 um diameter, in a
4 x 4 grid at 350 um pitch, one well ~5.3 mm across holding 400 uL, with
voltage-controlled stimulation. Nothing from the plate's own drawings has
been read yet.

Model (all ASSUMED until the plate schematic arrives):
  - the round well is modelled as a square box of equal area (side
    sqrt(pi) x 2.65 mm = 4.70 mm), with insulating side walls and floor;
    the fluid surface is insulating (air);
  - fluid height = volume / area = 400 uL / 22.1 mm^2 = 18.1 mm;
  - electrodes are square pads of equal area to the 50 um disk (44.3 um
    side). Only the stimulating pad and the return are resolved; the
    recording pads draw no current (high-impedance inputs);
  - sigma 1.5 S/m. The normalized pattern does not depend on it.
  - THE GROUND / RETURN is unknown (positions pending the plate schematic).
    Candidates: the side wall (a ring), and a small ground pad on the floor
    at each of 8 positions around the array (4 sides, 4 corners, 1.9 mm from
    the well centre). The prediction is a BAND over the candidates.
Voltage control: the artifact's amplitude depends on the interface and on
the source, which are unknown, so only the NORMALIZED pattern is predicted:
the 15 recording electrodes' potentials divided by their largest.
"""
import numpy as np

from grid import graded_axis
from fd3d import face_mask
from electrodes import stimulate, interpolate_at

um, mm = 1e-6, 1e-3
KOLBER = {"n_side": 4, "pitch_m": 350 * um, "electrode_diameter_m": 50 * um, "well_diameter_m": 5.3 * mm,
          "volume_m3": 400e-9, "coating": "PEDOT", "stimulation": "voltage-controlled",
          "sigma_S_per_m": 1.5, "ground_positions": None,
          "ground_note": "REQUIRED: from the plate schematic; until then the band over GROUND_CANDIDATES"}
SIDE = float(np.sqrt(np.pi) * KOLBER["well_diameter_m"] / 2)
HEIGHT = float(KOLBER["volume_m3"] / (np.pi * (KOLBER["well_diameter_m"] / 2) ** 2))
PAD = float(np.sqrt(np.pi) * KOLBER["electrode_diameter_m"] / 2)
GROUND_PAD = 100 * um
_R = 1.9 * mm
GROUND_CANDIDATES = {"side wall": None,
                     **{f"floor pad {nm}": (_R * np.cos(a), _R * np.sin(a))
                        for nm, a in zip(["+x", "+x+y", "+y", "-x+y", "-x", "-x-y", "-y", "+x-y"],
                                         np.radians(np.arange(0, 360, 45)))}}


def electrode_xy():
    k = (np.arange(KOLBER["n_side"]) - (KOLBER["n_side"] - 1) / 2) * KOLBER["pitch_m"]
    X, Y = np.meshgrid(k, k, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel()])


def _mask_rect(x, y, z, c, w):
    X, Y = np.meshgrid(x, y, indexing="ij")
    m = np.zeros((len(x), len(y), len(z)), bool)
    m[:, :, 0] = (np.abs(X - c[0]) <= w / 2 * (1 + 1e-9)) & (np.abs(Y - c[1]) <= w / 2 * (1 + 1e-9))
    return m


def solve_well(stim_index, ground, quick=False):
    """Potential per ampere at the 16 electrode centres for one stimulating
    electrode and one ground candidate. Returns (phi (16,), R_solution)."""
    E = electrode_xy()
    s = E[stim_index]
    n_pad = 2 if quick else 4
    h = PAD / 2 / n_pad
    zones_x = [(-0.7 * mm, 0.7 * mm, 25 * um if quick else 12 * um)]
    if ground is not None and ground != "side wall":
        g = GROUND_CANDIDATES[ground]
        zx = zones_x + [(g[0] - 0.1 * mm, g[0] + 0.1 * mm, 25 * um)]
        zy = zones_x + [(g[1] - 0.1 * mm, g[1] + 0.1 * mm, 25 * um)]
    else:
        zx = zy = zones_x
    hf = 0.4 * mm if quick else 0.2 * mm
    x = graded_axis(-SIDE / 2, SIDE / 2, s[0], h, PAD / 2, 1.25 if quick else 1.15, hf, zones=zx)
    y = graded_axis(-SIDE / 2, SIDE / 2, s[1], h, PAD / 2, 1.25 if quick else 1.15, hf, zones=zy)
    z = graded_axis(0.0, HEIGHT, 0.0, h, PAD / 2, 1.25 if quick else 1.15, 1.0 * mm)
    shape = (len(x), len(y), len(z))
    stim = _mask_rect(x, y, z, s, PAD)
    if ground == "side wall":
        ret = face_mask(shape, ["x-", "x+", "y-", "y+"])
    else:
        ret = _mask_rect(x, y, z, GROUND_CANDIDATES[ground], GROUND_PAD)
        if not ret.any():
            raise ValueError("ground pad not resolved on the grid")
    sig = np.full(shape, KOLBER["sigma_S_per_m"])
    r = stimulate(x, y, z, sig, stim, "current", 1e-6, ret, reference=("return",))
    pts = np.column_stack([E[:, 0], E[:, 1], np.zeros(len(E))])
    phi = interpolate_at(r["phi_rel"], x, y, z, pts) / 1e-6
    phi[stim_index] = r["stim_potential_V"] / 1e-6
    return phi, r["stim_potential_V"] / 1e-6


def normalized_pattern(phi, stim_index):
    rec = np.delete(np.arange(len(phi)), stim_index)
    v = phi[rec]
    return rec, v / np.max(np.abs(v))
