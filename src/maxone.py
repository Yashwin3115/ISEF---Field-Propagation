"""The MaxWell MaxOne array: layout, chip types, and one-pad stimulation runs.

Every number that is not confirmed by Dr. Muller's lab is a setting with a
stated source, and every result records the settings it used.

Confirmed from MaxWell documents
  pitch 17.5 um; 220 columns x 120 rows = 26,400 electrodes; sensing area
  3.85 x 2.10 mm                                     (MaxOne User Guide v2.1)
  MaxOne pad 8.75 x 12.00 um, platinum black; MaxOne+ pad 11.50 x 11.50 um,
  PEDOT                                              (MaxOne User Guide v2.1)
  well inner diameter 19 mm (PSM) or 32 mm (PLM)     (MaxOne User Guide v2.1)
  impedance at 1 kHz: Pt black 300-600 kOhm, PEDOT 70-150 kOhm
                                                     (Electrical Stimulation Guide v1.0)
  voltage pulses, biphasic, positive phase first, 200 us default phase
                                                     (MaxLab Live manual v25.1)

Assumed until the lab answers (Nov 9 email)
  chip: MaxOne (their 400-600 mV matches its recommended 300-600 mV range)
  pad orientation: 8.75 um along x (the 220-column, 3.85 mm direction)
  medium conductivity 1.5 S/m; fluid depth 3.5 mm (about 1 mL in a 19 mm well)
  well modelled as a 19 x 19 mm square box (side walls insulating plastic)
  return path: one of RETURNS below -- run all of them, report the spread

Geometry
  Array centre at x = y = 0. Substrate at z = 0 (insulating). Fluid fills
  0 < z < depth. Only the stimulating pad and the return are resolved in the
  grid; the other electrodes draw no current (high-impedance amplifiers), so
  their potential is interpolated at their centres.
"""
import numpy as np

from grid import graded_axis, size_report
from fd3d import face_mask
from electrodes import interpolate_at

um, mm = 1e-6, 1e-3

PITCH = 17.5 * um
N_COLS, N_ROWS = 220, 120

CHIPS = {
    "MaxOne":  {"pad_x": 8.75 * um, "pad_y": 12.00 * um, "coating": "platinum black",
                "z_1kHz": (300e3, 600e3), "recommended_mV": (300, 600)},
    "MaxOne+": {"pad_x": 11.50 * um, "pad_y": 11.50 * um, "coating": "PEDOT",
                "z_1kHz": (70e3, 150e3), "recommended_mV": (100, 300)},
    # Ronchi et al. 2019 describe an array with the same electrode count, pitch
    # and sensing area but 5 x 9 um^2 electrodes: probably a chip variant. Kept
    # for the pad-size sensitivity run (plan v16); impedance not reported there,
    # so the MaxOne range is reused (runs/pad_size_sensitivity.py also tries
    # scaling it with area).
    "MaxOne (5x9, Ronchi 2019)": {"pad_x": 5.00 * um, "pad_y": 9.00 * um, "coating": "platinum black",
                                  "z_1kHz": (300e3, 600e3), "recommended_mV": (300, 600)},
    # ---- published chip specifications (Dec 5, item 5); quotes in notes/chip_specs.md
    # Ballini et al. 2014, IEEE JSSC 49(11):2705, the MaxOne's published chip:
    # "electrode areas (9.3 x 5.4 um2)", platinum, pitch 17.5 um, 26,400
    # electrodes over 3.85 x 2.10 mm2 (read at PMC5424881). Orientation of
    # the 9.3 um side is not stated: ASSUMED along y (rows), as the user-guide
    # pad's long side. Impedance not stated there: MaxOne Pt-black range reused.
    "MaxOne (Ballini 2014, 9.3x5.4)": {"pad_x": 5.40 * um, "pad_y": 9.30 * um, "coating": "platinum",
                                       "z_1kHz": (300e3, 600e3), "recommended_mV": (300, 600),
                                       "source": "Ballini et al. 2014 IEEE JSSC 49(11):2705-2719, "
                                                 "doi 10.1109/JSSC.2014.2359219 (PMC5424881)",
                                       "orientation": "assumed: 9.3 um side along y"},
    # Shadmani et al. 2019, IEEE TBME 66(9):2481 (the 2048-channel dual-mode
    # chip of Dragas et al. 2017): "59'760 (= 332 x 180) electrodes of
    # 3 x 7.5 um2 size at a pitch of 13.5 um", sensing area 4.48 x 2.43 mm2;
    # Pt-black impedance "450 kOhm with a phase angle of 55 degrees in the kHz
    # range"; saturation "within a radius of up to 5 electrodes (67.5 um)"
    # (read at PMC6711758). Orientation of the 7.5 um side ASSUMED along y.
    "DualMode (Shadmani 2019, 3x7.5)": {"pad_x": 3.00 * um, "pad_y": 7.50 * um, "coating": "platinum black",
                                        "z_1kHz": (450e3, 450e3), "recommended_mV": None,
                                        "pitch": 13.5 * um, "n_cols": 332, "n_rows": 180,
                                        "measured_saturation_radius_um": 67.5,
                                        "measured_saturation_radius_electrodes": 5,
                                        "source": "Shadmani et al. 2019 IEEE TBME 66(9):2481-2490, "
                                                  "doi 10.1109/TBME.2018.2890530 (PMC6711758)",
                                        "orientation": "assumed: 7.5 um side along y"},
}

# Layout of a chip: the MaxOne layout unless the chip entry gives its own.
def layout(chip=None):
    c = CHIPS.get(chip, {}) if chip else {}
    return c.get("pitch", PITCH), c.get("n_cols", N_COLS), c.get("n_rows", N_ROWS)

# Default chip for NEW runs (item 5): the published small pad. PROVISIONAL is
# NOT changed, so reruns of the provisional-prediction-v1 scripts and their
# committed outputs stay exactly as tagged.
NEW_RUN_CHIP = "MaxOne (Ballini 2014, 9.3x5.4)"

PROVISIONAL = {
    "chip": "MaxOne",
    "sigma_S_per_m": 1.5,
    "depth_m": 3.5 * mm,
    "well_half_width_m": 9.5 * mm,
    "stim_col_row": (110, 60),          # next to the array centre
    "return": "top_plate",
    "anisotropy": None,                 # None = isotropic; or (ax, ay, az) x sigma
    "status": "provisional -- awaiting lab answers (email Nov 9, 2026)",
}

RETURNS = {
    "top_plate":  "fluid surface held at 0 V (a large return above the array); "
                  "side walls insulating",
    "well_wall":  "side walls of the well held at 0 V (a ring return far away); "
                  "fluid surface insulating (air)",
    "periphery":  "a 50 um wide ring on the substrate, 100 um outside the array "
                  "(like the edge reference electrode in Ronchi et al. 2019); "
                  "walls and fluid surface insulating",
}


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------

def electrode_xy(col, row, chip=None):
    """Centre (x, y) of electrode (col, row), array centred at the origin."""
    pitch, nc, nr = layout(chip)
    return ((np.asarray(col) - (nc - 1) / 2) * pitch,
            (np.asarray(row) - (nr - 1) / 2) * pitch)


def all_electrodes(chip=None):
    """(col, row, x, y) for all electrodes (26,400 on the MaxOne), flat arrays."""
    _, nc, nr = layout(chip)
    C, R = np.meshgrid(np.arange(nc), np.arange(nr), indexing="ij")
    X, Y = electrode_xy(C, R, chip)
    return C.ravel(), R.ravel(), X.ravel(), Y.ravel()


def array_extent(chip=None):
    """Half-widths of the array including the pads (x, y)."""
    pitch, nc, nr = layout(chip)
    return nc * pitch / 2, nr * pitch / 2


# --------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------

RING_GAP, RING_WIDTH = 0.1 * mm, 0.05 * mm     # assumed periphery ring


def build_grid(chip, stim_xy, depth, half_width, n_pad=8, growth=1.10,
               h_array=50 * um, h_far=0.5 * mm, ring=False, extra_x_zone=None):
    """Graded grid: about 2 * n_pad cells across the pad's narrow side, growing
    by `growth` per cell, at most h_array over the array (+ 0.2 mm margin),
    at most h_far out to the well walls. ring=True also refines smoothly down
    to RING_WIDTH / 4 * (h_array / 50 um) across the periphery return ring.
    extra_x_zone=(x_lo, x_hi) keeps the array spacing h_array over that x range
    too (used to sample the field beyond the array edge; default None leaves
    the grid exactly as before)."""
    px, py = CHIPS[chip]["pad_x"] / 2, CHIPS[chip]["pad_y"] / 2
    h = min(px, py) / n_pad
    hx = px / max(1, round(px / h))
    hy = py / max(1, round(py / h))
    ax, ay = array_extent(chip)
    m = 0.2 * mm
    zx = [(-ax - m, ax + m, h_array)]
    zy = [(-ay - m, ay + m, h_array)]
    if extra_x_zone is not None:
        zx.append((extra_x_zone[0], extra_x_zone[1], h_array))
    if ring:
        hr = RING_WIDTH / 4 * (h_array / (50 * um))
        for zs, a in [(zx, ax), (zy, ay)]:
            lo, hi = a + RING_GAP, a + RING_GAP + RING_WIDTH
            zs += [(lo, hi, hr, 1 - 1 / growth), (-hi, -lo, hr, 1 - 1 / growth)]
    x = graded_axis(-half_width, half_width, stim_xy[0], hx, px, growth, h_far, zones=zx)
    y = graded_axis(-half_width, half_width, stim_xy[1], hy, py, growth, h_far, zones=zy)
    hz = min(hx, hy)
    z = graded_axis(0.0, depth, 0.0, hz, round(min(px, py) / hz) * hz, growth, h_far)
    return x, y, z


def rectangle_on_substrate(x, y, z, center, wx, wy):
    tx, ty = wx / 2 * (1 + 1e-9), wy / 2 * (1 + 1e-9)
    X, Y = np.meshgrid(x, y, indexing="ij")
    m = np.zeros((len(x), len(y), len(z)), dtype=bool)
    m[:, :, 0] = (np.abs(X - center[0]) <= tx) & (np.abs(Y - center[1]) <= ty)
    return m


def return_mask(kind, x, y, z, chip=None):
    shape = (len(x), len(y), len(z))
    if kind == "top_plate":
        return face_mask(shape, ["z+"])
    if kind == "well_wall":
        return face_mask(shape, ["x-", "x+", "y-", "y+"])
    if kind == "periphery":
        # A node belongs to the ring if its cell (control area) touches the
        # ring. Selecting by node position alone can leave a side of a thin ring
        # with no nodes at all on a coarse grid, i.e. a ring with gaps --
        # a different return path on every grid (found Nov 9, 2026).
        ax, ay = array_extent(chip)
        gap, w = RING_GAP, RING_WIDTH
        def cell_lo_hi(a):
            lo, hi = a.copy(), a.copy()
            lo[1:] = 0.5 * (a[1:] + a[:-1])
            hi[:-1] = 0.5 * (a[1:] + a[:-1])
            return lo, hi
        xl, xh = cell_lo_hi(x)
        yl, yh = cell_lo_hi(y)
        XL, YL = np.meshgrid(xl, yl, indexing="ij")
        XH, YH = np.meshgrid(xh, yh, indexing="ij")
        ox, oy = ax + gap + w, ay + gap + w           # outer edge of the ring
        ix, iy = ax + gap, ay + gap                   # inner edge of the ring
        touches_outer = (XH > -ox) & (XL < ox) & (YH > -oy) & (YL < oy)
        inside_inner = (XL >= -ix) & (XH <= ix) & (YL >= -iy) & (YH <= iy)
        m = np.zeros(shape, dtype=bool)
        m[:, :, 0] = touches_outer & ~inside_inner
        return m
    raise ValueError(f"unknown return {kind!r}; choose from {list(RETURNS)}")


# --------------------------------------------------------------------------
# one stimulation run: transfer field per unit current
# --------------------------------------------------------------------------

def transfer_run(params=None, n_pad=8, growth=1.10, h_array=50 * um, h_far=0.5 * mm,
                 I_test=1e-6, verbose=True):
    """Drive the stimulating pad with I_test (current mode, floating metal pad)
    and return the potential at every electrode per ampere.

    Because the equation is linear, every voltage-mode or time-varying result
    is this field times the actual current (see interface.py).
    """
    from electrodes import stimulate
    p = {**PROVISIONAL, **(params or {})}
    chip = CHIPS[p["chip"]]
    sx, sy = electrode_xy(*p["stim_col_row"], p["chip"])
    x, y, z = build_grid(p["chip"], (sx, sy), p["depth_m"], p["well_half_width_m"],
                         n_pad, growth, h_array, h_far, ring=(p["return"] == "periphery"),
                         extra_x_zone=p.get("extra_x_zone_m"))
    shape = (len(x), len(y), len(z))
    stim = rectangle_on_substrate(x, y, z, (sx, sy), chip["pad_x"], chip["pad_y"])
    ret = return_mask(p["return"], x, y, z, p["chip"])
    if verbose:
        print(f"chip {p['chip']} ({chip['pad_x']/um:.2f} x {chip['pad_y']/um:.2f} um), "
              f"stim pad {p['stim_col_row']}, return '{p['return']}'")
        size_report(x, y, z, n_unknowns=int(np.prod(shape) - ret.sum() - stim.sum() + 1))

    a = p.get("anisotropy")            # (ax, ay, az) multipliers of sigma, or None
    if a is None:
        sigma = np.full(shape, p["sigma_S_per_m"])
    else:
        sigma = tuple(np.full(shape, p["sigma_S_per_m"] * float(f)) for f in a)
    r = stimulate(x, y, z, sigma, stim, "current", I_test, ret,
                  reference=("return",), params=p)

    col, row, ex, ey = all_electrodes(p["chip"])
    pts = np.column_stack([ex, ey, np.zeros_like(ex)])
    Z = interpolate_at(r["phi_rel"], x, y, z, pts) / I_test       # ohms
    dist = np.hypot(ex - sx, ey - sy)
    is_stim = (col == p["stim_col_row"][0]) & (row == p["stim_col_row"][1])
    Z[is_stim] = r["stim_potential_V"] / I_test   # the pad itself: its own potential

    return {
        "params": p,
        "grid": {"n_pad": n_pad, "growth": growth, "h_array_m": h_array, "h_far_m": h_far,
                 "nodes": [len(x), len(y), len(z)], "unknowns": r["solver"]["unknowns"]},
        "solver": r["solver"],
        "R_solution_ohm": r["stim_potential_V"] / I_test,     # pad to return, through the fluid
        "current_check": r["delivered_current_A"] / I_test,   # should be 1
        "return_check": -r["return_current_A"] / I_test,     # should be 1
        "col": col, "row": row, "x": ex, "y": ey, "distance_m": dist,
        "transfer_ohm": Z,                                     # phi_rel per ampere
        "x_grid": x, "y_grid": y, "z_grid": z, "phi_per_A": r["phi_rel"] / I_test,
    }
