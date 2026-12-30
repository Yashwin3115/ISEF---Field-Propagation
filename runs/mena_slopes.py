"""Artifact per uA on all 512 pads.   python runs/mena_slopes.py DIR OUTDIR"""
import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from mena_falloff_causes import line, LOW, HIGH, T0, electrode_coords
d = loadmat(sys.argv[1] + "/Data.mat", variable_names=["Art", "listAmps"]); A = np.asarray(d["Art"], float)[:, :, T0]; I = d["listAmps"].ravel()
xy = electrode_coords() * 1e6; l, ls, _ = line(A[LOW], I[LOW]); h, hs, _ = line(A[HIGH], I[HIGH])
np.savez(Path(sys.argv[2]) / "slopes.npz", xy=xy, D=np.hypot(*(xy - xy[403]).T), low=l, low_se=ls, high=h, high_se=hs)
