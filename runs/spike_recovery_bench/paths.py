"""Import first. Finds the data and works in results/runs/spike_recovery_bench/.
MENA_DIR: folder with Mena's Data.mat and Art0.mat (default data/mena_data).
SOMECK_MAT: s_full_dataset.mat from zenodo 8286842 (default data/someck/)."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
MENA = str(Path(os.environ.get("MENA_DIR", ROOT / "data" / "mena_data")).resolve() / "Data.mat")
SOMECK = str(Path(os.environ.get("SOMECK_MAT", ROOT / "data" / "someck" / "s_full_dataset.mat")).resolve())
OUT = ROOT / "results" / "runs" / "spike_recovery_bench"
(OUT / "out").mkdir(parents=True, exist_ok=True); (OUT / "inj").mkdir(exist_ok=True)
os.chdir(OUT)
