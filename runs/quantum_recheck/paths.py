"""Finds the repo's src/ and runs/, and works in results/runs/quantum_recheck/.
Import this first in every script here."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "runs")]
OUT = ROOT / "results" / "runs" / "quantum_recheck"
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(OUT)
