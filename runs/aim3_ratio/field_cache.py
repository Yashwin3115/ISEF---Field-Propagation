"""Run first: solves the production field once (about 40 s) and saves it as F.pkl beside the scripts."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from aim3_setup import production_field
pickle.dump(production_field(), open('F.pkl','wb'))
