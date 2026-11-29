# Kaggle kernel: proposed lesion-supervised classifier (lsc) ablations, seeds 0, 1, 2.
# Runs 2 jobs in parallel on T4 x2 via run_jobs.py.
import sys
from pathlib import Path

sys.path.insert(0, str(next(Path("/kaggle/input").rglob("run_jobs.py")).parent))
from run_jobs import run

VARIANTS = [
    "--mode lsc --pool gap --seg-weight 0",                          # sanity: == baseline
    "--mode lsc --pool gap --seg-weight 1",                          # auxiliary lesion loss only
    "--mode lsc --pool lesion --seg-weight 0",                       # attention, no mask supervision
    "--mode lsc --pool lesion --seg-weight 1",                       # full proposed model
    "--mode lsc --pool lesion --seg-weight 1 --mask-source random",  # control: wrong masks
]
run([f"{v} --seed {s}" for s in (0, 1, 2) for v in VARIANTS])
