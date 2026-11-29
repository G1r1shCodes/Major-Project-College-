# Kaggle kernel: final EfficientNet-B0 runs, part 2, same pipeline and recipe as part 1:
#   lesion-weighted pooling with lesion supervision (lsc-lesion-w1; the pilot showed pooling adds
#   nothing, this repeats it on the final pipeline), and the mask-input / context experiments
#   B gt_mask, D random_mask, E lesion_only / background_only, seeds 0-2.
import shutil, subprocess, sys
from pathlib import Path

scripts = next(Path("/kaggle/input").rglob("run_jobs.py")).parent
sys.path.insert(0, str(scripts))
from run_jobs import run

RECIPE = "--label-smoothing 0.1"   # the same flags as final-b0 part 1 (chosen on validation)
if RECIPE is None:
    raise SystemExit("RECIPE not set")

jobs = [f"--mode lsc --pool lesion --seg-weight 1 --seed {s}" for s in (0, 1, 2)]
jobs += [f"--mode {m} --seed {s}" for s in (0, 1, 2)
         for m in ("gt_mask", "random_mask", "lesion_only", "background_only")]
run([f"{j} {RECIPE}".strip() for j in jobs], keep_cache=True)

subprocess.run([sys.executable, str(scripts / "analyze_runs.py"), "/kaggle/working/runs",
                "--out", "/kaggle/working/analysis"], check=False)
shutil.rmtree("/kaggle/working/cache", ignore_errors=True)
