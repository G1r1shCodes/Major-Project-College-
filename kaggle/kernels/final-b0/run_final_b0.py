# Kaggle kernel: final EfficientNet-B0 runs, part 1 (the main claim), on the final pipeline (EXIF
# fix, FastHue, RAM preload) with the recipe chosen on VALIDATION by the recipe-tuning run.
# Jobs in priority order, so if the time budget runs out the claim and its control come first:
#   1. reference lsc-gap-w0, lesion supervision lsc-gap-w1, random-mask control
#      lsc-gap-w1-random (the pilot had this control only with lesion pooling), seeds 0-2
#   2. seeds 3-4 for those three arms and the whole-image baseline (the pilot effect is about two
#      seed standard deviations, so 5 seeds make it testable)
# Whole-image seeds 0-2 are the winning recipe-tuning runs. Part 2 (final-b0-extra) has the
# pooling ablation and the mask-input / context controls.
import shutil, subprocess, sys
from pathlib import Path

scripts = next(Path("/kaggle/input").rglob("run_jobs.py")).parent
sys.path.insert(0, str(scripts))
from run_jobs import run

# Chosen on validation by the recipe-tuning run (2026-11-28): label smoothing 0.1 raised validation
# macro-F1 from 64.21 to 67.02 (+2.81, positive on all 3 seeds); 384 px (+0.82), logit adjustment
# (+1.25) and strong augmentation (+0.21) were weaker, and their combinations were not tested.
RECIPE = "--label-smoothing 0.1"
if RECIPE is None:
    raise SystemExit("RECIPE not set")

GAP0 = "--mode lsc --pool gap --seg-weight 0"
GAP1 = "--mode lsc --pool gap --seg-weight 1"
RND1 = "--mode lsc --pool gap --seg-weight 1 --mask-source random"
jobs = [f"{v} --seed {s}" for s in (0, 1, 2) for v in (GAP0, GAP1, RND1)]
jobs += [f"{v} --seed {s}" for s in (3, 4) for v in ("--mode image", GAP0, GAP1, RND1)]
run([f"{j} {RECIPE}".strip() for j in jobs], keep_cache=True)

subprocess.run([sys.executable, str(scripts / "analyze_runs.py"), "/kaggle/working/runs",
                "--out", "/kaggle/working/analysis"], check=False)
shutil.rmtree("/kaggle/working/cache", ignore_errors=True)   # keep the saved output small
