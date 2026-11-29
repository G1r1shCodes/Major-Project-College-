# Kaggle kernel: training-recipe tuning for the whole-image baseline (EfficientNet-B0), on the
# EXIF-fixed pipeline, seeds 0, 1, 2. The recipe is chosen on VALIDATION macro-F1 only and then
# used for EVERY variant (image, lsc, gt_mask, ...), so the comparison stays fair. The winning
# configuration's three runs double as the final Experiment A.
#   base    current recipe
#   ls01    + label smoothing 0.1
#   strong  + rotation / stronger colour jitter / blur
#   la      + logit-adjusted loss (class imbalance)
#   384     + 384 px input (small lesions)
import sys
from pathlib import Path

sys.path.insert(0, str(next(Path("/kaggle/input").rglob("run_jobs.py")).parent))
from run_jobs import run

CONFIGS = {
    "384": "--img-size 384",          # longest jobs first
    "base": "",
    "ls01": "--label-smoothing 0.1",
    "strong": "--aug strong",
    "la": "--loss la",
}
jobs = []
for name, extra in CONFIGS.items():
    for s in (0, 1, 2):
        jobs.append(f"--mode image --seed {s} {extra} --run-suffix _{name}".replace("  ", " "))
run(jobs)
