# Kaggle kernel: all GPU work that was waiting for a slot, in ONE session, so a single push runs
# it (Kaggle allows only 2 GPU sessions at once). 2 jobs at a time on T4 x2, longest jobs first.
#   DINOv2 ViT-S/14 recipe sweep: whole-image baseline, seed 0, backbone LR 2e-5 / 5e-5 / 1e-4
#       (heads 10x); the recipe with the best VALIDATION macro-F1 is used for all DINOv2 variants.
#   B gt_mask, D random_mask, E lesion_only / background_only: EfficientNet-B0, seeds 0, 1, 2.
import sys
from pathlib import Path

sys.path.insert(0, str(next(Path("/kaggle/input").rglob("run_jobs.py")).parent))
from run_jobs import run

DINO = ("--arch vit_small_patch14_dinov2.lvd142m --img-size 280 --batch 32 "
        "--drop-path 0.1 --backbone-lr-mult 0.1")
SWEEP = [f"--mode image --seed 0 --lr {lr} --run-suffix _lr{lr} {DINO}" for lr in ("2e-4", "5e-4", "1e-3")]
BDE = [f"--mode {m} --seed {s}" for s in (0, 1, 2)
       for m in ("gt_mask", "random_mask", "lesion_only", "background_only")]
run(SWEEP + BDE)
