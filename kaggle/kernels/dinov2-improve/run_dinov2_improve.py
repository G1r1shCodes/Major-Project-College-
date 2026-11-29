# Kaggle kernel: DINOv2 accuracy improvements, screening round (seed 0; decided on VALIDATION).
# Baseline = DINOv2 ViT-S/14, 280 px, head LR 2e-4, backbone LR x0.1, drop-path 0.1, no label
# smoothing: seed-0 validation macro-F1 76.96 (test 82.14). One change per arm:
#   b280_lr2e-4  ViT-B/14 (4x larger), same LR          capacity
#   b280_lr1e-4  ViT-B/14, head LR 1e-4                 larger models often want a lower LR
#   s392         ViT-S at 392 px (28 x 28 patches)      small lesions are DINOv2's weak spot
#   ls01         ViT-S + label smoothing 0.1            gave B0 +2.8 validation macro-F1
#   predmask     ViT-S + the segmenter's predicted lesion mask as a 4th channel (split stem):
#                deployable two-stage model (true masks gave +1.2 test, mostly small lesions)
# Arms that gain >= 1 validation macro-F1 point get 3 seeds in the next round.
import shutil, subprocess, sys
from pathlib import Path

scripts = next(Path("/kaggle/input").rglob("run_jobs.py")).parent
sys.path.insert(0, str(scripts))
from run_jobs import run

WORK = Path("/kaggle/working")
maps = WORK / "probs"
z = next(Path("/kaggle/input").rglob("probs.zip"), None)
if z is not None:
    shutil.unpack_archive(z, maps)
print(f"segmenter maps: {len(list(maps.glob('*.png'))) if maps.exists() else 0}", flush=True)

S = "--arch vit_small_patch14_dinov2.lvd142m"
B = "--arch vit_base_patch14_dinov2.lvd142m"
C = "--batch 32 --drop-path 0.1 --backbone-lr-mult 0.1 --seed 0"
jobs = [   # the two long ViT-B runs first, one per GPU
    f"--mode image {B} --img-size 280 --lr 2e-4 {C} --run-suffix _b280_lr2e-4",
    f"--mode image {B} --img-size 280 --lr 1e-4 {C} --run-suffix _b280_lr1e-4",
    f"--mode image {S} --img-size 392 --lr 2e-4 {C} --run-suffix _s392",
    f"--mode image {S} --img-size 280 --lr 2e-4 --label-smoothing 0.1 {C} --run-suffix _ls01",
]
if z is not None:
    jobs.append(f"--mode pred_mask --mask-stem split --pred-dir {maps} {S} --img-size 280 --lr 2e-4 {C} "
                f"--run-suffix _predmask")
run(jobs, keep_cache=True)

subprocess.run([sys.executable, str(scripts / "analyze_runs.py"), str(WORK / "runs"),
                "--out", str(WORK / "analysis"), "--pred-dir", str(maps)], check=False)
shutil.rmtree(WORK / "cache", ignore_errors=True)
shutil.rmtree(maps, ignore_errors=True)   # thousands of files; keep the saved output small
