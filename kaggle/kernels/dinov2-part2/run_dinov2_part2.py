# Kaggle kernel: why does lesion supervision help EfficientNet-B0 but not DINOv2? (exploratory,
# same DINOv2 recipe as the final runs: head LR 2e-4, backbone x0.1, drop-path 0.1, 280 px)
# GPU quota is short, so this kernel is ADAPTIVE and decides on VALIDATION only:
#   Step 1 (always): Experiment B on DINOv2, the true lesion mask as a 4th input channel, 3 seeds.
#     --mask-stem split gives the new mask filters the head LR; widened into the patch embedding
#     they would train at 0.1x (2e-5) and might barely learn.
#   Step 2 (NOT run in this kernel because quota is short; a later separate kernel, only if step 1
#     raises validation macro-F1 by >= 1 point over the whole-image runs of the same seeds): lesion
#     information can help DINOv2, so test why lesion supervision did not deliver it:
#       random_mask control for step 1 (another image's mask in the same channel), and the
#       pathway test: in the ViT the classifier reads the CLS token while the lesion head reads the
#       patch tokens; --token-pool avg makes the classifier read the mean of those patch tokens
#       (as GAP does in B0). Reference w0 and lesion loss w1, both with avg tokens.
#   If step 1 gives no gain, even an oracle mask does not help DINOv2: lesion location is
#   redundant for it, and step 2 is not needed.
import json, shutil, subprocess, sys
from pathlib import Path

scripts = next(Path("/kaggle/input").rglob("run_jobs.py")).parent
sys.path.insert(0, str(scripts))
from run_jobs import run

RUNS = Path("/kaggle/working/runs")
DINO = ("--arch vit_small_patch14_dinov2.lvd142m --img-size 280 --batch 32 --drop-path 0.1 "
        "--backbone-lr-mult 0.1 --lr 2e-4")
# validation macro-F1 of the whole-image DINOv2 runs (plantseg-final-dinov2, head LR 2e-4)
IMAGE_VAL_F1 = {0: 0.7696466417450595, 1: 0.7594018651718567, 2: 0.7544149756727082}

run([f"--mode gt_mask --mask-stem split --seed {s} --run-suffix _lr2e-4_split {DINO}" for s in (0, 1, 2)],
    keep_cache=True)
gains = {}
for s in (0, 1, 2):
    rj = RUNS / f"gt_mask_vit_small_patch14_dinov2.lvd142m_s{s}_lr2e-4_split" / "results.json"
    if rj.exists():
        gains[s] = json.load(open(rj))["val"]["macro_f1"] - IMAGE_VAL_F1[s]
mean_gain = sum(gains.values()) / max(len(gains), 1)
step2 = len(gains) == 3 and mean_gain >= 0.01
print(f"gt_mask validation macro-F1 gain over whole image, per seed: {gains}; mean {mean_gain:+.4f} "
      f"-> step 2 {'is warranted' if step2 else 'not needed'}", flush=True)
# GPU quota is nearly used up (2026-11-28), and a session stopped by the quota may lose its output,
# so step 2 is NOT run here: it goes in a separate kernel, pushed only if warranted and quota allows.
step2 = False

if step2:
    jobs = [f"--mode random_mask --mask-stem split --seed {s} --run-suffix _lr2e-4_split {DINO}"
            for s in (0, 1, 2)]
    jobs += [f"--mode lsc --pool gap --seg-weight {w} --token-pool avg --seed {s} "
             f"--run-suffix _lr2e-4_avgtok {DINO}" for s in (0, 1, 2) for w in (0, 1)]
    run(jobs, keep_cache=True)

subprocess.run([sys.executable, str(scripts / "analyze_runs.py"), str(RUNS),
                "--out", "/kaggle/working/analysis"], check=False)
shutil.rmtree("/kaggle/working/cache", ignore_errors=True)
