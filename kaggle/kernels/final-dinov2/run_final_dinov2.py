# Kaggle kernel: final DINOv2 ViT-S/14 runs, part 1 (second backbone, and the strong single model),
# on the final pipeline (EXIF fix, FastHue, RAM preload). DINOv2 uses the default recipe with a
# tuned learning rate only; every DINOv2 variant shares it.
#   phase 1: the first sweep (head LR 1e-3 / 5e-4 / 2e-4, backbone 0.1x) was best at 2e-4, the
#            edge of the grid, so 1e-4 is tried next to 2e-4 on this pipeline. 1e-4 is adopted
#            only if it beats 2e-4 by >= 1 point of VALIDATION macro-F1 (the project's rule).
#            The phase-1 run at the chosen LR doubles as the whole-image run for seed 0.
#   phase 2: whole image (seeds 1-2), reference lsc-gap-w0, lesion supervision lsc-gap-w1 and the
#            random-mask control (seeds 0-2), at the chosen LR.
# Then post-hoc analysis (temperature scaling, flip TTA, seed ensemble, error types) on the GPU.
import json, shutil, subprocess, sys, time
from pathlib import Path

scripts = next(Path("/kaggle/input").rglob("run_jobs.py")).parent
sys.path.insert(0, str(scripts))
from run_jobs import run

BUDGET_H, t0 = 10.5, time.time()
RUNS = Path("/kaggle/working/runs")
DINO = ("--arch vit_small_patch14_dinov2.lvd142m --img-size 280 --batch 32 --drop-path 0.1 "
        "--backbone-lr-mult 0.1")
img = lambda seed, lr: f"--mode image --seed {seed} --lr {lr} --run-suffix _lr{lr} {DINO}"

run([img(0, "2e-4"), img(0, "1e-4")], budget_h=BUDGET_H, keep_cache=True)
val = {lr: json.load(open(RUNS / f"image_vit_small_patch14_dinov2.lvd142m_s0_lr{lr}" / "results.json"))
       ["val"]["macro_f1"] for lr in ("2e-4", "1e-4")}
lr = "1e-4" if val["1e-4"] >= val["2e-4"] + 0.01 else "2e-4"
print(f"validation macro-F1 by LR: {val} -> using {lr}", flush=True)

ARMS = ("--mode lsc --pool gap --seg-weight 0",
        "--mode lsc --pool gap --seg-weight 1",
        "--mode lsc --pool gap --seg-weight 1 --mask-source random")
jobs = [img(s, lr) for s in (1, 2)]
jobs += [f"{a} --seed {s} --lr {lr} --run-suffix _lr{lr} {DINO}" for s in (0, 1, 2) for a in ARMS]
run(jobs, budget_h=BUDGET_H - (time.time() - t0) / 3600, keep_cache=True)

subprocess.run([sys.executable, str(scripts / "analyze_runs.py"), str(RUNS),
                "--out", "/kaggle/working/analysis"], check=False)
shutil.rmtree("/kaggle/working/cache", ignore_errors=True)   # keep the saved output small
