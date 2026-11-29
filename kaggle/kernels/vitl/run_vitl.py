# Kaggle kernel: capacity step 2, DINOv2 ViT-L/14 (304M), screening on VALIDATION, seeds 0 and 1.
# ViT-S -> ViT-B gave +2.5 validation macro-F1 (+3.3 test, seed 0). ViT-L trains at 224 px (16 x 16 patches)
# to fit the T4 budget, with gradient checkpointing (same results up to float noise, ~30% slower); the
# train/test scale mismatch (FixRes) is then handled at test time by eval_res.py (1.15x / 1.3x, chosen on
# validation). Same recipe as every DINOv2 run: head LR 2e-4, backbone x0.1, drop-path 0.1, batch 32.
# Adopt for the final ensemble if validation macro-F1 beats ViT-B/280 seed 0 (plain 79.42, PC24 79.70).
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

A = ("--mode image --arch vit_large_patch14_dinov2.lvd142m --img-size 224 --lr 2e-4 --batch 32 "
     "--drop-path 0.1 --backbone-lr-mult 0.1 --grad-ckpt")
run([f"{A} --seed 0 --run-suffix _l224", f"{A} --seed 1 --run-suffix _l224"], keep_cache=True)

data = next(Path("/kaggle/input").rglob("Metadata.csv")).parent
common = ["--runs", str(WORK / "runs"), "--data", str(data), "--splits", str(scripts / "splits.csv"),
          "--cache-dir", str(WORK / "cache")]
subprocess.run([sys.executable, str(scripts / "eval_res.py"), *common, "--out", str(WORK / "res-eval"),
                "--scales", "1.0", "1.15", "1.3"], check=False)
if maps.exists():
    subprocess.run([sys.executable, str(scripts / "eval_tta.py"), *common, "--pred-dir", str(maps),
                    "--out", str(WORK / "tta-eval")], check=False)
subprocess.run([sys.executable, str(scripts / "analyze_runs.py"), str(WORK / "runs"), "--out", str(WORK / "analysis"),
                "--pred-dir", str(maps)], check=False)
subprocess.run([sys.executable, str(scripts / "copyfree_report.py"), str(WORK / "runs"),
                "--copyfree", str(scripts / "test_copyfree.csv")], check=False)
shutil.rmtree(WORK / "cache", ignore_errors=True)
shutil.rmtree(maps, ignore_errors=True)
