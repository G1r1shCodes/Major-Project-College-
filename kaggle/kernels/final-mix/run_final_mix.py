# Kaggle kernel: FINAL train+val refits of the plain DINOv2 ViT-B/14 and DINOv2 ViT-L/14 families
# (final-ensemble rule, notes/lab_notebook.md, declared 2026-11-29 05:10). Choices were made on validation:
#   ViT-B    280 px, head LR 2e-4, backbone x0.1, drop-path 0.1, batch 32, 30 epochs (round 1)
#   ViT-L    224 px, same recipe, gradient checkpointing (ViT-L screen, val 81.89 > 79.42)
#   data     train + val (--trainval, LAST epoch kept), minus the 80 images that are one photo under two
#            labels inside the training pool (--drop-stems train_conflicts.csv)
# Then test logits at the candidate test scales (eval_res.py) for the final ensemble, and the copy-free report.
import shutil, subprocess, sys
from pathlib import Path

scripts = next(Path("/kaggle/input").rglob("run_jobs.py")).parent
sys.path.insert(0, str(scripts))
from run_jobs import run

WORK = Path("/kaggle/working")
conflicts = scripts / "train_conflicts.csv"
if not conflicts.exists():
    raise SystemExit("train_conflicts.csv missing from the scripts dataset (needs the 2026-11-29 05:20 version)")
D = f"--trainval --drop-stems {conflicts}"
B = ("--mode image --arch vit_base_patch14_dinov2.lvd142m --batch 32 --drop-path 0.1 --backbone-lr-mult 0.1 "
     "--img-size 280 --lr 2e-4")
jobs = [f"{B} {D} --seed {s} --run-suffix _b280_final" for s in (0, 1)]
VITL = True    # ViT-L screen: seed-mean val macro-F1 81.89 > plain ViT-B 79.42 -> joins (tested at 1x)
if VITL:
    A = ("--mode image --arch vit_large_patch14_dinov2.lvd142m --img-size 224 --lr 2e-4 --batch 32 "
         "--drop-path 0.1 --backbone-lr-mult 0.1 --grad-ckpt")
    jobs += [f"{A} {D} --seed {s} --run-suffix _l224_final" for s in (0, 1)]
run(jobs, keep_cache=True)

data = next(Path("/kaggle/input").rglob("Metadata.csv")).parent
common = ["--runs", str(WORK / "runs"), "--data", str(data), "--splits", str(scripts / "splits.csv"),
          "--cache-dir", str(WORK / "cache")]
subprocess.run([sys.executable, str(scripts / "eval_res.py"), *common, "--out", str(WORK / "res-eval"),
                "--scales", "1.0", "1.15"], check=False)
subprocess.run([sys.executable, str(scripts / "copyfree_report.py"), str(WORK / "runs"),
                "--copyfree", str(scripts / "test_copyfree.csv")], check=False)
shutil.rmtree(WORK / "cache", ignore_errors=True)
