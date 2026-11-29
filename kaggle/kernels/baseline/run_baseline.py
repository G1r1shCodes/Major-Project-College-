# Kaggle kernel: Experiment A (whole-image baseline), EfficientNet-B0, seeds 0, 1, 2.
# Pushed with `kaggle kernels push`; needs GPU + Internet (timm downloads ImageNet weights).
import shutil, subprocess, sys
from pathlib import Path

scripts = next(p.parent for p in Path("/kaggle/input").rglob("train_cls.py"))
print("scripts folder:", scripts, flush=True)
subprocess.run(["nvidia-smi"], check=False)

for seed in (0, 1, 2):
    print(f"\n========== mode=image seed={seed} ==========", flush=True)
    subprocess.run([sys.executable, str(scripts / "train_cls.py"), "--mode", "image",
                    "--seed", str(seed), "--splits", str(scripts / "splits.csv")], check=True)

# keep the output small: the image cache is rebuilt in a few minutes when needed
shutil.rmtree("/kaggle/working/cache", ignore_errors=True)
print("\nall seeds done; results in /kaggle/working/runs", flush=True)
