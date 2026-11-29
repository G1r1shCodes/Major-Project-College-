# Kaggle kernel: lesion segmenter (DeepLabV3+ ResNet-50) for Experiment C, on the final pipeline
# (EXIF fix, fast augmentation). Five group-aware out-of-fold runs give probability maps for every
# training image; the full model (--fold -1) gives val/test maps and the paper's Dice/IoU.
# 2 jobs at a time on T4 x2; maps land in /kaggle/working/seg/probs.
import subprocess, sys
from pathlib import Path

# not in the Kaggle image; same version as the local test (internet is on for this kernel)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch==0.6.0"],
               check=True)
sys.path.insert(0, str(next(Path("/kaggle/input").rglob("run_jobs.py")).parent))
from run_jobs import run

run([f"--fold {f}" for f in (-1, 0, 1, 2, 3, 4)], script="train_seg.py")

# fold checkpoints are not needed once their out-of-fold maps exist (~100 MB each); keep the full model
for ck in Path("/kaggle/working/seg").glob("fold*/best.pt"):
    ck.unlink()

