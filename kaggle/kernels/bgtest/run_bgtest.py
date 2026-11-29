# Kaggle kernel (CPU, no GPU quota): background-reliance test on every RGB-input checkpoint
# (mode image and lsc) found in the attached training-kernel outputs.
import subprocess, sys
from pathlib import Path

scripts = next(p.parent for p in Path("/kaggle/input").rglob("eval_background.py"))
subprocess.run([sys.executable, str(scripts / "eval_background.py"), "--runs", "/kaggle/input",
                "--splits", str(scripts / "splits.csv"), "--workers", "4"], check=True)
