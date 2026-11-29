# Kaggle kernel: Experiment C, the segmenter's predicted lesion map as a 4th input channel
# (EfficientNet-B0, final recipe, seeds 0-2). Train images use out-of-fold maps and val/test use
# the full segmenter, so no image gets a map from a model that saw its mask.
#   pred_mask  map thresholded at 0.5          prob_map  soft map (lesion probability)
# This is the deployable version of Experiment B (true mask as input), which needs a mask at test
# time. Compare against Experiment A (image) and B (gt_mask) from the final B0 kernels.
import shutil, subprocess, sys
from pathlib import Path
import pandas as pd

scripts = next(Path("/kaggle/input").rglob("run_jobs.py")).parent
sys.path.insert(0, str(scripts))
from run_jobs import run

# The maps arrive either as a probs/ folder or, because Kaggle may keep only about 500 output
# files, as probs.zip. Use the zip when there is one.
WORK = Path("/kaggle/working")
z = next(Path("/kaggle/input").rglob("probs.zip"), None)
if z is not None:
    maps = WORK / "probs"
    shutil.unpack_archive(z, maps)
else:
    maps = next((p for p in Path("/kaggle/input").rglob("probs") if p.is_dir()), None)

# check the maps before spending GPU time: every non-excluded image needs one
sp = pd.read_csv(scripts / "splits.csv")
need = {Path(n).stem for n in sp.loc[sp["split"] != "excluded", "name"]}
have = {p.stem for p in maps.glob("*.png")} if maps else set()
print(f"maps in {maps} (zip: {z}): {len(have)} files, {len(need - have)} of {len(need)} needed "
      f"are missing", flush=True)
if need - have:
    raise SystemExit("segmenter maps incomplete; run every train_seg.py fold first")

RECIPE = "--label-smoothing 0.1"   # the recipe chosen on validation for every B0 variant
jobs = [f"--mode {m} --seed {s} --pred-dir {maps} {RECIPE}"
        for s in (0, 1, 2) for m in ("pred_mask", "prob_map")]
run(jobs, keep_cache=True)

subprocess.run([sys.executable, str(scripts / "analyze_runs.py"), str(WORK / "runs"),
                "--out", str(WORK / "analysis"), "--pred-dir", str(maps)], check=False)
# keep the saved output small: no cache and no extracted maps (they would hit the file cap)
shutil.rmtree(WORK / "cache", ignore_errors=True)
shutil.rmtree(WORK / "probs", ignore_errors=True)
