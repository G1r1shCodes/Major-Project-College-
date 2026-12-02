# Kaggle kernel: FINAL train+val refits of the PlantCLEF2024 ViT-B/14 reg4 family (final-ensemble rule,
# notes/lab_notebook.md, declared 2026-11-29 05:10). Every choice was made on validation before this run:
#   recipe   280 px, head LR 2e-4, backbone x0.1, drop-path 0.1, batch 32, 30 epochs (round 1 / round 2)
#   data     train + val (--trainval, LAST epoch kept), minus the 80 images that are one photo under two
#            labels inside the training pool (--drop-stems train_conflicts.csv)
#   seeds    0-3 (two at a time on T4 x2)
# Then test logits at 1x and 1.15x (eval_res.py) for the final ensemble, and the copy-free report.
import hashlib, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

scripts = next(Path("/kaggle/input").rglob("run_jobs.py")).parent
sys.path.insert(0, str(scripts))
from run_jobs import run

WORK = Path("/kaggle/working")
URL = ("https://zenodo.org/records/10848263/files/"
       "PlantNet_PlantCLEF2024_pretrained_models_on_the_flora_of_south-western_europe.tar?download=1")
MD5 = "42bc1bf3725ebe0bc93a2167c6b3deda"
tmp = Path("/tmp/pc24")                     # not /kaggle/working: keep 2.3 GB out of the saved output
tmp.mkdir(parents=True, exist_ok=True)
# short paths: run_jobs.py names each job's log file after its arguments (Linux limit 255 characters;
# the first push of this kernel failed on that with the long checkpoint and conflict-list paths)
tar_path, ckpt = tmp / "pc24.tar", Path("/tmp/ck.pth")
t0, h = time.time(), hashlib.md5()
with urllib.request.urlopen(URL, timeout=120) as r, open(tar_path, "wb") as f:
    while chunk := r.read(1 << 22):
        h.update(chunk)
        f.write(chunk)
print(f"downloaded {tar_path.stat().st_size / 2**30:.2f} GB in {time.time() - t0:.0f} s, md5 {h.hexdigest()}", flush=True)
if h.hexdigest() != MD5:
    raise SystemExit("MD5 mismatch: not the published Zenodo file")
with tarfile.open(tar_path) as t:
    want = [n for n in t.getnames() if "onlyclassifier_then_all" in n and n.endswith("model_best.pth.tar")]
    if len(want) != 1:
        raise SystemExit(f"expected one fine-tuned checkpoint, found {want}")
    with t.extractfile(want[0]) as src, open(ckpt, "wb") as dst:
        shutil.copyfileobj(src, dst)
tar_path.unlink()

if not (scripts / "train_conflicts.csv").exists():
    raise SystemExit("train_conflicts.csv missing from the scripts dataset (needs the 2026-11-29 05:20 version)")
conflicts = Path("/tmp/tc.csv")
shutil.copy(scripts / "train_conflicts.csv", conflicts)
P = f"--mode image --arch vit_base_patch14_reg4_dinov2.lvd142m --init-ckpt {ckpt}"
C = "--batch 32 --drop-path 0.1 --backbone-lr-mult 0.1 --img-size 280 --lr 2e-4"
D = f"--trainval --drop-stems {conflicts}"
run([f"{P} {C} {D} --seed {s} --run-suffix _pc24_final" for s in range(4)], keep_cache=True)

data = next(Path("/kaggle/input").rglob("Metadata.csv")).parent
common = ["--runs", str(WORK / "runs"), "--data", str(data), "--splits", str(scripts / "splits.csv"),
          "--cache-dir", str(WORK / "cache")]
subprocess.run([sys.executable, str(scripts / "eval_res.py"), *common, "--out", str(WORK / "res-eval"),
                "--scales", "1.0", "1.15"], check=False)
subprocess.run([sys.executable, str(scripts / "copyfree_report.py"), str(WORK / "runs"),
                "--copyfree", str(scripts / "test_copyfree.csv")], check=False)
shutil.rmtree(WORK / "cache", ignore_errors=True)
