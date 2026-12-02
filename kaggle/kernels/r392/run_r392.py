# Kaggle kernel: resolution screen for the PlantCLEF2024 DINOv2 ViT-B/14 reg4 backbone (push toward 90%).
# One change against the base recipe (280 px; validation macro-F1 79.70 / 78.92 / 82.45 for seeds 0-2,
# mean 80.36): training and test size 392 px (28 x 28 patches; the checkpoint was pretrained at 518 px,
# and small lesions lose detail at 280). Seeds 0 and 1, train-only data (no train+val, no conflict
# removal), gradient checkpointing for memory (same results up to float noise). Decided on VALIDATION:
# adopt if the 2-seed mean beats the 3-seed base mean by >= 1 macro-F1 point. About 2.6 quota hours.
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

P = f"--mode image --arch vit_base_patch14_reg4_dinov2.lvd142m --init-ckpt {ckpt}"
C = "--batch 32 --drop-path 0.1 --backbone-lr-mult 0.1 --img-size 392 --lr 2e-4 --grad-ckpt"
run([f"{P} {C} --seed {s} --run-suffix _pc24_r392" for s in (0, 1)])
subprocess.run([sys.executable, str(scripts / "copyfree_report.py"), str(WORK / "runs"),
                "--copyfree", str(scripts / "test_copyfree.csv")], check=False)
