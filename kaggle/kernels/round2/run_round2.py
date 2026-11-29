# Kaggle kernel: accuracy round 2 on the PlantCLEF2024 DINOv2 ViT-B/14 reg4 backbone (decided on VALIDATION).
# Round 1 (seed 0, 280 px, head LR 2e-4, backbone x0.1, drop-path 0.1): val macro-F1 79.70, test 86.26,
# copy-free test 84.51 -- one model above the earlier 29-model ensemble. This round:
#   seeds 1, 2 of that recipe   variance of the gain + ensemble members
#   one change per arm (seed 0), against round-1 seed 0: lesion loss, label smoothing 0.1,
#   layer-wise LR decay 0.85 (backbone x0.3), lesion-centred training crops (p 0.5)
#   An arm is adopted if it gains >= 1 validation macro-F1 point. 392 px is decided separately,
#   after the ViT-S/392 screening result.
# Then, in-kernel and on the GPU: test-resolution check (eval_res.py) and zoom-crop views (eval_tta.py)
# for every PC24 run (round 1 runs come in through kernel_sources), and the copy-free report.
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
tar_path, ckpt = tmp / "pc24.tar", tmp / "pc24_then_all_model_best.pth.tar"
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

maps = WORK / "probs"
z = next(Path("/kaggle/input").rglob("probs.zip"), None)
if z is not None:
    shutil.unpack_archive(z, maps)
print(f"segmenter maps: {len(list(maps.glob('*.png'))) if maps.exists() else 0}", flush=True)

P = f"--mode image --arch vit_base_patch14_reg4_dinov2.lvd142m --init-ckpt {ckpt}"
C = "--batch 32 --drop-path 0.1 --backbone-lr-mult 0.1 --img-size 280 --lr 2e-4"
L = f"--mode lsc --pool gap --seg-weight 1 --arch vit_base_patch14_reg4_dinov2.lvd142m --init-ckpt {ckpt}"
ARMS = [   # one change each, seed 0; compare with round-1 seed 0 (val macro-F1 79.70)
    f"{L} {C} --seed 0 --run-suffix _pc24",                                  # lesion loss (masks in training only)
    f"{P} {C} --label-smoothing 0.1 --seed 0 --run-suffix _pc24_ls01",       # gave B0 +2.8 val F1
    f"{P} --batch 32 --drop-path 0.1 --backbone-lr-mult 0.3 --layer-decay 0.85 --img-size 280 --lr 2e-4 "
    f"--seed 0 --run-suffix _pc24_llrd",                                     # layer-wise LR decay
    f"{P} {C} --lesion-crop-p 0.5 --seed 0 --run-suffix _pc24_lcrop",        # lesion-centred training crops
]
jobs = [ARMS[0], f"{P} {C} --seed 1 --run-suffix _pc24_lr2e-4", f"{P} {C} --seed 2 --run-suffix _pc24_lr2e-4"] + ARMS[1:]
run(jobs, keep_cache=True)

data = next(Path("/kaggle/input").rglob("Metadata.csv")).parent
r1 = next((p.parent for p in Path("/kaggle/input").rglob("results.json") if "pc24" in p.parent.name), None)
runs = [str(WORK / "runs")] + ([str(r1.parent)] if r1 is not None else [])
common = ["--runs", *runs, "--data", str(data), "--splits", str(scripts / "splits.csv"), "--cache-dir", str(WORK / "cache")]
subprocess.run([sys.executable, str(scripts / "eval_res.py"), *common, "--out", str(WORK / "res-eval"),
                "--scales", "1.0", "1.15", "1.3"], check=False)
if maps.exists():
    subprocess.run([sys.executable, str(scripts / "eval_tta.py"), *common, "--pred-dir", str(maps),
                    "--out", str(WORK / "tta-eval")], check=False)
subprocess.run([sys.executable, str(scripts / "analyze_runs.py"), str(WORK / "runs"), "--out", str(WORK / "analysis"),
                "--pred-dir", str(maps)], check=False)
subprocess.run([sys.executable, str(scripts / "copyfree_report.py"), *runs,
                "--copyfree", str(scripts / "test_copyfree.csv")], check=False)
shutil.rmtree(WORK / "cache", ignore_errors=True)
shutil.rmtree(maps, ignore_errors=True)    # thousands of files; keep the saved output small
