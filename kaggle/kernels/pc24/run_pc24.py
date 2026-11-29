# Kaggle kernel: plant-domain pretraining, screening (seed 0; decided on VALIDATION).
# Backbone: the PlantCLEF2024 DINOv2 ViT-B/14 with 4 registers, fully fine-tuned by the PlantCLEF
# organisers on ~1.4M Pl@ntNet images of 7,806 plant species (Zenodo record 10848263, CC BY 4.0;
# Goeau et al., PlantCLEF 2024). About a quarter of our DINOv2 errors are the right pathogen on
# the wrong host, which plant-identity pretraining should help with.
# Same recipe and LRs as the plain DINOv2 ViT-B arms of plantseg-dinov2-improve, for a direct
# comparison (note: this model has 4 register tokens, the plain one has none).
import hashlib, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

scripts = next(Path("/kaggle/input").rglob("run_jobs.py")).parent
sys.path.insert(0, str(scripts))
from run_jobs import run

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
print(f"downloaded {tar_path.stat().st_size / 2**30:.2f} GB in {time.time() - t0:.0f} s, md5 {h.hexdigest()}",
      flush=True)
if h.hexdigest() != MD5:
    raise SystemExit("MD5 mismatch: not the published Zenodo file")
with tarfile.open(tar_path) as t:
    names = t.getnames()
    want = [n for n in names if "onlyclassifier_then_all" in n and n.endswith("model_best.pth.tar")]
    if len(want) != 1:
        print("\n".join(names))
        raise SystemExit(f"expected one fine-tuned checkpoint, found {want}")
    with t.extractfile(want[0]) as src, open(ckpt, "wb") as dst:   # read one member only
        shutil.copyfileobj(src, dst)
tar_path.unlink()
print(f"using {want[0]} ({ckpt.stat().st_size / 2**20:.0f} MB)", flush=True)

B = "--arch vit_base_patch14_reg4_dinov2.lvd142m"
C = f"--batch 32 --drop-path 0.1 --backbone-lr-mult 0.1 --seed 0 --init-ckpt {ckpt}"
run([f"--mode image {B} --img-size 280 --lr 2e-4 {C} --run-suffix _pc24_lr2e-4",
     f"--mode image {B} --img-size 280 --lr 1e-4 {C} --run-suffix _pc24_lr1e-4"], keep_cache=True)

subprocess.run([sys.executable, str(scripts / "analyze_runs.py"), "/kaggle/working/runs",
                "--out", "/kaggle/working/analysis"], check=False)
shutil.rmtree("/kaggle/working/cache", ignore_errors=True)
