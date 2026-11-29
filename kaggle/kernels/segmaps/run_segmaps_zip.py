# Kaggle kernel (CPU, no GPU quota): repack the segmenter's ~7,500 probability maps into ONE file,
# so GPU kernels can attach a single probs.zip instead of thousands of small files.
import shutil, time, zipfile
from pathlib import Path

t0 = time.time()
probs = next(p for p in Path("/kaggle/input").rglob("probs") if p.is_dir())
files = sorted(probs.glob("*.png"))
print(f"found {len(files)} maps in {probs} after {time.time() - t0:.0f} s", flush=True)
out = Path("/kaggle/working/probs.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:   # PNGs are already compressed
    for f in files:
        z.write(f, f.name)
print(f"wrote {out} ({out.stat().st_size / 2**20:.0f} MB, {len(files)} files) in {time.time() - t0:.0f} s")
