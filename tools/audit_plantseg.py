#!/usr/bin/env python3
"""
PlantSeg audit. Usage:
    python audit_plantseg.py /path/to/unzipped/plantseg [--dups]

Discovers structure instead of assuming it. Writes audit_report.txt next to
this script; paste that file back into the chat.
--dups   also runs a perceptual-hash near-duplicate check (slower, ~minutes).
"""
import sys, os, csv, json, random, collections
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1]).expanduser()
DUPS = "--dups" in sys.argv
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
out = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


# ---------- 1. structure ----------
log("=== 1. STRUCTURE ===")
files = [p for p in root.rglob("*") if p.is_file()]
log("total files:", len(files))
ext = collections.Counter(p.suffix.lower() for p in files)
log("extensions:", dict(ext))
dirs = collections.Counter(str(p.parent.relative_to(root)) for p in files)
for d, n in sorted(dirs.items()):
    log(f"  {n:6d}  {d}")

# ---------- 2. metadata / split files ----------
log("\n=== 2. METADATA / SPLIT / README FILES ===")
meta = [p for p in files if p.suffix.lower() in {".csv", ".json", ".txt", ".md", ".tsv", ".xlsx"}]
for p in meta[:20]:
    log(f"\n--- {p.relative_to(root)} ({p.stat().st_size} bytes)")
    try:
        if p.suffix.lower() in {".csv", ".tsv"}:
            with open(p, newline="", encoding="utf-8", errors="replace") as f:
                rows = list(csv.reader(f, delimiter="\t" if p.suffix == ".tsv" else ","))
            log("rows:", len(rows)); log("header:", rows[0]); [log(r) for r in rows[1:4]]
        elif p.suffix.lower() == ".json":
            j = json.load(open(p))
            log("json type:", type(j).__name__, "keys:", list(j)[:10] if isinstance(j, dict) else len(j))
        elif p.suffix.lower() in {".txt", ".md"}:
            log(open(p, encoding="utf-8", errors="replace").read()[:1500])
    except Exception as e:
        log("could not parse:", e)

# ---------- 3. image / mask pairing ----------
log("\n=== 3. IMAGE / MASK PAIRING ===")
imgs = [p for p in files if p.suffix.lower() in IMG_EXT]


def role(p):
    parts = [x.lower() for x in p.relative_to(root).parts]
    if any(k in x for x in parts for k in ("annot", "mask", "label", "seg", "gt")):
        return "mask"
    return "image"


by_role = collections.defaultdict(list)
for p in imgs:
    by_role[role(p)].append(p)
log({k: len(v) for k, v in by_role.items()})
img_stems = collections.defaultdict(list)
mask_stems = collections.defaultdict(list)
for p in by_role["image"]:
    img_stems[p.stem].append(p)
for p in by_role["mask"]:
    mask_stems[p.stem].append(p)
paired = set(img_stems) & set(mask_stems)
log("unique image stems:", len(img_stems), "| mask stems:", len(mask_stems), "| paired:", len(paired))
log("images without mask (example):", list(set(img_stems) - set(mask_stems))[:5])
log("masks without image (example):", list(set(mask_stems) - set(img_stems))[:5])
dup_stems = {k: len(v) for k, v in img_stems.items() if len(v) > 1}
log("stems appearing in >1 image path (possible split overlap):", len(dup_stems), list(dup_stems.items())[:5])

# ---------- 4. mask encoding ----------
log("\n=== 4. MASK ENCODING (sample of 300) ===")
random.seed(0)
sample = random.sample(by_role["mask"], min(300, len(by_role["mask"])))
vals = collections.Counter(); modes = collections.Counter(); fg = []; size_mismatch = 0
for mp in sample:
    m = Image.open(mp); modes[m.mode] += 1
    a = np.array(m)
    if a.ndim == 3: a = a[..., 0]
    u = np.unique(a); vals.update(u.tolist()); fg.append((a > 0).mean())
    ip = img_stems.get(mp.stem)
    if ip and Image.open(ip[0]).size != m.size: size_mismatch += 1
log("mask modes:", dict(modes))
log("unique pixel values seen (value:count of masks):", dict(vals))
log("foreground fraction: mean %.3f median %.3f min %.4f max %.3f" % (
    np.mean(fg), np.median(fg), np.min(fg), np.max(fg)))
log("masks with ZERO foreground:", sum(f == 0 for f in fg), "of", len(fg))
log("image/mask size mismatches:", size_mismatch, "of", len(sample))

# ---------- 5. image sizes ----------
log("\n=== 5. IMAGE SIZES (sample of 500) ===")
sz = [Image.open(p).size for p in random.sample(by_role["image"], min(500, len(by_role["image"])))]
w = np.array([s[0] for s in sz]); h = np.array([s[1] for s in sz])
log("width  min/median/max:", w.min(), int(np.median(w)), w.max())
log("height min/median/max:", h.min(), int(np.median(h)), h.max())

# ---------- 6. class counts (heuristic) ----------
log("\n=== 6. CLASS COUNTS ===")
log("If metadata has a disease/class column, compute counts from it; "
    "the folder-based guess below is only a fallback.")
for p in meta:
    if p.suffix.lower() == ".csv":
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            r = csv.DictReader(f)
            cols = r.fieldnames or []
            cand = [c for c in cols if any(k in c.lower() for k in ("disease", "class", "label", "plant", "split"))]
            if cand:
                rows = list(r)
                for c in cand:
                    cnt = collections.Counter(x[c] for x in rows)
                    log(f"[{p.name}] column '{c}': {len(cnt)} unique values; "
                        f"smallest 5: {cnt.most_common()[-5:]}; largest 3: {cnt.most_common(3)}")
                    if len(cnt) > 3:
                        arr = np.array(list(cnt.values()))
                        log(f"   images/class: min {arr.min()} median {int(np.median(arr))} max {arr.max()}; "
                            f"classes with <20: {(arr<20).sum()}, <50: {(arr<50).sum()}")

# ---------- 7. optional near-duplicate check ----------
if DUPS:
    log("\n=== 7. NEAR-DUPLICATES (dHash, hamming<=4) ===")

    def dhash(p, n=8):
        a = np.array(Image.open(p).convert("L").resize((n + 1, n)), dtype=np.int16)
        return int("".join("1" if x else "0" for x in (a[:, 1:] > a[:, :-1]).flatten()), 2)

    hs = []
    for p in by_role["image"]:
        try: hs.append((dhash(p), p))
        except Exception: pass
    buckets = collections.defaultdict(list)
    for h_, p in hs:
        buckets[h_ >> 48].append((h_, p))  # coarse bucket on top 16 bits
    pairs = []
    for b in buckets.values():
        for i in range(len(b)):
            for j in range(i + 1, len(b)):
                if bin(b[i][0] ^ b[j][0]).count("1") <= 4:
                    pairs.append((b[i][1], b[j][1]))
    log("candidate near-duplicate pairs:", len(pairs))
    cross = [(a, b) for a, b in pairs if a.parent != b.parent]
    log("pairs in DIFFERENT folders (potential split leakage):", len(cross))
    for a, b in cross[:10]:
        log("  ", a.relative_to(root), "<->", b.relative_to(root))
    log("note: coarse bucketing misses some pairs; treat as a lower bound.")

rep = Path(__file__).with_name("audit_report.txt")
rep.write_text("\n".join(out))
print("\nreport written to", rep)
