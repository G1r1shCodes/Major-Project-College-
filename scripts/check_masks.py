#!/usr/bin/env python3
"""
Check how PlantSeg masks are encoded (binary lesion mask vs. class-ID mask).

Usage (Kaggle notebook cell):
    !python check_masks.py                 # auto-finds Metadata.csv under /kaggle/input
    !python check_masks.py /path/to/plantseg

Why this matters: if every mask's non-zero pixels equal the disease index,
then feeding a raw mask to a classifier gives away the label. All lesion-aware
experiments must then use (mask > 0) only.
"""
import sys, csv, json, collections
from pathlib import Path

import numpy as np
from PIL import Image

SPLIT_DIR = {"Training": "train", "Validation": "val", "Test": "test"}


def find_root(arg):
    if arg:
        return Path(arg)
    hits = list(Path("/kaggle/input").rglob("Metadata.csv"))
    if not hits:
        sys.exit("Metadata.csv not found under /kaggle/input; pass the dataset folder as an argument.")
    return hits[0].parent


root = find_root(sys.argv[1] if len(sys.argv) > 1 else None)
rows = list(csv.DictReader(open(root / "Metadata.csv", encoding="utf-8-sig")))
print(f"dataset root: {root}  |  rows in Metadata.csv: {len(rows)}")

# ---------- 1. pixel values in every mask vs. Metadata 'Index' ----------
stats = collections.Counter()
examples = collections.defaultdict(list)
missing = []
disagree_rows = []
for r in rows:
    p = root / "annotations" / SPLIT_DIR[r["Split"]] / r["Label file"]
    if not p.exists():
        missing.append(str(p))
        continue
    m = np.array(Image.open(p))
    vals = set(np.unique(m).tolist()) - {0}
    idx = int(r["Index"])
    if not vals:
        key = "empty (no lesion pixels)"
    elif len(vals) > 1:
        key = "several non-zero values"
    elif vals == {idx + 1}:
        key = "value == Index+1  (class-ID mask)"
    elif vals == {idx}:
        key = "value == Index    (class-ID mask)"
    elif vals in ({1}, {255}):
        key = "binary (1 or 255)"
    else:
        key = "single value, unrelated to Index"
    stats[key] += 1
    if key == "single value, unrelated to Index":
        disagree_rows.append((r["Name"], r["Disease"], idx, sorted(vals)))
    if len(examples[key]) < 5:
        examples[key].append((r["Name"], idx, sorted(vals)[:6]))

print("\n=== mask encoding (all masks) ===")
for k, n in stats.most_common():
    print(f"{n:6d}  {k}")
    for e in examples[k]:
        print(f"        e.g. {e}")
if missing:
    print(f"missing mask files: {len(missing)} e.g. {missing[:3]}")
if disagree_rows:
    # mask class value -> disease name, learned from the masks that agree with Metadata
    idx_to_name = {int(r["Index"]): r["Disease"] for r in rows}
    print(f"\nmasks whose class value DISAGREES with Metadata (possible label errors): {len(disagree_rows)}")
    for name, disease, idx, vals in disagree_rows:
        mask_says = [idx_to_name.get(v - 1, "?") for v in vals]
        print(f"   {name}: Metadata='{disease}' (Index {idx}) | mask value {vals} -> {mask_says}")

# ---------- 2. COCO category ids vs. Metadata ----------
print("\n=== COCO json vs. Metadata ===")
by_name = {r["Name"]: r for r in rows}
for js in sorted(root.glob("annotation_*.json")):
    d = json.load(open(js, encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    img_file = {im["id"]: Path(im["file_name"]).name for im in d["images"]}
    per_img = collections.defaultdict(set)
    for a in d["annotations"]:
        per_img[a["image_id"]].add(a["category_id"])
    agree = disagree = multi = unknown = dangling = 0
    for iid, cids in per_img.items():
        if iid not in img_file:
            dangling += 1
            continue
        r = by_name.get(img_file[iid])
        if r is None:
            unknown += 1
        elif len(cids) > 1:
            multi += 1
        elif cids == {int(r["Index"]) + 1} or cids == {int(r["Index"])}:
            agree += 1
        else:
            disagree += 1
    cat_desc = f"ids {min(cats)}..{max(cats)}" if cats else "categories list is EMPTY"
    print(f"{js.name}: {len(d['images'])} images, {len(d['annotations'])} polygons, "
          f"{len(cats)} categories ({cat_desc})")
    print(f"   category_id values used in annotations: "
          f"{sorted({a['category_id'] for a in d['annotations']})[:10]}")
    print(f"   category matches Metadata Index: {agree} | mismatch: {disagree} | "
          f"several categories in one image: {multi} | file not in Metadata: {unknown}")
    if dangling:
        print(f"   WARNING: annotations reference {dangling} image ids that are not in 'images' "
              f"(orphaned polygons). Use the PNG masks, not this JSON.")

# ---------- verdict ----------
class_id = sum(n for k, n in stats.items() if "class-ID" in k)
total = sum(stats.values())
print("\n=== verdict ===")
if total and class_id / total > 0.95:
    print(f"LEAK RISK CONFIRMED: {class_id}/{total} masks store the disease class in their pixel values.")
    print("Always binarise before use:  lesion = (mask > 0).astype(np.uint8)")
    print("Never pass raw mask values to any classifier, and do not use them as a 'mask channel'.")
else:
    print(f"Masks do not consistently encode the class ({class_id}/{total}); inspect the table above.")
