#!/usr/bin/env python3
"""
Build a leakage-free version of the official PlantSeg train/val/test split.

Usage (Kaggle notebook cell):
    !python make_splits.py                       # auto-finds the dataset under /kaggle/input
    !python make_splits.py /path/to/plantseg --out /kaggle/working --hamming 6 --corr 0.90

Method
  1. Every image gets a 64-bit difference hash (dHash) and a 32x32 grayscale thumbnail.
  2. All pairs are compared exhaustively (no bucketing, so no missed pairs).
     A pair counts as a near-duplicate when
         dHash Hamming distance <= --hamming   AND   thumbnail correlation >= --corr.
     The second test removes chance dHash collisions between unrelated images.
  3. Near-duplicate pairs are merged into groups (union-find).
  4. The official TEST set is kept unchanged, so results stay comparable with
     the PlantSeg paper. Then:
       - a train/val image that duplicates any test image -> excluded
       - a val image that duplicates a train image        -> moved to train
     Images are never deleted; the reason is recorded in splits.csv.

Outputs (in --out):
  splits.csv          one row per image: official split, new split, duplicate group, reason
  dup_pairs.csv       every confirmed near-duplicate pair, with both labels
  split_summary.json  counts before/after, and classes left with too few samples

Limitations: dHash does not catch mirrored, heavily cropped or rotated copies.
Pairs whose two images carry DIFFERENT disease labels are listed separately;
they are either label errors or false matches and should be checked by eye.
"""
import argparse, csv, json, collections, sys
from pathlib import Path

import numpy as np
from PIL import Image

SPLIT_DIR = {"Training": "train", "Validation": "val", "Test": "test"}

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", help="folder containing Metadata.csv")
ap.add_argument("--out", default=None, help="output folder (default /kaggle/working or ./splits_out)")
ap.add_argument("--hamming", type=int, default=6, help="max dHash Hamming distance (0-64)")
ap.add_argument("--corr", type=float, default=0.90, help="min thumbnail correlation to confirm a pair")
ap.add_argument("--min-train", type=int, default=10, help="warn about classes with fewer train images")
args = ap.parse_args()

if args.root:
    root = Path(args.root)
else:
    hits = list(Path("/kaggle/input").rglob("Metadata.csv"))
    if not hits:
        sys.exit("Metadata.csv not found under /kaggle/input; pass the dataset folder as an argument.")
    root = hits[0].parent
out = Path(args.out or ("/kaggle/working" if Path("/kaggle/working").exists() else "splits_out"))
out.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(open(root / "Metadata.csv", encoding="utf-8-sig")))
N = len(rows)
print(f"dataset root: {root} | images: {N}")

# ---------- 1. hashes + thumbnails ----------
H = np.zeros((N, 8), np.uint8)      # 64-bit dHash as 8 bytes
T = np.zeros((N, 1024), np.float32)  # normalised 32x32 thumbnails
bad = []
for i, r in enumerate(rows):
    p = root / "images" / SPLIT_DIR[r["Split"]] / r["Name"]
    try:
        im = Image.open(p)
        im.draft("L", (128, 128))          # fast JPEG decode at reduced size
        im = im.convert("L")
        d = np.asarray(im.resize((9, 8), Image.BILINEAR), np.int16)
        H[i] = np.packbits((d[:, 1:] > d[:, :-1]).ravel())
        t = np.asarray(im.resize((32, 32), Image.BILINEAR), np.float32).ravel()
        t -= t.mean()
        n = np.linalg.norm(t)
        T[i] = t / n if n > 0 else t
    except Exception as e:
        bad.append((r["Name"], repr(e)))
        H[i] = np.random.randint(0, 256, 8)  # unreadable image: random hash, matches nothing
    if (i + 1) % 1000 == 0:
        print(f"  hashed {i + 1}/{N}")
if bad:
    print(f"unreadable images: {len(bad)} e.g. {bad[:3]}")

# ---------- 2. exhaustive pairwise comparison ----------
POP = np.array([bin(v).count("1") for v in range(256)], np.uint8)
pairs = []
CH = 256
for s in range(0, N, CH):
    dist = POP[H[s:s + CH, None, :] ^ H[None, :, :]].sum(-1, dtype=np.int32)  # (chunk, N)
    ii, jj = np.nonzero(dist <= args.hamming)
    ii = ii + s
    keep = jj > ii
    for a, b in zip(ii[keep], jj[keep]):
        c = float(T[a] @ T[b])
        if c >= args.corr:
            pairs.append((int(a), int(b), int(dist[a - s, b]), c))
print(f"confirmed near-duplicate pairs: {len(pairs)}")

# ---------- 3. union-find groups ----------
parent = list(range(N))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
for a, b, _, _ in pairs:
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra
groups = collections.defaultdict(list)
for i in range(N):
    groups[find(i)].append(i)
group_id = {}
for gid, members in enumerate(sorted((m for m in groups.values() if len(m) > 1), key=min)):
    for i in members:
        group_id[i] = gid

# ---------- 4. apply policy: keep official test fixed ----------
official = [SPLIT_DIR[r["Split"]] for r in rows]
new = list(official)
reason = [""] * N
for members in groups.values():
    if len(members) < 2:
        continue
    splits = {official[i] for i in members}
    if "test" in splits:
        for i in members:
            if official[i] != "test":
                new[i], reason[i] = "excluded", "near-duplicate of a test image"
    elif {"train", "val"} <= splits:
        for i in members:
            if official[i] == "val":
                new[i], reason[i] = "train", "near-duplicate of a train image (moved val->train)"

# ---------- 4b. label conflicts: the same picture filed under different diseases ----------
# Kept in the split (segmentation masks are still usable) but flagged, so classification
# experiments can drop them: no classifier can be right on both copies.
label_conflict = [False] * N
for members in groups.values():
    if len(members) > 1 and len({rows[i]["Disease"] for i in members}) > 1:
        for i in members:
            label_conflict[i] = True

# ---------- 5. write outputs ----------
with open(out / "splits.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["name", "label_file", "plant", "disease", "class_index",
                "official_split", "split", "dup_group", "label_conflict", "reason"])
    for i, r in enumerate(rows):
        w.writerow([r["Name"], r["Label file"], r["Plant"], r["Disease"], r["Index"],
                    official[i], new[i], group_id.get(i, ""), label_conflict[i], reason[i]])

cross_label = []
with open(out / "dup_pairs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_a", "split_a", "disease_a", "image_b", "split_b", "disease_b",
                "hamming", "thumb_corr", "same_label"])
    for a, b, h, c in pairs:
        same = rows[a]["Disease"] == rows[b]["Disease"]
        if not same:
            cross_label.append((rows[a]["Name"], rows[b]["Name"]))
        w.writerow([rows[a]["Name"], official[a], rows[a]["Disease"],
                    rows[b]["Name"], official[b], rows[b]["Disease"], h, f"{c:.3f}", same])

def counts(split_list):
    return dict(collections.Counter(split_list))

train_per_class = collections.Counter(rows[i]["Disease"] for i in range(N) if new[i] == "train")
val_per_class = collections.Counter(rows[i]["Disease"] for i in range(N) if new[i] == "val")
all_classes = sorted({r["Disease"] for r in rows})
summary = {
    "params": {"hamming": args.hamming, "corr": args.corr},
    "images": N,
    "confirmed_pairs": len(pairs),
    "pairs_crossing_official_splits": sum(official[a] != official[b] for a, b, _, _ in pairs),
    "pairs_with_different_labels": len(cross_label),
    "duplicate_groups": len(set(group_id.values())),
    "official_counts": counts(official),
    "new_counts": counts(new),
    "reasons": dict(collections.Counter(x for x in reason if x)),
    "label_conflict_images_by_split": dict(collections.Counter(
        new[i] for i in range(N) if label_conflict[i])),
    "classes_with_few_train": {c: train_per_class[c] for c in all_classes
                               if train_per_class[c] < args.min_train},
    "classes_missing_from_val": [c for c in all_classes if val_per_class[c] == 0],
    "unreadable_images": bad,
}
json.dump(summary, open(out / "split_summary.json", "w"), indent=2)

print("\n=== summary ===")
for k in ["confirmed_pairs", "pairs_crossing_official_splits", "pairs_with_different_labels",
          "duplicate_groups", "official_counts", "new_counts", "reasons",
          "label_conflict_images_by_split"]:
    print(f"{k}: {summary[k]}")
print(f"classes with < {args.min_train} train images: {len(summary['classes_with_few_train'])}")
print(f"classes missing from val: {len(summary['classes_missing_from_val'])}")
if cross_label:
    print("pairs with DIFFERENT labels (check by eye; first 10):")
    for a, b in cross_label[:10]:
        print(f"   {a}  <->  {b}")
print(f"\nwrote {out / 'splits.csv'}, {out / 'dup_pairs.csv'}, {out / 'split_summary.json'}")
