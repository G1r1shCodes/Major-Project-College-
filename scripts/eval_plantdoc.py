#!/usr/bin/env python3
"""
Cross-dataset test on PlantDoc (Singh et al., CODS-COMAD 2020). PlantSeg-trained classifiers are
evaluated, with no training on PlantDoc, on PlantDoc photos of the diseases both datasets share.

  * class map (--map JSON): PlantDoc folder name -> PlantSeg class name. Healthy leaves and
    classes PlantSeg lacks are left out.
  * leakage check: both datasets were collected from the web, so a PlantDoc image that is a
    near-duplicate of ANY PlantSeg image (dHash Hamming <= --hamming and 32x32 thumbnail
    correlation >= --corr, the rule of make_splits.py, tried over 4 rotations x mirror) is dropped.
  * preprocessing as in training: EXIF orientation, longest side <= 512 px (bilinear), JPEG
    quality 95, then the run's own test transform (resize to its input size, ImageNet norm).
  * metrics per run: accuracy and macro-F1 with the prediction restricted to the shared classes
    ("restricted", the usual protocol across datasets with different label sets) and over all
    classes the model knows ("open": predicting an unshared PlantSeg class counts as wrong).
RGB-input runs only (--mode image and lsc). Writes <out>/summary.csv, <out>/<run>.json,
<out>/logits/<run>.npy and <out>/images.csv (kept images and their labels).

    python eval_plantdoc.py --plantdoc external/plantdoc --map scripts/plantdoc_map.json \
        --runs bgtest-final/b0-runs kaggle/final-dinov2-output/runs --data plantseg/plantseg \
        --out plantdoc-eval
"""
import argparse, io, json, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cls as T  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
POP = np.array([bin(v).count("1") for v in range(256)], np.uint8)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantdoc", required=True, help="PlantDoc root with train/ and test/ class folders")
    ap.add_argument("--map", required=True, help="JSON: PlantDoc folder name -> PlantSeg class name")
    ap.add_argument("--runs", nargs="+", required=True, help="folders searched for */results.json + best.pt")
    ap.add_argument("--data", required=True, help="PlantSeg root (with images/) for the leakage check")
    ap.add_argument("--out", default="plantdoc-eval")
    ap.add_argument("--hamming", type=int, default=6)
    ap.add_argument("--corr", type=float, default=0.90)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: N PlantDoc images per class and 20N PlantSeg images")
    return ap.parse_args()


def open_oriented(p, draft=None):
    """RGB image with EXIF orientation applied (same table as training)."""
    im = Image.open(p)
    rot = T.EXIF_TRANSPOSE.get(im.getexif().get(0x0112, 1))
    if draft:
        im.draft("RGB", (draft, draft))
    im = im.convert("RGB")
    return im.transpose(rot) if rot is not None else im


def hash_thumb(g):
    """64-bit dHash (8 bytes) and normalised 32x32 thumbnail of a grayscale PIL image."""
    d = np.asarray(g.resize((9, 8), Image.BILINEAR), np.int16)
    t = np.asarray(g.resize((32, 32), Image.BILINEAR), np.float32).ravel()
    t -= t.mean()
    n = np.linalg.norm(t)
    return np.packbits((d[:, 1:] > d[:, :-1]).ravel()), (t / n if n > 0 else t)


def variants(g):
    """The image under 4 rotations, each also mirrored."""
    out = []
    for k in range(4):
        r = g.rotate(90 * k, expand=True) if k else g
        out += [r, r.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
    return out


def leakage(pd_paths, seg_paths, args):
    """Indices of PlantDoc images that near-duplicate any PlantSeg image, and the matches."""
    Hs, Ts = zip(*[hash_thumb(open_oriented(p, 128).convert("L")) for p in seg_paths])
    Hs, Ts = np.stack(Hs), np.stack(Ts)
    hits = {}
    for i, p in enumerate(pd_paths):
        for g in variants(open_oriented(p, 128).convert("L")):
            h, t = hash_thumb(g)
            dist = POP[Hs ^ h[None]].sum(1)
            for j in np.nonzero(dist <= args.hamming)[0]:
                c = float(Ts[j] @ t)
                if c >= args.corr:
                    hits.setdefault(i, (str(seg_paths[j]), int(dist[j]), round(c, 3)))
    return hits


class PDData(torch.utils.data.Dataset):
    def __init__(self, files, size):
        self.files, self.tf = files, T.transforms(size)[1]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        a = np.array(Image.open(self.files[i]).convert("RGB"))
        x = self.tf(torch.from_numpy(a).permute(2, 0, 1))
        return (x.float() / 255 - T.MEAN) / T.STD


@torch.no_grad()
def run_logits(model, files, size, device, args):
    dl = torch.utils.data.DataLoader(PDData(files, size), args.batch, num_workers=args.workers)
    out = []
    for x in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            o = model(x.to(device))
        out.append((o[0] if isinstance(o, tuple) else o).float().cpu())
    return torch.cat(out).numpy()


def scores(logits, y, idx):
    """Restricted (shared classes only) and open (all classes) accuracy and macro-F1."""
    pr = idx[logits[:, idx].argmax(1)]
    po = logits.argmax(1)
    labs = np.unique(y)
    f = lambda p: float(f1_score(y, p, labels=labs, average="macro", zero_division=0))
    return {"acc_restricted": float((pr == y).mean()), "f1_restricted": f(pr),
            "acc_open": float((po == y).mean()), "f1_open": f(po)}


def main():
    args = get_args()
    out = Path(args.out)
    (out / "logits").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")
    cmap = json.load(open(args.map))
    runs = [(rj.parent, json.load(open(rj))) for f in args.runs for rj in sorted(Path(f).rglob("results.json"))
            if (rj.parent / "best.pt").exists() and json.load(open(rj))["args"]["mode"] in ("image", "lsc")]
    classes = runs[0][1]["classes"]
    cidx = {c: i for i, c in enumerate(classes)}
    missing = sorted(set(cmap.values()) - set(cidx))
    if missing:
        sys.exit(f"map targets not among the model classes: {missing}")

    # PlantDoc images of the shared classes (both PlantDoc splits: none are used for training)
    root = Path(args.plantdoc)
    rows = [(p, split, p.parent.name, cmap[p.parent.name])
            for split in ("train", "test") for p in sorted((root / split).glob("*/*"))
            if p.suffix.lower() in IMG_EXT and p.parent.name in cmap]
    if args.limit:
        rows = pd.DataFrame(rows).groupby(2).head(args.limit).values.tolist()
    print(f"PlantDoc images of {len(set(r[2] for r in rows))} shared classes: {len(rows)}", flush=True)

    t0 = time.time()
    seg = sorted(p for p in Path(args.data, "images").rglob("*") if p.suffix.lower() in IMG_EXT)
    if args.limit:
        seg = seg[: 20 * args.limit]
    hits = leakage([r[0] for r in rows], seg, args)
    print(f"leakage check vs {len(seg)} PlantSeg images: {len(hits)} near-duplicates dropped "
          f"({time.time() - t0:.0f} s)", flush=True)

    # cache kept images as in training (EXIF, longest side <= 512 px, JPEG q95)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    keep, bad = [], []
    for i, (p, split, folder, cls) in enumerate(rows):
        if i in hits:
            continue
        dst = cache / f"{i:05d}.jpg"
        if not dst.exists():
            try:
                im = open_oriented(p, 512)
                s = 512 / max(im.size)
                if s < 1:
                    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)
                im.save(dst, quality=95)
            except Exception as e:      # unreadable file: skip and report
                bad.append((str(p), repr(e)))
                continue
        keep.append(dict(i=i, file=str(dst), source=str(p), plantdoc_split=split, plantdoc_class=folder,
                         plantseg_class=cls, y=cidx[cls]))
    imgs = pd.DataFrame(keep)
    imgs.to_csv(out / "images.csv", index=False)
    pd.DataFrame([dict(plantdoc=rows[i][0], plantseg=v[0], hamming=v[1], corr=v[2]) for i, v in hits.items()]
                 ).to_csv(out / "leaked.csv", index=False)
    if bad:
        print(f"unreadable images skipped: {len(bad)} e.g. {bad[:2]}")
    y = imgs["y"].to_numpy()
    idx = np.array(sorted(set(y)))
    print(f"evaluating {len(imgs)} images, {len(idx)} classes:\n{imgs['plantseg_class'].value_counts().to_string()}",
          flush=True)

    summ = []
    for run_dir, r in runs:
        a = r["args"]
        if r["classes"] != classes:
            print(f"SKIP {run_dir.name}: class list differs")
            continue
        lf = out / "logits" / f"{run_dir.name}.npy"
        if lf.exists():
            lg = np.load(lf)
        else:
            model = T.make_model(a, len(classes), pretrained=False).to(device).eval()
            model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
            lg = run_logits(model, imgs["file"].tolist(), a["img_size"], device, args)
            np.save(lf, lg)
            del model
        s = scores(lg, y, idx)
        res = {"run": run_dir.name, "group": re.sub(r"_s\d+(?=_|$)", "", run_dir.name), "seed": a.get("seed"),
               "n": int(len(y)), **s,
               "per_class_acc_restricted": {c: float((idx[lg[y == cidx[c]][:, idx].argmax(1)] == cidx[c]).mean())
                                            for c in sorted(set(imgs["plantseg_class"]))}}
        json.dump(res, open(out / f"{run_dir.name}.json", "w"), indent=1)
        summ.append({k: v for k, v in res.items() if not isinstance(v, dict)})
        print(f"{run_dir.name}: restricted acc {s['acc_restricted']:.4f} F1 {s['f1_restricted']:.4f} | "
              f"open acc {s['acc_open']:.4f}", flush=True)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
