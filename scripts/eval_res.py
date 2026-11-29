#!/usr/bin/env python3
"""
Test-resolution check (FixRes; Touvron et al., NeurIPS 2019) for trained RGB classifiers. No training.

Training uses RandomResizedCrop(scale 0.5-1), so objects look larger in training crops than in the
whole test image resized to the same size. Testing at a somewhat higher resolution can undo that.
Each run is evaluated on the whole image (its test transform: v2.Resize, antialias, ImageNet norm)
at its training size times each --scales factor (ViTs: rounded to the patch size; timm resamples
the position embeddings). The factor is chosen on VALIDATION macro-F1 pooled over the runs of a
backbone; test is reported with paired per-run deltas. Saves <out>/logits/<run>.npz (float16
logits, arrays "val"/"test" of shape N x scales x classes) and <out>/summary.json.

    python scripts/eval_res.py --runs kaggle/final-dinov2-output/runs kaggle/final-b0-output/runs \
        --exclude lr1e-4 --data plantseg/plantseg --splits splits/splits.csv \
        --cache-dir <train_cls cache> --out res-eval
"""
import argparse, json, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats
from sklearn.metrics import f1_score
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cls as T  # noqa: E402


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", default="res-eval")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.15, 1.3, 1.45])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--min-train", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


class Imgs(torch.utils.data.Dataset):
    def __init__(self, stems, cache, size):
        self.stems, self.cache = stems, Path(cache)
        self.tf = v2.Resize((size, size), antialias=True)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        a = np.array(Image.open(self.cache / "img" / f"{self.stems[i]}.jpg").convert("RGB"))
        return self.tf(torch.from_numpy(a).permute(2, 0, 1))


def vit_of(model):
    m = getattr(model, "trunk", model)                   # lsc wraps the timm trunk
    return m if hasattr(m, "set_input_size") and hasattr(m, "patch_embed") else None


def sizes_for(r, scales):
    s0 = r["args"]["img_size"]
    p = 14 if "patch14" in r["args"]["arch"] else (16 if "patch16" in r["args"]["arch"] else 1)
    return [int(round(s0 * f / p) * p) for f in scales]


def f1(y, p):
    return f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)


def backbone_label(n):
    """Run folder name -> backbone group (runs of one group share the val-chosen test settings)."""
    for key, lab in (("pc24", "PC24 ViT-B"), ("vit_large_patch14_dinov2", "DINOv2 ViT-L"),
                     ("vit_base_patch14_reg4_dinov2", "DINOv2-reg ViT-B"), ("vit_base_patch14_dinov2", "DINOv2 ViT-B"),
                     ("vit_small_patch14_dinov2", "DINOv2 ViT-S"), ("efficientnet_b0", "EfficientNet-B0")):
        if key in n:
            return lab
    return n


def main():
    args = get_args()
    out = Path(args.out)
    (out / "logits").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")
    amp = device.type == "cuda"
    mean, std = T.MEAN.to(device), T.STD.to(device)
    _, df, classes = T.load_table(SimpleNamespace(data=args.data, splits=args.splits,
                                                  min_train=args.min_train, limit=0))
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("val", "test")}
    if args.limit:
        parts = {s: d.head(args.limit) for s, d in parts.items()}
    runs = []
    for f in args.runs:
        for rj in sorted(Path(f).rglob("results.json")):
            r = json.load(open(rj))
            if (not (rj.parent / "best.pt").exists() or r["args"]["mode"] not in ("image", "lsc")
                    or (args.exclude and re.search(args.exclude, rj.parent.name)) or r["classes"] != list(classes)):
                continue
            runs.append((rj.parent, r))
    print(f"{len(runs)} runs; scales {args.scales}", flush=True)

    # group runs by their list of test sizes, so every image is decoded and resized once per size
    groups = {}
    for d, r in runs:
        if not (out / "logits" / f"{d.name}.npz").exists():
            groups.setdefault(tuple(sizes_for(r, args.scales)), []).append((d, r))
    for sizes, members in groups.items():
        t0 = time.time()
        models, orig = [], []
        for d, r in members:
            m = T.make_model(r["args"], len(classes), pretrained=False)
            m.load_state_dict(torch.load(d / "best.pt", map_location="cpu", weights_only=True))
            models.append(m.to(device).eval())
            v = vit_of(m)
            orig.append(None if v is None else (v.pos_embed.data.clone(), v.patch_embed.img_size))
        res = {d.name: {s: [] for s in parts} for d, _ in members}
        for size in sizes:
            for m, o in zip(models, orig):
                v = vit_of(m)
                if v is not None:       # resample from the TRAINED grid each time, not from the last size
                    v.patch_embed.set_input_size(img_size=o[1])
                    v.pos_embed = torch.nn.Parameter(o[0].clone())
                    v.set_input_size(img_size=(size, size))
            for split, dfp in parts.items():
                dl = torch.utils.data.DataLoader(Imgs(dfp["stem"].tolist(), args.cache_dir, size), args.batch)
                acc = {d.name: [] for d, _ in members}
                with torch.no_grad():
                    for x in dl:
                        xb = (x.to(device).float() / 255 - mean) / std
                        with torch.autocast(device.type, enabled=amp):
                            for (d, _), m in zip(members, models):
                                o = m(xb)
                                acc[d.name].append((o[0] if isinstance(o, tuple) else o).float().cpu())
                for name in acc:
                    res[name][split].append(torch.cat(acc[name]).numpy())
            print(f"  size {size} done ({time.time() - t0:.0f} s)", flush=True)
        for (d, r), name in zip(members, res):
            arr = {s: np.stack(res[name][s], 1).astype(np.float16) for s in parts}    # N x scales x C
            np.savez_compressed(out / "logits" / f"{name}.npz", sizes=np.array(sizes), **arr)
            yt = parts["test"]["y"].to_numpy()
            print(f"  {name}: test acc at {sizes[0]} {(arr['test'][:, 0].argmax(1) == yt).mean():.4f} "
                  f"(results.json {r['test']['accuracy']:.4f})", flush=True)
        del models
        if amp:
            torch.cuda.empty_cache()

    # analysis: per backbone, choose the scale (or the mean of scales 1.0 + best) on validation
    yv, yt = parts["val"]["y"].to_numpy(), parts["test"]["y"].to_numpy()
    sm = lambda l: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(l - l.max(-1, keepdims=True)))
    L = {f.stem: np.load(f) for f in sorted((out / "logits").glob("*.npz"))}
    bb_of = backbone_label
    summary = {}
    for bb in sorted({bb_of(n) for n in L}):
        names = [n for n in L if bb_of(n) == bb]
        Pv = {n: sm(L[n]["val"].astype(np.float32)) for n in names}
        Pt = {n: sm(L[n]["test"].astype(np.float32)) for n in names}
        combos = {f"x{f:g}": [i] for i, f in enumerate(args.scales)}
        combos.update({f"x1 + x{f:g}": [0, i] for i, f in enumerate(args.scales) if i > 0})
        rows = {}
        for c, idx in combos.items():
            pv = [Pv[n][:, idx].mean(1) for n in names]
            pt = [Pt[n][:, idx].mean(1) for n in names]
            ev, et = np.mean(pv, 0), np.mean(pt, 0)
            rows[c] = dict(val_f1=np.mean([f1(yv, p.argmax(1)) for p in pv]) * 100,
                           test_acc_runs=[float((p.argmax(1) == yt).mean() * 100) for p in pt],
                           test_f1=np.mean([f1(yt, p.argmax(1)) for p in pt]) * 100,
                           ens_val_f1=f1(yv, ev.argmax(1)) * 100, ens_test_acc=float((et.argmax(1) == yt).mean() * 100),
                           ens_test_f1=f1(yt, et.argmax(1)) * 100)
        sizes0 = list(L[names[0]]["sizes"])
        print(f"\n=== {bb}: {len(names)} runs, test sizes {sizes0}")
        print(f"{'scales':12s} val F1  test acc  test F1 | ens val F1  ens test acc  ens F1")
        for c, r in rows.items():
            print(f"{c:12s} {r['val_f1']:6.2f}  {np.mean(r['test_acc_runs']):7.2f}  {r['test_f1']:6.2f} | "
                  f"{r['ens_val_f1']:9.2f}  {r['ens_test_acc']:11.2f}  {r['ens_test_f1']:6.2f}")
        best = max((c for c in rows if c != "x1"), key=lambda c: rows[c]["val_f1"])
        d = np.array(rows[best]["test_acc_runs"]) - np.array(rows["x1"]["test_acc_runs"])
        p = stats.ttest_rel(rows[best]["test_acc_runs"], rows["x1"]["test_acc_runs"]).pvalue if len(d) > 1 else float("nan")
        print(f"chosen on val: {best} (val F1 {rows[best]['val_f1'] - rows['x1']['val_f1']:+.2f}) | test acc "
              f"{d.mean():+.2f} ({(d > 0).sum()}/{len(d)} runs up, p={p:.3g}) | ensemble "
              f"{rows[best]['ens_test_acc'] - rows['x1']['ens_test_acc']:+.2f}")
        summary[bb] = dict(sizes=[int(s) for s in sizes0], rows=rows, chosen=best)
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
