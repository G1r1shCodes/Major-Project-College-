#!/usr/bin/env python3
"""
Lesion-zoom test-time views for trained RGB classifiers (modes image and lsc). No training.

Question: does a crop centred on the segmenter's PREDICTED lesion add information to the
whole-image prediction, beyond what any zoomed crop adds? Every view goes through the run's own
test transform (v2.Resize to the input size, antialias) and ImageNet normalisation.

Views (a = crop area as a fraction of the image area; a crop keeps the image's aspect ratio):
  full, full_h       the standard test view and its mirror
  lp<a>, lp<a>_h     crop centred on the bounding box of the predicted lesion (segmenter
                     probability >= 0.5; val/test maps come from the segmenter trained on the
                     training split), grown to contain the whole box; an image with no predicted
                     lesion gets the centre crop
  lg<a>, lg<a>_h     the same with the ground-truth lesion box (oracle upper bound, not deployable)
  c<a>,  c<a>_h      centre crop (control: zoom without lesion information)
  r<a>,  r<a>_h      crop at a fixed random position per image (control)
Combination: (1 - lam) * mean P(full views) + lam * mean P(crop views), probability averaging.
For each crop kind the area a and weight lam are chosen on VALIDATION macro-F1 (pooled over the
runs of one backbone); test is only reported. Saves <out>/logits/<run>.npz (float16 logits,
arrays "val" and "test" of shape N x views x classes), <out>/images.csv and <out>/summary.json.

    python scripts/eval_tta.py --runs kaggle/final-dinov2-output/runs kaggle/final-b0-output/runs \
        --exclude lr1e-4 --data plantseg/plantseg --splits splits/splits.csv \
        --cache-dir <train_cls cache> --pred-dir kaggle/segmaps-output/probs --out tta-eval
"""
import argparse, json, re, sys, time, zlib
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

AREAS = (0.5, 0.25)
KINDS = ("lp", "lg", "c", "r")
LAMS = (0.25, 0.5)
BASE = ["full"] + [f"{k}{a:g}" for k in KINDS for a in AREAS]
VIEWS = [b + s for b in BASE for s in ("", "_h")]
KIND_NAME = {"lp": "predicted-lesion crop", "lg": "true-lesion crop (oracle)", "c": "centre crop (control)",
             "r": "random crop (control)"}


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="folders searched for */results.json + best.pt")
    ap.add_argument("--exclude", default="", help="regex: skip runs whose folder name matches")
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--cache-dir", required=True, help="train_cls.py image cache (img/ and mask/)")
    ap.add_argument("--pred-dir", required=True, help="segmenter probability maps (probs/*.png)")
    ap.add_argument("--out", default="tta-eval")
    ap.add_argument("--images-per-batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--min-train", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images per split")
    ap.add_argument("--analyze-only", action="store_true")
    return ap.parse_args()


def box_of(m):
    """(y0, y1, x0, x1) of the True pixels of a 2-D bool array, or None when there are none."""
    ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
    if len(ys) == 0:
        return None
    return int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1


def crop_box(H, W, a, box=None, rng=None):
    """(y0, x0, h, w): crop of area fraction a with the image's aspect ratio. box: centre the crop
    on this (y0, y1, x0, x1) and grow it to contain the box; rng: random position; else centre."""
    h, w = max(1, round(H * a ** 0.5)), max(1, round(W * a ** 0.5))
    if box is not None:
        h, w = min(H, max(h, box[1] - box[0])), min(W, max(w, box[3] - box[2]))
        cy, cx = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    else:
        cy, cx = H / 2, W / 2
    if rng is not None:
        return int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1)), h, w
    y0 = int(round(min(max(cy - h / 2, 0), H - h)))
    x0 = int(round(min(max(cx - w / 2, 0), W - w)))
    return y0, x0, h, w


def image_info(stem, cache, pred_dir):
    """Image (uint8 C,H,W), crop boxes of every base view, and lesion statistics of one image."""
    a = np.array(Image.open(cache / "img" / f"{stem}.jpg").convert("RGB"))
    H, W = a.shape[:2]
    gt = np.array(Image.open(cache / "mask" / f"{stem}.png")) > 127
    if gt.shape != (H, W):
        gt = np.array(Image.fromarray(gt.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    # 8-bit probability map, bilinear to the cached size, threshold 0.5 (as train_cls --mode pred_mask)
    pm = np.array(Image.open(pred_dir / f"{stem}.png").resize((W, H), Image.BILINEAR)) >= 128
    bp, bg = box_of(pm), box_of(gt)
    crops = {"full": (0, 0, H, W)}
    for ar in AREAS:
        crops[f"lp{ar:g}"] = crop_box(H, W, ar, bp)          # no predicted lesion -> centre crop
        crops[f"lg{ar:g}"] = crop_box(H, W, ar, bg)
        crops[f"c{ar:g}"] = crop_box(H, W, ar)
        crops[f"r{ar:g}"] = crop_box(H, W, ar, rng=np.random.default_rng(zlib.crc32(f"{stem}|{ar}".encode())))
    area = lambda b: 0.0 if b is None else (b[1] - b[0]) * (b[3] - b[2]) / (H * W)
    info = dict(H=H, W=W, gt_frac=float(gt.mean()), pred_frac=float(pm.mean()), no_pred=bp is None,
                pred_box_frac=area(bp), gt_box_frac=area(bg))
    return torch.from_numpy(a).permute(2, 0, 1), crops, info


class Views(torch.utils.data.Dataset):
    def __init__(self, stems, cache, pred_dir, size):
        self.stems, self.cache, self.pred_dir = stems, Path(cache), Path(pred_dir)
        self.resize = v2.Resize((size, size), antialias=True)       # = train_cls test transform

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        img, crops, _ = image_info(self.stems[i], self.cache, self.pred_dir)
        out = []
        for b in BASE:
            y0, x0, h, w = crops[b]
            v = self.resize(img[:, y0:y0 + h, x0:x0 + w])
            out += [v, torch.flip(v, dims=[-1])]
        return torch.stack(out)                                       # V x 3 x S x S, uint8


def compute(args, runs, parts, out):
    device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")
    amp = device.type == "cuda"
    mean, std = T.MEAN.to(device), T.STD.to(device)
    sizes = sorted({r["args"]["img_size"] for _, r in runs})
    for size in sizes:
        todo = [(d, r) for d, r in runs if r["args"]["img_size"] == size and not (out / "logits" / f"{d.name}.npz").exists()]
        if not todo:
            continue
        t0 = time.time()
        models = []
        for d, r in todo:
            m = T.make_model(r["args"], len(r["classes"]), pretrained=False)
            m.load_state_dict(torch.load(d / "best.pt", map_location="cpu", weights_only=True))
            models.append(m.to(device).eval())
        res = {d.name: {} for d, _ in todo}
        for split, df in parts.items():
            dl = torch.utils.data.DataLoader(Views(df["stem"].tolist(), args.cache_dir, args.pred_dir, size),
                                             batch_size=args.images_per_batch, num_workers=args.workers)
            acc = {d.name: [] for d, _ in todo}
            with torch.no_grad():
                for x in dl:
                    B, V = x.shape[:2]
                    xb = (x.view(B * V, 3, size, size).to(device).float() / 255 - mean) / std
                    with torch.autocast(device.type, enabled=amp):
                        for (d, _), m in zip(todo, models):
                            o = m(xb)
                            o = o[0] if isinstance(o, tuple) else o          # lsc: (logits, lesion map)
                            acc[d.name].append(o.float().view(B, V, -1).cpu())
            for name in acc:
                res[name][split] = torch.cat(acc[name]).numpy()
        for (d, r), name in zip(todo, res):
            np.savez_compressed(out / "logits" / f"{name}.npz", views=np.array(VIEWS),
                                **{s: v.astype(np.float16) for s, v in res[name].items()})
            full = res[name]["test"][:, VIEWS.index("full")]
            yt = parts["test"]["y"].to_numpy()
            print(f"  {name}: full-view test acc {(full.argmax(1) == yt).mean():.4f} "
                  f"(results.json {r['test']['accuracy']:.4f})", flush=True)
        print(f"size {size}: {len(todo)} runs x {len(VIEWS)} views in {time.time() - t0:.0f} s", flush=True)
        del models
        if amp:
            torch.cuda.empty_cache()


def softmax(l):
    l = l.astype(np.float32)
    e = np.exp(l - l.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def f1(y, p):
    return f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)


def combo(P, kind=None, a=None, lam=0.0, flip=True):
    """Probabilities (N x C) of a view combination from per-view probabilities P (N x V x C)."""
    full = P[:, [VIEWS.index("full")] + ([VIEWS.index("full_h")] if flip else [])].mean(1)
    if kind is None or lam == 0:
        return full
    crop = P[:, [VIEWS.index(f"{kind}{a:g}"), VIEWS.index(f"{kind}{a:g}_h")]].mean(1)
    return (1 - lam) * full + lam * crop


def analyze(out, parts, backbone_of):
    yv, yt = parts["val"]["y"].to_numpy(), parts["test"]["y"].to_numpy()
    info = pd.read_csv(out / "images.csv")
    te = info[info["split"] == "test"].reset_index(drop=True)
    size = np.where(te["gt_frac"] < 0.05, "small", np.where(te["gt_frac"] <= 0.20, "medium", "large"))
    P = {}
    for f in sorted((out / "logits").glob("*.npz")):
        z = np.load(f)
        assert list(z["views"]) == VIEWS, f
        P[f.stem] = (softmax(z["val"]), softmax(z["test"]))
    summary = {}
    for bb in sorted({backbone_of(n) for n in P}):
        names = [n for n in P if backbone_of(n) == bb]
        rows = []

        def evaluate(label, **kw):
            pv = [combo(P[n][0], **kw) for n in names]
            pt = [combo(P[n][1], **kw) for n in names]
            ev, et = np.mean(pv, 0), np.mean(pt, 0)
            return dict(combo=label, **{k: v for k, v in kw.items()},
                        val_f1=np.mean([f1(yv, p.argmax(1)) for p in pv]) * 100,
                        test_acc_runs=[float((p.argmax(1) == yt).mean() * 100) for p in pt],
                        test_f1=np.mean([f1(yt, p.argmax(1)) for p in pt]) * 100,
                        ens_val_f1=f1(yv, ev.argmax(1)) * 100, ens_test_acc=(et.argmax(1) == yt).mean() * 100,
                        ens_test_f1=f1(yt, et.argmax(1)) * 100,
                        ens_test_acc_by_size={b: float((et.argmax(1) == yt)[size == b].mean() * 100)
                                              for b in ("small", "medium", "large")},
                        _ens=(ev, et))
        base = evaluate("full", flip=False)
        flip = evaluate("full + mirror", flip=True)
        rows += [base, flip]
        chosen = {}
        for k in KINDS:
            cands = [evaluate(f"{KIND_NAME[k]} a={a:g} lam={lam:g}", kind=k, a=a, lam=lam)
                     for a in AREAS for lam in LAMS]
            best = max(cands, key=lambda r: r["val_f1"])          # chosen on validation only
            chosen[k] = best
            rows += cands
        print(f"\n=== {bb}: {len(names)} runs (single-run means; 'ens' = probability average over the runs)")
        print(f"{'combination':48s} val F1  test acc  test F1 | ens val F1  ens test acc  F1 | ens acc small/med/large")
        for r in rows:
            ta = np.mean(r["test_acc_runs"])
            sz = " / ".join(f"{r['ens_test_acc_by_size'][b]:.1f}" for b in ("small", "medium", "large"))
            print(f"{r['combo']:48s} {r['val_f1']:6.2f}  {ta:7.2f}  {r['test_f1']:6.2f} | {r['ens_val_f1']:9.2f}  "
                  f"{r['ens_test_acc']:11.2f}  {r['ens_test_f1']:5.2f} | {sz}")
        print("chosen on validation (per crop kind), test accuracy change vs full + mirror, paired over runs:")
        out_bb = {"runs": names, "full": base, "flip": flip, "chosen": {}}
        for k, r in chosen.items():
            d = np.array(r["test_acc_runs"]) - np.array(flip["test_acc_runs"])
            p = stats.ttest_rel(r["test_acc_runs"], flip["test_acc_runs"]).pvalue if len(d) > 1 else float("nan")
            print(f"  {KIND_NAME[k]:28s} {r['combo']:48s} val F1 {r['val_f1'] - flip['val_f1']:+.2f} | test acc "
                  f"{d.mean():+.2f} ({(d > 0).sum()}/{len(d)} runs up, p={p:.3g}) | ensemble test acc "
                  f"{r['ens_test_acc'] - flip['ens_test_acc']:+.2f}")
            out_bb["chosen"][k] = r
        summary[bb] = out_bb
    # DINOv2 + B0 mixture (B0 weight chosen on validation), with and without the chosen lesion crop
    bbs = sorted(summary)
    if len(bbs) == 2:
        for label, key in [("full + mirror", None), ("predicted-lesion crop", "lp")]:
            ev = [summary[b]["flip"]["_ens"] if key is None else summary[b]["chosen"][key]["_ens"] for b in bbs]
            best = max(((f1(yv, ((1 - w) * ev[0][0] + w * ev[1][0]).argmax(1)), w) for w in np.linspace(0, 1, 21)))
            w = best[1]
            pt = (1 - w) * ev[0][1] + w * ev[1][1]
            print(f"\nmix {bbs[0]} + {bbs[1]} ({label}), weight of {bbs[1]} {w:.2f} chosen on val F1 {best[0] * 100:.2f}: "
                  f"test acc {(pt.argmax(1) == yt).mean() * 100:.2f}, F1 {f1(yt, pt.argmax(1)) * 100:.2f}, top-5 "
                  f"{(np.argsort(-pt, 1)[:, :5] == yt[:, None]).any(1).mean() * 100:.2f}")
            summary[f"mix ({label})"] = dict(weight=float(w), val_f1=float(best[0] * 100),
                                             test_acc=float((pt.argmax(1) == yt).mean() * 100))
    strip = lambda o: {k: strip(v) for k, v in o.items() if k != "_ens"} if isinstance(o, dict) else o
    json.dump(strip(summary), open(out / "summary.json", "w"), indent=1, default=float)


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
                    or (args.exclude and re.search(args.exclude, rj.parent.name))):
                continue
            if r["classes"] != list(classes):
                print(f"SKIP {rj.parent.name}: class list differs")
                continue
            runs.append((rj.parent, r))
    print(f"{len(runs)} runs; val {len(parts['val'])} / test {len(parts['test'])} images; {len(VIEWS)} views", flush=True)

    if not (out / "images.csv").exists() or args.limit:
        rows = []
        for split, d in parts.items():
            for stem, y in zip(d["stem"], d["y"]):
                rows.append(dict(split=split, stem=stem, y=int(y), **image_info(stem, Path(args.cache_dir), Path(args.pred_dir))[2]))
        info = pd.DataFrame(rows)
        info.to_csv(out / "images.csv", index=False)
        for split in parts:
            s = info[info["split"] == split]
            print(f"{split}: no predicted lesion in {int(s['no_pred'].sum())} images; median box area "
                  f"predicted {s['pred_box_frac'].median():.2f}, true {s['gt_box_frac'].median():.2f}", flush=True)
    if not args.analyze_only:
        compute(args, runs, parts, out)
    analyze(out, parts, backbone_label)


if __name__ == "__main__":
    main()
