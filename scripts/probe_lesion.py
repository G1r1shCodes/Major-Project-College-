#!/usr/bin/env python3
"""
Linear lesion probe: how well can lesion location be read from a FROZEN backbone's feature map?

A fresh 1x1 conv (the same lesion head that --mode lsc uses) is trained on frozen, channel-
standardised features of the training images with the lsc lesion loss (BCE + soft Dice against
the mask averaged into the feature grid). The epoch is chosen on validation soft Dice and soft
Dice is reported on test. One model per call, so run_jobs.py can spread calls over GPUs.

  --model pretrained:<timm arch>@<img size>   backbone as pretrained, no fine-tuning
  --model run:<run folder>                    a trained train_cls.py run (results.json + best.pt)

Why: lesion supervision helped EfficientNet-B0 but not DINOv2. If DINOv2's features already
encode lesion location without lesion training (probe Dice of the reference run close to that of
the lesion-supervised run) while B0's do not, the lesion loss has less to add for DINOv2.
Compare probes WITHIN a backbone: B0 maps are 10x10 and DINOv2 maps 20x20, and soft Dice depends
on the grid, so the "common grid" score (predictions upsampled to 40x40) is given for reference.

    python probe_lesion.py --model run:/kaggle/input/.../lsc-gap-w0-gt-f1_efficientnet_b0_s0
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cls as T  # noqa: E402


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="pretrained:<arch>@<size> or run:<folder>")
    ap.add_argument("--data")
    ap.add_argument("--splits")
    ap.add_argument("--cache-dir", default="/kaggle/working/cache" if T.ON_KAGGLE else "cache")
    ap.add_argument("--out", default="/kaggle/working/probe" if T.ON_KAGGLE else "probe")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-only", action="store_true", help="build the image cache and exit")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use N images per split")
    return ap.parse_args()


def spatial(trunk, f):
    """(B, C, h, w) feature map; ViT token sequences are reshaped to the patch grid."""
    if f.ndim == 4:
        return f
    t = f[:, getattr(trunk, "num_prefix_tokens", 1):]
    h = int(round(t.shape[1] ** 0.5))
    return t.transpose(1, 2).reshape(t.shape[0], t.shape[2], h, t.shape[1] // h)


def load_trunk(spec, n_cls):
    """Return (trunk, img_size, name, info) for a model spec."""
    kind, val = spec.split(":", 1)
    if kind == "pretrained":
        arch, size = val.rsplit("@", 1)
        trunk = T.timm_create(arch, True, int(size), num_classes=0)
        return trunk, int(size), f"pretrained_{arch}", {"arch": arch}
    run = Path(val)
    r = json.load(open(run / "results.json"))
    a = r["args"]
    model = T.make_model(a, n_cls, pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    trunk = model.trunk if isinstance(model, T.LesionSupervisedNet) else model
    info = {"arch": a["arch"], "mode": a["mode"], "seg_weight": a.get("seg_weight"),
            "mask_source": a.get("mask_source"), "seed": a.get("seed"),
            "train_lesion_soft_dice": r.get("lesion_map_soft_dice")}
    return trunk, a["img_size"], run.name, info


@torch.no_grad()
def extract(trunk, ds, device, args):
    """Frozen features (fp16, CPU) and lesion targets averaged into the feature grid."""
    dl = torch.utils.data.DataLoader(ds, args.batch, num_workers=args.workers, pin_memory=True)
    feats, tgts, full = [], [], []
    for b in dl:
        x, m = b[0].to(device, non_blocking=True), b[3].float()
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            f = spatial(trunk, trunk.forward_features(x))
        feats.append(f.half().cpu())
        tgts.append(F.adaptive_avg_pool2d(m, f.shape[-2:]).half())
        full.append(F.adaptive_avg_pool2d(m, (40, 40)).half())
    return torch.cat(feats), torch.cat(tgts), torch.cat(full)


def dice_scores(head, X, Y, Yc, mu, sd, device, bs=256):
    """Mean per-image soft Dice on the native grid and on a common 40x40 grid."""
    head.eval()
    d, dc = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            s = head(((X[i:i + bs].to(device).float()) - mu) / sd)
            d.append(T.soft_dice(s, Y[i:i + bs].to(device).float()).cpu())
            su = F.interpolate(s.float(), size=(40, 40), mode="bilinear", align_corners=False)
            dc.append(T.soft_dice(su, Yc[i:i + bs].to(device).float()).cpu())
    return float(torch.cat(d).mean()), float(torch.cat(dc).mean())


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ns = SimpleNamespace(data=args.data, splits=args.splits, min_train=15, limit=args.limit)
    data_root, df, classes = T.load_table(ns)
    cache = Path(args.cache_dir)
    T.build_cache(data_root, df, cache, 512)
    if args.cache_only:
        print("cache ready; exiting (--cache-only)")
        return
    t0 = time.time()
    trunk, size, name, info = load_trunk(args.model, len(classes))
    trunk = trunk.to(device).eval()
    tf = T.transforms(size)[1]
    split = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    data = {s: extract(trunk, T.PlantDS(d, cache, "lsc", tf, False, None, 0), device, args)
            for s, d in split.items()}
    del trunk
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def to_dev(t):
        """Keep features on the GPU when they fit (much faster batching); else stay on CPU."""
        try:
            return t.to(device)
        except torch.cuda.OutOfMemoryError:
            return t

    data = {s: tuple(to_dev(t) for t in v) for s, v in data.items()}
    Xtr, Ytr, _ = data["train"]
    C, h, w = Xtr.shape[1:]
    # channel standardisation from train statistics (a linear map, so it only eases optimisation)
    mu = Xtr.float().mean((0, 2, 3), keepdim=True)
    sd = Xtr.float().std((0, 2, 3), keepdim=True).clamp(min=1e-6)
    mu, sd = mu.to(device), sd.to(device)
    head = nn.Conv2d(C, 1, 1).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(args.seed)
    best, hist = None, []
    for ep in range(args.epochs):
        head.train()
        for idx in torch.randperm(len(Xtr), generator=g).split(256):
            x = (Xtr[idx.to(Xtr.device)].to(device).float() - mu) / sd
            t = Ytr[idx.to(Ytr.device)].to(device).float()
            loss = T.lesion_loss(head(x), t, torch.ones(len(idx), device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        v, vc = dice_scores(head, *data["val"], mu, sd, device)
        hist.append(v)
        if best is None or v > best[0]:
            te, tec = dice_scores(head, *data["test"], mu, sd, device)
            best = (v, vc, te, tec, ep)
    res = {"model": args.model, "name": name, "grid": [h, w], "channels": C, "img_size": size,
           **info, "best_epoch": best[4], "val_soft_dice": best[0], "val_soft_dice_40": best[1],
           "test_soft_dice": best[2], "test_soft_dice_40": best[3], "val_curve": hist,
           "minutes": round((time.time() - t0) / 60, 1)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"{name}.json", "w"), indent=1)
    print(f"{name}: grid {h}x{w}, test soft Dice {best[2]:.3f} (40x40: {best[3]:.3f}), "
          f"val {best[0]:.3f}, epoch {best[4]}, {res['minutes']} min")


if __name__ == "__main__":
    main()
