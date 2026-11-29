#!/usr/bin/env python3
"""
Binary lesion segmenter (DeepLabV3+, ResNet-50) for the lesion-aware study.

It produces two things:
  1. segmentation results (Dice / IoU) for the paper, and
  2. lesion PROBABILITY MAPS for every image, used by train_cls.py
     --mode pred_mask / prob_map  (Experiment C).

Why out-of-fold (OOF) predictions are needed
  If the segmenter is trained on the training images and then predicts those same
  images, its masks are almost perfect there (it has memorised them) but noticeably
  worse on val/test. A classifier trained on such masks learns to trust masks that are
  better than anything it will see at test time. So training-set masks come from K
  models that never saw the image (K-fold, near-duplicate groups kept in one fold),
  and val/test masks come from one model trained on the whole training set.

Kaggle (GPU, Internet ON):
    !pip install -q segmentation-models-pytorch
    !python train_seg.py --fold 0     # ... --fold 4  -> OOF maps for train images
    !python train_seg.py --fold -1    # full model   -> maps for val + test, paper metrics
  The six runs can be spread over several sessions; each writes into <out>/probs/.
  Save <out>/probs as a Kaggle dataset output so later notebooks can use it.
  Cheaper option: --n-folds 3 (4 runs instead of 6).

Notes
  * masks are binarised (> 0): the raw PNGs store the class id.
  * all non-excluded images are used, including label_conflict ones and rare
    classes; lesion masks do not depend on which disease label is right.
  * metrics are computed at --img-size x --img-size; probability maps are saved at
    that size as 8-bit PNGs (prob * 255) and resized back by train_cls.py.
  * PlantSeg's paper reports multi-class mIoU; our binary lesion IoU is a different
    number and must not be compared with it directly.
"""
import argparse, csv, json, math, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cls import MEAN, STD, ON_KAGGLE, build_cache, find, seed_everything, preload  # noqa: E402
from train_cls import transforms as cls_transforms  # noqa: E402

try:
    import segmentation_models_pytorch as smp
except ImportError:
    sys.exit("missing package: pip install segmentation-models-pytorch")


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=-1, help="-1 = full model; 0..K-1 = OOF fold")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--data")
    ap.add_argument("--splits")
    ap.add_argument("--out", default="/kaggle/working/seg" if ON_KAGGLE else "seg")
    ap.add_argument("--cache-dir", default="/kaggle/working/cache" if ON_KAGGLE else "cache")
    ap.add_argument("--cache-size", type=int, default=512)
    ap.add_argument("--encoder", default="resnet50")
    ap.add_argument("--img-size", type=int, default=384, help="must be divisible by 16")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: N images per split")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--cache-only", action="store_true", help="build the image cache and exit")
    a = ap.parse_args()
    assert a.img_size % 16 == 0, "--img-size must be divisible by 16"
    return a


def load_table(args):
    data_root = find("Metadata.csv", args.data and str(Path(args.data) / "Metadata.csv")).parent
    df = pd.read_csv(find("splits.csv", args.splits))
    df = df[df["split"] != "excluded"].copy()
    df["stem"] = df["name"].map(lambda s: Path(s).stem)
    # group-aware folds over TRAIN: near-duplicates always land in the same fold
    key = np.where(df["dup_group"].isna(), "s_" + df["stem"], "g_" + df["dup_group"].astype(str))
    is_tr = (df["split"] == "train").to_numpy()
    groups = sorted(set(key[is_tr]))
    np.random.default_rng(0).shuffle(groups)
    fold_of = {g: i % args.n_folds for i, g in enumerate(groups)}
    df["fold"] = [fold_of[k] if t else -1 for k, t in zip(key, is_tr)]
    if args.limit:
        df = pd.concat([g.sample(min(len(g), args.limit), random_state=0)
                        for _, g in df.groupby("split")])
    return data_root, df.reset_index(drop=True)


class SegDS(torch.utils.data.Dataset):
    def __init__(self, stems, cache, tf, store=None):
        self.stems, self.cache, self.tf, self.store = stems, cache, tf, store

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        s = self.stems[i]
        if self.store is not None and s in self.store:       # decoded once into RAM (same pixels)
            img, m = self.store[s]
        else:
            img = np.array(Image.open(self.cache / "img" / f"{s}.jpg").convert("RGB"))
            m = np.array(Image.open(self.cache / "mask" / f"{s}.png")) > 127
        x, m = self.tf(tv_tensors.Image(torch.from_numpy(img).permute(2, 0, 1)),
                       tv_tensors.Mask(torch.from_numpy(m.astype(np.uint8))[None]))
        return (x.float() / 255 - MEAN) / STD, m.float(), i


def transforms(size):
    """Same 'basic' augmentation as the classifier (crop, flips, colour jitter with FastHue)."""
    return cls_transforms(size, "basic")


def loss_fn(logit, m):
    bce = F.binary_cross_entropy_with_logits(logit, m)
    p = torch.sigmoid(logit)
    inter = (p * m).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


SIZE_BINS = [("small (<5%)", 0, 0.05), ("medium (5-20%)", 0.05, 0.20), ("large (>20%)", 0.20, 1.01)]


@torch.no_grad()
def evaluate(model, dl, device, amp, thr, stems, write_dir=None):
    model.eval()
    dice, iou, frac = [], [], []
    I = P = G = 0.0
    for x, m, idx in dl:
        with torch.autocast(device.type, enabled=amp):
            prob = torch.sigmoid(model(x.to(device, non_blocking=True)).float()).cpu()[:, 0]
        g = m[:, 0] > 0.5
        b = prob >= thr
        inter = (b & g).sum((1, 2)).float()
        pb, gs = b.sum((1, 2)).float(), g.sum((1, 2)).float()
        one = torch.ones_like(inter)
        dice.append(torch.where(pb + gs > 0, 2 * inter / (pb + gs).clamp(min=1), one))
        iou.append(torch.where(pb + gs - inter > 0, inter / (pb + gs - inter).clamp(min=1), one))
        frac.append(gs / g[0].numel())
        I, P, G = I + inter.sum().item(), P + pb.sum().item(), G + gs.sum().item()
        if write_dir is not None:
            for k, j in enumerate(idx.tolist()):
                Image.fromarray((prob[k].numpy() * 255).round().astype(np.uint8)).save(
                    write_dir / f"{stems[j]}.png")
    dice, iou, frac = torch.cat(dice).numpy(), torch.cat(iou).numpy(), torch.cat(frac).numpy()
    res = {"dice_mean": float(dice.mean()), "iou_mean": float(iou.mean()),
           "dice_global": 2 * I / max(P + G, 1), "iou_global": I / max(P + G - I, 1),
           "n": int(len(dice)), "by_lesion_size": {}}
    for name, lo, hi in SIZE_BINS:
        sel = (frac >= lo) & (frac < hi)
        res["by_lesion_size"][name] = {"n": int(sel.sum()),
                                       "dice_mean": float(dice[sel].mean()) if sel.any() else None}
    return res


def main():
    args = get_args()
    seed_everything(args.seed + 100 * (args.fold + 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    data_root, df = load_table(args)
    cache = Path(args.cache_dir)
    build_cache(data_root, df, cache, args.cache_size)
    if args.cache_only:
        print("cache ready; exiting (--cache-only)")
        return

    tr_all = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    if args.fold < 0:
        tag, tr = "full", tr_all
        targets = [("val", va), ("test", df[df["split"] == "test"])]
    else:
        assert args.fold < args.n_folds
        tag, tr = f"fold{args.fold}", tr_all[tr_all["fold"] != args.fold]
        targets = [("oof_train", tr_all[tr_all["fold"] == args.fold])]
    run_dir = Path(args.out) / tag
    prob_dir = Path(args.out) / "probs"
    run_dir.mkdir(parents=True, exist_ok=True)
    prob_dir.mkdir(parents=True, exist_ok=True)

    tf_tr, tf_te = transforms(args.img_size)
    store = preload(cache, df["stem"].tolist(), with_masks=True) if os.name == "posix" else None
    common = dict(num_workers=args.workers, pin_memory=amp, persistent_workers=args.workers > 0)
    g = torch.Generator().manual_seed(args.seed)
    train_dl = torch.utils.data.DataLoader(SegDS(tr["stem"].tolist(), cache, tf_tr, store), args.batch,
                                           shuffle=True, drop_last=True, generator=g, **common)
    va_stems = va["stem"].tolist()
    val_dl = torch.utils.data.DataLoader(SegDS(va_stems, cache, tf_te, store), args.batch, **common)

    model = smp.DeepLabV3Plus(encoder_name=args.encoder, classes=1,
                              encoder_weights=None if args.no_pretrained else "imagenet").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps, warm = args.epochs * len(train_dl), len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=amp)

    print(f"[{tag}] device {device} | train {len(tr)} | val {len(va)} | "
          f"predict {[(n, len(d)) for n, d in targets]}")
    best, best_ep, t0 = -1.0, -1, time.time()
    with open(run_dir / "log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_dice", "val_iou", "sec"])
        for ep in range(args.epochs):
            model.train()
            tot, n = 0.0, 0
            for x, m, _ in train_dl:
                x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
                with torch.autocast(device.type, enabled=amp):
                    loss = loss_fn(model(x).float(), m)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update(); sched.step()
                tot += loss.item() * len(x); n += len(x)
            rv = evaluate(model, val_dl, device, amp, args.thr, va_stems)
            w.writerow([ep, f"{tot / max(n, 1):.4f}", f"{rv['dice_mean']:.4f}",
                        f"{rv['iou_mean']:.4f}", f"{time.time() - t0:.0f}"]); f.flush()
            flag = ""
            if rv["dice_mean"] > best:
                best, best_ep, flag = rv["dice_mean"], ep, " *"
                torch.save(model.state_dict(), run_dir / "best.pt")
            print(f"ep {ep:02d} loss {tot / max(n, 1):.3f} | val Dice {rv['dice_mean']:.3f} "
                  f"IoU {rv['iou_mean']:.3f}{flag} | {time.time() - t0:.0f}s")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    res = {"args": vars(args), "tag": tag, "best_epoch": best_ep,
           "train_minutes": round((time.time() - t0) / 60, 1),
           "gpu": torch.cuda.get_device_name(0) if amp else "cpu"}
    for name, d in [("val", va)] + [t for t in targets if t[0] != "val"]:
        stems = d["stem"].tolist()
        dl = torch.utils.data.DataLoader(SegDS(stems, cache, tf_te, store), args.batch, **common)
        write = prob_dir if any(name == t[0] for t in targets) else None
        res[name] = evaluate(model, dl, device, amp, args.thr, stems, write)
        print(f"{name}: Dice {res[name]['dice_mean']:.3f} IoU {res[name]['iou_mean']:.3f} "
              f"(global IoU {res[name]['iou_global']:.3f})"
              + (f" -> wrote {len(stems)} maps" if write else ""))
    json.dump(res, open(run_dir / "results.json", "w"), indent=2)
    done = len(list(prob_dir.glob("*.png")))
    print(f"saved {run_dir}; probability maps now in {prob_dir}: {done} of {len(df)} images")


if __name__ == "__main__":
    main()
