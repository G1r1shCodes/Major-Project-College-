#!/usr/bin/env python3
"""
Disease classifier for the lesion-aware study. ONE script for every experiment, so
all conditions share the same data, augmentation, schedule and evaluation.

--mode
  image            Exp A  baseline: RGB only
  gt_mask          Exp B  RGB + ground-truth lesion mask as a 4th channel (oracle)
  random_mask      Exp D  RGB + lesion mask of a DIFFERENT random training image
                          (same shapes/area distribution, wrong location) - control
  lesion_only      Exp E  only lesion pixels visible (rest set to the ImageNet mean)
  background_only  Exp E  lesion pixels hidden, everything else visible
  pred_mask        Exp C  RGB + segmenter mask thresholded at 0.5 (needs --pred-dir)
  prob_map         Exp C  RGB + segmenter lesion probability as a soft 4th channel
                          (--pred-dir = the probs/ folder written by train_seg.py;
                           train images must have OUT-OF-FOLD maps, see train_seg.py)
  lsc              PROPOSED lesion-supervised classifier. Input = RGB only; masks are used
                   as TRAINING targets only, so inference needs no mask. EfficientNet trunk +
                   1x1 lesion head on the last feature map, loss = CE + seg_weight*(BCE+Dice).
                     --pool gap      classifier sees global average pooling (head = auxiliary task)
                     --pool lesion   classifier sees [GAP, lesion-weighted average pooling]
                     --seg-weight 0  no mask supervision (with --pool lesion: unsupervised attention)
                     --mask-source random  supervise with ANOTHER image's mask (control)
                     --mask-frac 0.25      only 25% of train images get a mask (annotation budget)
                   lsc --pool gap --seg-weight 0 differs from --mode image only by a Dropout(0.2)
                   before the classifier and an unused 1x1 lesion conv. It is the REFERENCE for
                   all lsc variants (same head); compare lsc runs against it, not against image.

Backbones: any timm model. ViTs (e.g. vit_small_patch14_dinov2.lvd142m) get --img-size passed
to timm (use a multiple of the patch size, e.g. 280 = 20 x 14); lsc then works on the patch-token
grid. Pre-trained ViTs need a lower backbone LR: --backbone-lr-mult 0.1 trains the backbone at
lr*0.1 and the new heads at lr.

Kaggle notebook (GPU T4/P100, Internet ON so timm can fetch ImageNet weights):
    !pip install -q timm            # usually already installed
    !python /kaggle/input/<scripts>/train_cls.py --mode image --seed 0
    !python /kaggle/input/<scripts>/train_cls.py --mode image --seed 1
    !python /kaggle/input/<scripts>/train_cls.py --mode image --seed 2

Data rules applied here (see check_masks.py / make_splits.py):
  * split comes from splits.csv; rows with split == "excluded" are dropped
  * rows with label_conflict == True are dropped (same photo, two disease labels)
  * classes with fewer than --min-train training images are dropped; the list of
    kept classes is saved, so every run uses exactly the same label set
  * masks are BINARISED when cached (raw masks store the class id = label leak)

Outputs in <out>/<mode>_<arch>_s<seed>/:
  results.json       config, class list, val/test metrics
  log.csv            per-epoch train loss and val metrics
  test_preds.csv     per-image prediction, confidence, correctness
  test_logits.npy    raw logits (for paired significance tests between modes)
  best.pt            weights of the epoch with the best val macro-F1 (--trainval: the last epoch)
"""
import argparse, csv, json, math, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from torchvision import tv_tensors
from torchvision.transforms import v2
import timm

MODES = ["image", "gt_mask", "random_mask", "lesion_only", "background_only", "pred_mask", "prob_map",
         "lsc"]
FOUR_CH = ("gt_mask", "random_mask", "pred_mask", "prob_map")
PRED = ("pred_mask", "prob_map")
SPLIT_DIR = {"train": "train", "val": "val", "test": "test"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
ON_KAGGLE = Path("/kaggle/working").exists()


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="image")
    ap.add_argument("--data", help="folder with Metadata.csv (auto-found on Kaggle)")
    ap.add_argument("--splits", help="splits.csv from make_splits.py (auto-found on Kaggle)")
    ap.add_argument("--pred-dir", help="probs/ folder from train_seg.py (pred_mask / prob_map)")
    ap.add_argument("--out", default="/kaggle/working/runs" if ON_KAGGLE else "runs")
    ap.add_argument("--cache-dir", default="/kaggle/working/cache" if ON_KAGGLE else "cache")
    ap.add_argument("--cache-size", type=int, default=512, help="longest side of cached images")
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--img-size", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=1.0, help="warm-up epochs")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--aug", choices=["basic", "strong"], default="basic", help="see transforms()")
    ap.add_argument("--loss", choices=["ce", "la"], default="ce",
                    help="la = logit-adjusted CE (Menon et al., ICLR 2021) for class imbalance")
    ap.add_argument("--tta", action="store_true", help="average logits of image and its mirror at val/test")
    ap.add_argument("--preload", choices=["auto", "on", "off"], default="auto",
                    help="decode all images into RAM once (auto = on Linux/Kaggle, off on Windows)")
    ap.add_argument("--min-train", type=int, default=15, help="drop classes with fewer train images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    ap.add_argument("--init-ckpt", help="timm checkpoint to start the backbone from instead of timm's "
                                        "pretrained weights (e.g. the PlantCLEF2024 DINOv2); head not loaded")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.0,
                    help="cap PyTorch GPU memory at this share of the card (0 = no cap); for small GPUs "
                         "on Windows, whose drivers otherwise spill into slow system memory")
    ap.add_argument("--cudnn-benchmark", type=int, choices=[0, 1], default=1,
                    help="1 = cuDNN autotuning (default); 0 = off, smaller workspaces")
    ap.add_argument("--eval-workers", type=int, default=-1,
                    help="DataLoader workers for val/test (-1: same as --workers). 0 saves memory on "
                         "Windows, where each persistent worker is a full process with its own torch")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use N images per split")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--cache-only", action="store_true", help="build the image cache and exit")
    # lsc (lesion-supervised classifier) options
    ap.add_argument("--pool", choices=["gap", "lesion"], default="lesion")
    ap.add_argument("--seg-weight", type=float, default=1.0)
    ap.add_argument("--mask-source", choices=["gt", "random"], default="gt")
    ap.add_argument("--mask-frac", type=float, default=1.0)
    # backbone / recipe options (defaults reproduce the EfficientNet-B0 runs exactly)
    ap.add_argument("--drop-path", type=float, default=0.0, help="stochastic depth rate")
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0,
                    help="backbone LR = lr * this; new heads use lr")
    ap.add_argument("--layer-decay", type=float, default=1.0,
                    help="ViTs: layer-wise LR decay. Block i of L trains at lr * backbone_lr_mult * "
                         "decay^(L - i), patch/position embeddings and tokens at decay^(L + 1), the final "
                         "norm at decay^0 (1.0 = off, one backbone LR)")
    ap.add_argument("--lesion-crop-p", type=float, default=0.0,
                    help="--mode image: probability that a TRAINING image is first cut to a window "
                         "around its true lesion box (area fraction drawn from --lesion-crop-area, "
                         "grown to contain the box, centre jittered by up to 10%% of the image); the "
                         "usual random crop, flips and colour follow. Masks are used in training only")
    ap.add_argument("--lesion-crop-area", type=float, nargs=2, default=[0.2, 0.6])
    ap.add_argument("--token-pool", choices=["cls", "avg"], default="cls",
                    help="lsc with a ViT: the classifier sees the CLS token ('cls') or the mean of the "
                         "patch tokens that the lesion head also reads ('avg'); CNNs always use GAP")
    ap.add_argument("--mask-stem", choices=["widen", "split"], default="widen",
                    help="4-channel modes: 'widen' adds a zero mask channel to the first conv (its "
                         "filters train at the backbone LR); 'split' uses a separate zero-initialised "
                         "mask conv that trains at the head LR. Identical outputs at step 0")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="gradient checkpointing in the timm backbone (less GPU memory, ~30%% slower); "
                         "same results up to floating-point noise")
    ap.add_argument("--trainval", action="store_true",
                    help="final refit AFTER all choices were made on validation: train on train + val "
                         "with the fixed schedule and keep the LAST epoch (val is then training data, so "
                         "its metrics in results.json are not a selection signal). Test is still "
                         "evaluated once. Run folders get the suffix _trainval")
    ap.add_argument("--drop-stems", default="",
                    help="CSV with a 'stem' column: images left out of TRAINING only (e.g. "
                         "splits/train_conflicts.csv: the same photo under two labels inside the training "
                         "pool). The class set, validation and test are unchanged")
    ap.add_argument("--run-suffix", default="", help="appended to the run folder name")
    return ap.parse_args()


def find(name, given):
    if given:
        return Path(given)
    for base in [Path("/kaggle/working"), Path("/kaggle/input")]:
        if base.exists():
            hits = sorted(base.rglob(name))
            if hits:
                return hits[0]
    sys.exit(f"{name} not found; pass its path explicitly")


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # fast; tiny run-to-run noise is covered by using 3 seeds


# ---------------------------------------------------------------- data
def load_table(args):
    data_root = find("Metadata.csv", args.data and str(Path(args.data) / "Metadata.csv")).parent
    df = pd.read_csv(find("splits.csv", args.splits))
    n0 = len(df)
    df = df[df["split"] != "excluded"]
    df = df[~df["label_conflict"].astype(str).str.lower().eq("true")]
    counts = df[df["split"] == "train"]["disease"].value_counts()
    kept = sorted(counts[counts >= args.min_train].index)
    df = df[df["disease"].isin(kept)].copy()
    df["y"] = df["disease"].map({c: i for i, c in enumerate(kept)})
    df["stem"] = df["name"].map(lambda s: Path(s).stem)
    print(f"rows: {n0} -> {len(df)} after excluded/conflict/rare-class filters | classes: {len(kept)} "
          f"(dropped {len(counts) - len(kept)} with < {args.min_train} train images)")
    print("per split:", df["split"].value_counts().to_dict())
    if args.limit:
        df = pd.concat([g.sample(min(len(g), args.limit), random_state=0)
                        for _, g in df.groupby("split")])
    return data_root, df.reset_index(drop=True), kept


# EXIF orientation tag -> transpose (same table as PIL.ImageOps.exif_transpose). PlantSeg masks
# were drawn on the EXIF-rotated view: all 8 images with tag 6 have masks of the rotated size,
# and the one tag-3 image only lines up after a 180-degree turn (checked 2026-11-27).
EXIF_TRANSPOSE = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                  4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                  6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                  8: Image.Transpose.ROTATE_90}


def _cache_one(job):
    src_img, src_mask, dst_img, dst_mask, size = job
    if dst_img.exists() and dst_mask.exists():
        return None
    im = Image.open(src_img)
    rot = EXIF_TRANSPOSE.get(im.getexif().get(0x0112, 1))
    swap = rot in (Image.Transpose.TRANSPOSE, Image.Transpose.ROTATE_270,
                   Image.Transpose.TRANSVERSE, Image.Transpose.ROTATE_90)
    orig = im.size[::-1] if swap else im.size          # size as displayed = as annotated
    im.draft("RGB", (size, size))
    im = im.convert("RGB")
    if rot is not None:
        im = im.transpose(rot)
    s = size / max(im.size)
    if s < 1:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)
    m = Image.open(src_mask)
    warn = None if m.size == orig else f"{src_img.name}: mask {m.size} vs image {orig}"
    m = Image.fromarray(((np.array(m) > 0) * 255).astype(np.uint8))  # BINARISE: drop class id
    m = m.resize(im.size, Image.NEAREST)
    im.save(dst_img, quality=95)
    m.save(dst_mask)
    return warn


def build_cache(data_root, df, cache, size):
    (cache / "img").mkdir(parents=True, exist_ok=True)
    (cache / "mask").mkdir(parents=True, exist_ok=True)
    jobs = [(data_root / "images" / r.official_split / r.name,
             data_root / "annotations" / r.official_split / r.label_file,
             cache / "img" / f"{r.stem}.jpg", cache / "mask" / f"{r.stem}.png", size)
            for r in df.itertuples()]
    todo = [j for j in jobs if not (j[2].exists() and j[3].exists())]
    if todo:
        print(f"caching {len(todo)} images at <= {size}px (one-time) ...")
        t = time.time()
        with ThreadPoolExecutor(8) as ex:
            warns = [w for w in ex.map(_cache_one, todo) if w]
        print(f"  done in {time.time() - t:.0f}s; size mismatches: {len(warns)} {warns[:3]}")


def preload(cache, stems, with_masks):
    """Decode every cached image (and binary mask) once into RAM, so training epochs skip JPEG/PNG
    decoding. Pixels are identical to decoding on the fly. On Linux (Kaggle) the DataLoader worker
    processes share these arrays copy-on-write, so the memory is not duplicated per worker."""
    def one(s):
        a = np.array(Image.open(cache / "img" / f"{s}.jpg").convert("RGB"))
        m = (np.array(Image.open(cache / "mask" / f"{s}.png")) > 127) if with_masks else None
        return s, (a, m)
    t = time.time()
    with ThreadPoolExecutor(8) as ex:
        store = dict(ex.map(one, stems))
    gb = sum(a.nbytes + (0 if m is None else m.nbytes) for a, m in store.values()) / 1e9
    print(f"preloaded {len(store)} images{' + masks' if with_masks else ''} into RAM "
          f"({gb:.1f} GB) in {time.time() - t:.0f}s")
    return store


class PlantDS(torch.utils.data.Dataset):
    def __init__(self, df, cache, mode, tf, train, random_pool, seed, pred_dir=None,
                 mask_source="gt", supervised=frozenset(), store=None, lesion_crop_p=0.0,
                 lesion_crop_area=(0.2, 0.6)):
        self.lesion_crop_p, self.lesion_crop_area = lesion_crop_p, lesion_crop_area
        self.stems, self.y = df["stem"].tolist(), df["y"].tolist()
        self.pred_dir, self.store = pred_dir, store
        self.mask_source, self.supervised = mask_source, supervised
        self.cache, self.mode, self.tf, self.train = cache, mode, tf, train
        self.pool = random_pool
        # eval: a FIXED random partner per image, so val/test are identical across runs
        rng = np.random.default_rng(10_000 + seed)
        self.partner = rng.integers(len(random_pool), size=len(self.stems)) if random_pool else None

    def __len__(self):
        return len(self.stems)

    def _rgb(self, stem):
        if self.store is not None and stem in self.store:
            return self.store[stem][0]
        return np.array(Image.open(self.cache / "img" / f"{stem}.jpg").convert("RGB"))

    def _gt_mask(self, stem, hw):
        """Binary uint8 lesion mask of `stem`, resized (nearest) to hw = (H, W) when needed."""
        m = self.store[stem][1] if (self.store is not None and stem in self.store) else None
        if m is None:
            m = np.array(Image.open(self.cache / "mask" / f"{stem}.png")) > 127
        if m.shape != hw:
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((hw[1], hw[0]), Image.NEAREST)) > 127
        return m.astype(np.uint8)

    def _lesion_window(self, stem, a):
        """Training only (--lesion-crop-p): cut the image to a window around its TRUE lesion box."""
        H, W = a.shape[:2]
        m = self._gt_mask(stem, (H, W)).astype(bool)
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
        if len(ys) == 0:
            return a
        lo, hi = self.lesion_crop_area
        s = lo + (hi - lo) * float(torch.rand(()))
        h, w = max(1, round(H * s ** 0.5)), max(1, round(W * s ** 0.5))
        by0, by1, bx0, bx1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
        h, w = min(H, max(h, by1 - by0)), min(W, max(w, bx1 - bx0))
        cy = (by0 + by1) / 2 + (float(torch.rand(())) - 0.5) * 0.2 * H
        cx = (bx0 + bx1) / 2 + (float(torch.rand(())) - 0.5) * 0.2 * W
        y0, x0 = int(round(min(max(cy - h / 2, 0), H - h))), int(round(min(max(cx - w / 2, 0), W - w)))
        return np.ascontiguousarray(a[y0:y0 + h, x0:x0 + w])

    def __getitem__(self, i):
        a = self._rgb(self.stems[i])
        if self.train and self.lesion_crop_p > 0 and float(torch.rand(())) < self.lesion_crop_p:
            a = self._lesion_window(self.stems[i], a)       # --mode image only (checked in main)
        hw = a.shape[:2]
        img_t = tv_tensors.Image(torch.from_numpy(a).permute(2, 0, 1))
        if self.mode == "lsc":
            # RGB input; the mask is a TARGET, returned separately with a "has mask" flag
            src = self.stems[i]
            if self.train and self.mask_source == "random":
                j = int(torch.randint(len(self.pool), ()))
                src = self.pool[j] if self.pool[j] != src else self.pool[(j + 1) % len(self.pool)]
            mask = tv_tensors.Mask(torch.from_numpy(self._gt_mask(src, hw))[None])
            x, mask = self.tf(img_t, mask)
            x = (x.float() / 255 - MEAN) / STD
            has = float(self.train and self.stems[i] in self.supervised)
            return x, self.y[i], i, mask.float(), has
        if self.mode == "image":
            x = self.tf(img_t)
            mask = None
        elif self.mode in PRED:
            # 8-bit probability map (prob * 255); bilinear back to the cached image size
            m = Image.open(self.pred_dir / f"{self.stems[i]}.png").resize((hw[1], hw[0]), Image.BILINEAR)
            mask = tv_tensors.Mask(torch.from_numpy(np.array(m))[None])
            x, mask = self.tf(img_t, mask)
            mask = (mask >= 128).to(torch.uint8) if self.mode == "pred_mask" else mask.float() / 255
        else:
            if self.mode == "random_mask":
                j = int(torch.randint(len(self.pool), ())) if self.train else int(self.partner[i])
                src = self.pool[j]
                if src == self.stems[i]:            # never hand an image its own mask
                    src = self.pool[(j + 1) % len(self.pool)]
            else:
                src = self.stems[i]
            mask = tv_tensors.Mask(torch.from_numpy(self._gt_mask(src, hw))[None])
            x, mask = self.tf(img_t, mask)
        x = (x.float() / 255 - MEAN) / STD
        if self.mode in FOUR_CH:
            x = torch.cat([x, mask.float()], 0)
        elif self.mode == "lesion_only":
            x = x * mask.float()          # 0 after normalisation == ImageNet mean colour
        elif self.mode == "background_only":
            x = x * (1 - mask.float())
        return x, self.y[i], i


class FastHue:
    """Random hue shift of up to +-hue (fraction of the colour circle), done by rotating the chroma
    plane in YIQ space. Profiling showed torchvision's HSV-based hue jitter took 71% of the CPU
    loading time (9.1 of 12.9 ms per image); this is ~20x cheaper. Brightness (Y) is unchanged.
    Applied to the image only; a mask passed alongside is returned untouched."""
    _T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    _Ti = torch.linalg.inv(_T)

    def __init__(self, hue):
        self.hue = hue

    def __call__(self, *inputs):
        img, rest = inputs[0], inputs[1:]
        h = float(torch.empty(()).uniform_(-self.hue, self.hue)) if self.hue > 0 else 0.0
        if h != 0.0:
            c, s = math.cos(2 * math.pi * h), math.sin(2 * math.pi * h)
            M = self._Ti @ torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]) @ self._T
            x = torch.einsum("ij,jhw->ihw", M, img.float() / 255).clamp_(0, 1)
            img = tv_tensors.Image((x * 255).round_().to(torch.uint8))
        return (img, *rest) if rest else img


class Chain:
    """Apply callables in order; each takes and returns either one image or an (image, mask) tuple."""
    def __init__(self, *fns):
        self.fns = fns

    def __call__(self, *inputs):
        out = inputs
        for f in self.fns:
            out = f(*out) if isinstance(out, tuple) else f(out)
        return out


def transforms(size, aug="basic"):
    """'basic': random crop, flips, mild colour jitter (brightness/contrast/saturation 0.2, hue 0.02).
    'strong': adds a full-circle rotation first (leaves have no natural orientation; the mask
    turns with the image), stronger colour jitter (0.3, hue 0.03) and an occasional blur.
    Colour and blur ops change the image only, never the mask. Hue uses FastHue (YIQ rotation)
    since 2026-11-28; the pilot runs used torchvision's HSV hue inside ColorJitter."""
    geo = [v2.RandomResizedCrop((size, size), scale=(0.5, 1.0), antialias=True),
           v2.RandomHorizontalFlip(), v2.RandomVerticalFlip()]
    if aug == "strong":
        geo.insert(0, v2.RandomRotation(180))
        color, hue = [v2.ColorJitter(0.3, 0.3, 0.3, 0.0),
                      v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2)], 0.03
    else:
        color, hue = [v2.ColorJitter(0.2, 0.2, 0.2, 0.0)], 0.02
    train = Chain(v2.Compose(geo + color), FastHue(hue))
    test = v2.Resize((size, size), antialias=True)
    return train, test


# ---------------------------------------------------------------- model
def timm_create(arch, pretrained, img_size=None, init_ckpt=None, **kw):
    """timm.create_model that also passes img_size to models that accept it (ViTs, whose
    position embeddings timm then resizes). CNNs reject img_size and are built without it.
    init_ckpt: start from this timm checkpoint instead of timm's pretrained weights."""
    if init_ckpt:
        pretrained = False
    model = None
    if img_size:
        try:
            model = timm.create_model(arch, pretrained=pretrained, img_size=img_size, **kw)
        except TypeError:
            pass
    if model is None:
        model = timm.create_model(arch, pretrained=pretrained, **kw)
    if init_ckpt:
        load_init_ckpt(model, init_ckpt)
    return model


def load_init_ckpt(model, path):
    """Load backbone weights from a timm training checkpoint (EMA weights if present), resizing
    ViT position embeddings to this model's input size; the classifier head is not loaded.
    weights_only=True: no code in the file is run (argparse.Namespace is allow-listed)."""
    import argparse
    torch.serialization.add_safe_globals([argparse.Namespace])
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck.get("state_dict_ema") or ck.get("state_dict") or ck.get("model") or ck
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    if hasattr(model, "pos_embed"):
        from timm.models.vision_transformer import checkpoint_filter_fn
        sd = checkpoint_filter_fn(sd, model)
    head = {k for k in sd if k.startswith(("head.", "fc.", "classifier."))}
    sd = {k: v for k, v in sd.items() if k not in head}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith(("head.", "fc.", "classifier."))]
    print(f"init from {Path(path).name}: {len(sd)} tensors loaded, head skipped ({len(head)}), "
          f"missing {missing[:5]}, unexpected {list(unexpected)[:5]}", flush=True)
    if missing or unexpected:
        raise RuntimeError("checkpoint does not match the architecture")


def make_model(a, n_cls, pretrained):
    """Network described by run args `a` (argparse Namespace or the dict saved in results.json)."""
    g = (lambda k, d=None: a.get(k, d)) if isinstance(a, dict) else (lambda k, d=None: getattr(a, k, d))
    mode, arch, img, dp = g("mode"), g("arch"), g("img_size"), g("drop_path", 0.0) or 0.0
    # a custom starting checkpoint matters only for training; saved runs load their own best.pt
    ick = g("init_ckpt") if pretrained else None
    if mode == "lsc":
        return LesionSupervisedNet(arch, n_cls, pretrained, g("pool", "lesion"), img_size=img, drop_path=dp,
                                   token_pool=g("token_pool", "cls") or "cls", init_ckpt=ick)
    return build_model(arch, n_cls, 4 if mode in FOUR_CH else 3, pretrained, img_size=img, drop_path=dp,
                       mask_stem=g("mask_stem", "widen") or "widen", init_ckpt=ick)


def param_groups(model, lr, backbone_mult, layer_decay=1.0):
    """Backbone parameters at lr * backbone_mult, newly initialised heads at lr. With layer_decay
    < 1 (ViTs), backbone LRs also shrink by that factor per block from the top (see --layer-decay)."""
    if isinstance(model, LesionSupervisedNet):
        head = list(model.seg.parameters()) + list(model.fc.parameters())
    else:
        head = list(model.get_classifier().parameters())
    # a split mask stem is new (zero-initialised), so it trains at the head LR like other new layers
    head += [p for m in model.modules() if isinstance(m, SplitStem) for p in m.mask.parameters()]
    ids = {id(p) for p in head}
    if layer_decay == 1.0:
        back = [p for p in model.parameters() if id(p) not in ids]
        return [{"params": back, "lr": lr * backbone_mult}, {"params": head, "lr": lr}]
    vit = getattr(model, "trunk", model)
    if not hasattr(vit, "blocks"):
        raise SystemExit("--layer-decay needs a ViT backbone")
    L, pre = len(vit.blocks), ("trunk." if vit is not model else "")
    depth = {}                           # 0 = embeddings/tokens, i + 1 = block i, L + 1 = final norm
    for name, p in model.named_parameters():
        if id(p) in ids:
            continue
        n = name[len(pre):] if name.startswith(pre) else name
        k = (int(n.split(".")[1]) + 1 if n.startswith("blocks.") else
             0 if n.startswith(("cls_token", "reg_token", "pos_embed", "patch_embed", "mask_token")) else L + 1)
        depth.setdefault(k, []).append(p)
    return ([{"params": ps, "lr": lr * backbone_mult * layer_decay ** (L + 1 - k)} for k, ps in sorted(depth.items())]
            + [{"params": head, "lr": lr}])


class SplitStem(nn.Module):
    """First conv for 4-channel input as two convs: the pretrained RGB conv plus a separate,
    zero-initialised conv for the mask channel. Same function as a widened conv, but the mask
    filters are their own parameter, so they can train at the head LR (see param_groups)."""

    def __init__(self, rgb):
        super().__init__()
        self.rgb = rgb
        self.mask = nn.Conv2d(1, rgb.out_channels, rgb.kernel_size, rgb.stride, rgb.padding,
                              rgb.dilation, rgb.groups, bias=False, padding_mode=rgb.padding_mode)
        nn.init.zeros_(self.mask.weight)

    def forward(self, x):
        return self.rgb(x[:, :3]) + self.mask(x[:, 3:])


def build_model(arch, n_cls, in_ch, pretrained, img_size=None, drop_path=0.0, mask_stem="widen",
                init_ckpt=None):
    model = timm_create(arch, pretrained, img_size, init_ckpt=init_ckpt, num_classes=n_cls,
                        drop_path_rate=drop_path)
    if in_ch == 3:
        return model
    # 4 channels: copy RGB filters, ZERO the mask filters, so at step 0 the 4-channel model
    # computes exactly what the RGB model computes ('widen': one conv; 'split': SplitStem).
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            if mask_stem == "split":
                new = SplitStem(mod)
            else:
                new = nn.Conv2d(in_ch, mod.out_channels, mod.kernel_size, mod.stride, mod.padding,
                                mod.dilation, mod.groups, mod.bias is not None, mod.padding_mode)
                with torch.no_grad():
                    new.weight.zero_()
                    new.weight[:, :3] = mod.weight
                    if mod.bias is not None:
                        new.bias.copy_(mod.bias)
            parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            setattr(parent, name.rsplit(".", 1)[-1], new)
            return model
    raise RuntimeError("no 3-channel conv found to widen")


class LesionSupervisedNet(nn.Module):
    """Proposed model (--mode lsc). Same trunk as the baseline; a 1x1 conv predicts a lesion
    logit map on the last feature map (stride 32 for CNNs, the patch-token grid for ViTs).
    The classifier sees the trunk's own pooled feature (global average for CNNs, CLS token for
    ViTs); with pool='lesion' it also gets the lesion-probability-weighted average of the map."""

    def __init__(self, arch, n_cls, pretrained, pool, drop=0.2, img_size=None, drop_path=0.0,
                 token_pool="cls", init_ckpt=None):
        super().__init__()
        self.trunk = timm_create(arch, pretrained, img_size, init_ckpt=init_ckpt, num_classes=0,
                                 drop_path_rate=drop_path)
        c = self.trunk.num_features
        self.seg = nn.Conv2d(c, 1, 1)
        self.pool = pool
        self.token_pool = token_pool     # ViTs: 'cls' token or 'avg' of the patch tokens
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(c * (2 if pool == "lesion" else 1), n_cls)

    def spatial(self, f):
        """(B, C, h, w) feature map; ViT token sequences are reshaped to the patch grid."""
        if f.ndim == 4:
            return f
        t = f[:, getattr(self.trunk, "num_prefix_tokens", 1):]       # drop CLS/register tokens
        h = int(round(t.shape[1] ** 0.5))
        return t.transpose(1, 2).reshape(t.shape[0], t.shape[2], h, t.shape[1] // h)

    def forward(self, x):
        f = self.trunk.forward_features(x)
        if self.token_pool == "avg" and f.ndim == 3:     # ViT: mean of the same patch tokens the
            z = self.spatial(f).mean((2, 3))             # lesion head reads (as GAP in a CNN)
        else:
            z = self.trunk.forward_head(f, pre_logits=True)  # avg pool (CNN) / CLS token (ViT)
        f = self.spatial(f)                              # (B, C, h, w)
        s = self.seg(f)                                  # lesion logits
        if self.pool == "lesion":
            a = torch.sigmoid(s).float()
            lz = (f.float() * a).sum((2, 3)) / (a.sum((2, 3)) + 1e-6)
            z = torch.cat([z.float(), lz], 1)
        return self.fc(self.drop(z)), s


def lesion_loss(s, m, has):
    """BCE + soft Dice between the lesion logits (stride 32) and the mask averaged into the
    same grid (each cell = lesion fraction). Only images with has == 1 contribute."""
    s = s.float()
    t = F.adaptive_avg_pool2d(m, s.shape[-2:])
    bce = F.binary_cross_entropy_with_logits(s, t, reduction="none").mean((1, 2, 3))
    p = torch.sigmoid(s)
    dice = 1 - (2 * (p * t).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)
    return ((bce + dice) * has).sum() / has.sum().clamp(min=1)


def soft_dice(s, m):
    """Per-image soft Dice of the predicted lesion map vs. ground truth (localisation check)."""
    t = F.adaptive_avg_pool2d(m, s.shape[-2:])
    p = torch.sigmoid(s.float())
    return (2 * (p * t).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)


# ---------------------------------------------------------------- metrics
def metrics(logits, y):
    p = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), 1).numpy()
    pred, conf = p.argmax(1), p.max(1)
    present = np.unique(y)  # macro over classes that occur in this split
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs((pred[sel] == y[sel]).mean() - conf[sel].mean())
    top5 = (np.argsort(-p, 1)[:, :5] == y[:, None]).any(1).mean()
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "top5_accuracy": float(top5),
        "ece_15bin": float(ece),
        "nll": float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()),
        "n": int(len(y)),
    }


@torch.no_grad()
def predict(model, loader, device, amp, tta=False):
    model.eval()
    out, ys, idx, dices = [], [], [], []
    for b in loader:
        x, y, i = b[0], b[1], b[2]
        with torch.autocast(device.type, enabled=amp):
            xd = x.to(device, non_blocking=True)
            o = model(xd)
            o2 = model(torch.flip(xd, dims=[-1])) if tta else None   # mirror image (TTA)
        if isinstance(o, tuple):                         # lsc: (logits, lesion logits)
            o, s = o
            dices.append(soft_dice(s.float().cpu(), b[3]))
            o2 = o2[0] if tta else None
        o = o.float() if o2 is None else (o.float() + o2.float()) / 2
        out.append(o.cpu())
        ys.append(y); idx.append(i)
    predict.lesion_dice = float(torch.cat(dices).mean()) if dices else None
    return torch.cat(out).numpy(), torch.cat(ys).numpy(), torch.cat(idx).numpy()


# ---------------------------------------------------------------- main
def main():
    args = get_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")
    amp = device.type == "cuda"
    if not args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = False      # smaller cuDNN workspaces (small GPUs)
    if amp and args.gpu_mem_frac > 0:
        # cap PyTorch's share of GPU memory, so a small GPU does not spill into system RAM
        # (Windows drivers silently fall back to slow shared memory instead of raising OOM)
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac, 0)
    tag = args.mode
    if args.mode == "lsc":
        tag = f"lsc-{args.pool}-w{args.seg_weight:g}-{args.mask_source}-f{args.mask_frac:g}"
    run_dir = Path(args.out) / f"{tag}_{args.arch}_s{args.seed}{args.run_suffix}{'_trainval' if args.trainval else ''}"

    data_root, df, classes = load_table(args)
    cache = Path(args.cache_dir)
    build_cache(data_root, df, cache, args.cache_size)
    if args.cache_only:
        print("cache ready; exiting (--cache-only)")
        return
    run_dir.mkdir(parents=True, exist_ok=True)

    pred_dir = None
    if args.mode in PRED:
        if args.pred_dir:
            pred_dir = Path(args.pred_dir)
        else:
            hits = [p for b in (Path("/kaggle/working"), Path("/kaggle/input")) if b.exists()
                    for p in b.rglob("probs") if p.is_dir()]
            pred_dir = hits[0] if hits else sys.exit("--pred-dir is required for this mode")
        missing = [s for s in df["stem"] if not (pred_dir / f"{s}.png").exists()]
        if missing:
            sys.exit(f"{len(missing)} probability maps missing in {pred_dir} (e.g. {missing[:3]}). "
                     f"Run every train_seg.py fold and the full model first.")
        print(f"using predicted lesion maps from {pred_dir}")

    tr_df, va_df, te_df = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if args.trainval:      # final refit: validation images join the training set
        tr_df = pd.concat([tr_df, va_df], ignore_index=True)
        print(f"--trainval: training on train + val ({len(tr_df)} images); the LAST epoch is kept")
    if args.drop_stems:    # label-noise cleaning of the training set only
        drop = set(pd.read_csv(args.drop_stems)["stem"])
        n = len(tr_df)
        tr_df = tr_df[~tr_df["stem"].isin(drop)].reset_index(drop=True)
        print(f"--drop-stems: {n - len(tr_df)} training images left out ({len(tr_df)} remain)")
    lsc = args.mode == "lsc"
    pool = tr_df["stem"].tolist() if args.mode == "random_mask" or lsc else None
    supervised = frozenset()
    if lsc:   # which train images get a mask target (annotation-budget experiment)
        st = tr_df["stem"].to_numpy()
        k = int(round(args.mask_frac * len(st)))
        supervised = frozenset(np.random.default_rng(args.seed + 7).permutation(st)[:k].tolist())
        print(f"lsc: pool={args.pool} seg_weight={args.seg_weight} mask_source={args.mask_source} "
              f"masks on {k}/{len(st)} train images")
    tf_train, tf_test = transforms(args.img_size, args.aug)
    if args.lesion_crop_p > 0 and args.mode != "image":
        sys.exit("--lesion-crop-p is implemented for --mode image only")
    store = None
    if args.preload == "on" or (args.preload == "auto" and os.name == "posix"):
        store = preload(cache, df["stem"].tolist(),
                        with_masks=args.mode not in ("image",) + PRED or args.lesion_crop_p > 0)
    mk = lambda d, tf, train: PlantDS(d, cache, args.mode, tf, train, pool, args.seed, pred_dir,
                                      args.mask_source, supervised, store, args.lesion_crop_p,
                                      tuple(args.lesion_crop_area))
    g = torch.Generator().manual_seed(args.seed)
    common = dict(num_workers=args.workers, pin_memory=amp, persistent_workers=args.workers > 0)
    ew = args.workers if args.eval_workers < 0 else args.eval_workers
    ecommon = dict(num_workers=ew, pin_memory=amp, persistent_workers=ew > 0)
    train_dl = torch.utils.data.DataLoader(mk(tr_df, tf_train, True), args.batch, shuffle=True,
                                           drop_last=True, generator=g, **common)
    val_dl = torch.utils.data.DataLoader(mk(va_df, tf_test, False), args.batch * 2, **ecommon)
    test_dl = torch.utils.data.DataLoader(mk(te_df, tf_test, False), args.batch * 2, **ecommon)

    in_ch = 4 if args.mode in FOUR_CH else 3
    model = make_model(args, len(classes), not args.no_pretrained).to(device)
    if args.grad_ckpt:
        getattr(model, "trunk", model).set_grad_checkpointing(True)
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.backbone_lr_mult, args.layer_decay),
                            lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * len(train_dl)
    warm = int(args.warmup * len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=amp)
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    # logit-adjusted loss: train on logits + log(class prior), predict with the raw logits
    log_prior = None
    if args.loss == "la":
        cnt = np.maximum(np.bincount(tr_df["y"], minlength=len(classes)), 1).astype(np.float64)  # no log(0)
        log_prior = torch.tensor(np.log(cnt / cnt.sum()), dtype=torch.float32, device=device)
    adj = (lambda z: z.float() + log_prior) if log_prior is not None else (lambda z: z)

    print(f"device {device} ({torch.cuda.get_device_name(0) if amp else 'cpu'}) | mode {args.mode} | "
          f"in_ch {in_ch} | train {len(tr_df)} val {len(va_df)} test {len(te_df)} | classes {len(classes)}")
    best, best_ep, t0 = -1.0, -1, time.time()
    log = open(run_dir / "log.csv", "w", newline="")
    lw = csv.writer(log)
    lw.writerow(["epoch", "train_loss", "val_acc", "val_macro_f1", "val_bal_acc", "val_ece", "lr", "sec"])
    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for b in train_dl:
            x, y = b[0].to(device, non_blocking=True), b[1].to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                if lsc:
                    logits, s = model(x)
                    loss = crit(adj(logits), y)
                    if args.seg_weight > 0:
                        loss = loss + args.seg_weight * lesion_loss(
                            s, b[3].to(device, non_blocking=True),
                            torch.as_tensor(b[4], dtype=torch.float32, device=device))
                else:
                    loss = crit(adj(model(x)), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        lv, yv, _ = predict(model, val_dl, device, amp, args.tta)
        mv = metrics(lv, yv)
        lw.writerow([ep, f"{tot / max(n, 1):.4f}", f"{mv['accuracy']:.4f}", f"{mv['macro_f1']:.4f}",
                     f"{mv['balanced_accuracy']:.4f}", f"{mv['ece_15bin']:.4f}",
                     f"{sched.get_last_lr()[0]:.2e}", f"{time.time() - t0:.0f}"]); log.flush()
        flag = ""
        if (ep == args.epochs - 1) if args.trainval else (mv["macro_f1"] > best):
            best, best_ep, flag = mv["macro_f1"], ep, " *"
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"ep {ep:02d} loss {tot / max(n, 1):.3f} | val acc {mv['accuracy']:.3f} "
              f"F1 {mv['macro_f1']:.3f} balAcc {mv['balanced_accuracy']:.3f}{flag} | {time.time() - t0:.0f}s")
    log.close()

    # test ONCE, with the checkpoint chosen on validation
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    lv, yv, _ = predict(model, val_dl, device, amp, args.tta)
    val_dice = predict.lesion_dice
    lt, yt, it = predict(model, test_dl, device, amp, args.tta)
    res = {
        "args": vars(args), "tag": tag, "classes": classes, "best_epoch": best_ep,
        "val": metrics(lv, yv), "test": metrics(lt, yt),
        "lesion_map_soft_dice": {"val": val_dice, "test": predict.lesion_dice},
        "train_minutes": round((time.time() - t0) / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if amp else "cpu",
        "versions": {"torch": torch.__version__, "timm": timm.__version__},
    }
    json.dump(res, open(run_dir / "results.json", "w"), indent=2)
    np.save(run_dir / "test_logits.npy", lt)
    p = torch.softmax(torch.as_tensor(lt), 1).numpy()
    pd.DataFrame({"name": te_df["name"].values[it], "label": [classes[k] for k in yt],
                  "pred": [classes[k] for k in p.argmax(1)], "conf": p.max(1),
                  "correct": p.argmax(1) == yt}).to_csv(run_dir / "test_preds.csv", index=False)
    print("\nTEST:", json.dumps(res["test"], indent=1))
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
