#!/usr/bin/env python3
"""
Background-reliance test for plant-disease classifiers, adapted from Xiao et al. (ICLR 2021),
"Noise or Signal: The Role of Image Backgrounds in Object Recognition".

For every test image i (ground-truth lesion mask, dilated by --dilate of the longer side so the
lesion's rim goes with it), five versions are built once and shared by every model:
  original     the photo as cached
  only_lesion  lesion pixels kept, everything else grey (the ImageNet mean colour)
  no_lesion    lesion pixels removed and filled smoothly from the surrounding background
  mixed_same   lesion of i pasted onto the lesion-free background of another SAME-class image
  mixed_rand   lesion of i pasted onto the lesion-free background of a DIFFERENT-class image
Per trained run (RGB-input runs only: --mode image and --mode lsc) it reports
  accuracy and macro-F1 for each version,
  bg_gap = acc(mixed_same) - acc(mixed_rand): how much the background drives the decision
           (mixed_same carries the same pasting artefacts, so they cancel, as in Xiao et al.),
  background_wins = share of mixed_rand images predicted as the BACKGROUND image's class,
and the same numbers per lesion-size bin (lesion share of the image: <5%, 5-20%, >20%).

Partners are drawn once with --seed; a same-class partner is never in the same near-duplicate
group as the image. Images whose class has no other test image are left out of every version,
so all five versions are scored on the same images.

Usage
  Kaggle (CPU is enough; attach the training kernels' outputs as kernel_sources):
      !python eval_background.py --runs /kaggle/input
  Local, on downloaded kernel outputs:
      python eval_background.py --runs kaggle/lsc-output --data plantseg/plantseg --splits splits/splits.csv
Outputs in --out: partners.csv, examples.jpg, <run>.json per run, summary.csv
(the composite images are deleted at the end unless --keep-images).

Limitation: the hole left by a removed lesion is filled by smooth averaging, so its outline can
stay faintly visible. mixed_same has the same artefact, which is why bg_gap is the main number.
"""
import argparse, json, re, shutil, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import tv_tensors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cls as T  # noqa: E402

VARIANTS = ["original", "only_lesion", "no_lesion", "mixed_same", "mixed_rand"]
GRAY = np.array([124, 116, 104], np.uint8)          # ImageNet mean colour = 0 after normalisation
SIZE_BINS = [("small (<5%)", 0.0, 0.05), ("medium (5-20%)", 0.05, 0.20), ("large (>20%)", 0.20, 1.01)]
RGB_MODES = ("image", "lsc")


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder searched for */results.json with best.pt")
    ap.add_argument("--data", help="folder with Metadata.csv (auto-found on Kaggle)")
    ap.add_argument("--splits", help="splits.csv (auto-found on Kaggle)")
    ap.add_argument("--cache-dir", default="/kaggle/working/cache" if T.ON_KAGGLE else "cache")
    ap.add_argument("--out", default="/kaggle/working/background_test" if T.ON_KAGGLE else "background_test")
    ap.add_argument("--dilate", type=float, default=0.01, help="mask dilation, share of the longer side")
    ap.add_argument("--seed", type=int, default=0, help="partner selection seed")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--keep-images", action="store_true")
    return ap.parse_args()


# ---------------------------------------------------------------- image helpers
def load(cache, stem):
    img = np.array(Image.open(cache / "img" / f"{stem}.jpg").convert("RGB"))
    m = Image.open(cache / "mask" / f"{stem}.png")
    if m.size != (img.shape[1], img.shape[0]):
        m = m.resize((img.shape[1], img.shape[0]), Image.NEAREST)
    return img, np.array(m) > 127


def dilate(mask, frac):
    r = max(1, round(frac * max(mask.shape)))
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    return (F.max_pool2d(t, 2 * r + 1, stride=1, padding=r)[0, 0] > 0).numpy()


def fill_hole(img, hole):
    """Fill `hole` with a smooth multi-scale average of the non-hole pixels around it
    (normalised averaging). Deterministic and needs no extra packages."""
    x = torch.from_numpy(img).permute(2, 0, 1).float()[None]
    w = torch.from_numpy(~hole).float()[None, None]
    H, W = hole.shape
    out = x.clone()
    todo = torch.from_numpy(hole)[None, None]
    for f in (8, 16, 32, 64, 128, 256, 512):
        size = (max(1, H // f), max(1, W // f))
        up = lambda t: F.interpolate(F.interpolate(t, size=size, mode="area"), size=(H, W),
                                     mode="bilinear", align_corners=False)
        num, den = up(x * w), up(w)
        ok = todo & (den > 0.05)
        out = torch.where(ok, num / den.clamp(min=1e-6), out)
        todo = todo & ~ok
        if not todo.any():
            break
    if todo.any():  # lesion covers (almost) the whole image: mean colour of the rest, else grey
        if w.sum() > 0:
            c = (x * w).sum((2, 3), keepdim=True) / w.sum()
        else:
            c = torch.tensor(GRAY, dtype=torch.float32).view(1, 3, 1, 1)
        out = torch.where(todo, c.expand_as(out), out)
    return out[0].permute(1, 2, 0).clamp(0, 255).round().to(torch.uint8).numpy()


def paste(img, region, background):
    """img inside `region`, `background` (resized to img) outside."""
    bg = np.array(Image.fromarray(background).resize((img.shape[1], img.shape[0]), Image.BILINEAR))
    return np.where(region[..., None], img, bg)


# ---------------------------------------------------------------- composites
def choose_partners(te, seed):
    rng = np.random.default_rng(seed)
    y = te["y"].to_numpy()
    grp = te["dup_group"].astype(str).to_numpy()            # "nan" = not in any duplicate group
    idx = np.arange(len(te))
    rows = []
    for i in idx:
        ok = (idx != i) & ((grp != grp[i]) | (grp[i] == "nan"))
        same, diff = np.flatnonzero(ok & (y == y[i])), np.flatnonzero(ok & (y != y[i]))
        if len(same) and len(diff):
            rows.append((i, int(rng.choice(same)), int(rng.choice(diff))))
    return pd.DataFrame(rows, columns=["i", "same", "rand"])


def build_composites(te, cache, out, args):
    cfg = {"dilate": args.dilate, "seed": args.seed, "n_test": len(te)}
    cfg_file = out / "config.json"
    if cfg_file.exists() and json.load(open(cfg_file)) != cfg:
        sys.exit(f"{out} was built with other settings {json.load(open(cfg_file))}; use another --out")
    P = choose_partners(te, args.seed)
    stems, ys = te["stem"].to_numpy(), te["y"].to_numpy()
    P["stem"], P["y"] = stems[P["i"]], ys[P["i"]]
    P["same_stem"], P["rand_stem"], P["y_rand"] = stems[P["same"]], stems[P["rand"]], ys[P["rand"]]
    for v in VARIANTS:
        (out / "images" / v).mkdir(parents=True, exist_ok=True)
    done = all((out / "images" / v / f"{s}.jpg").exists() for v in VARIANTS for s in P["stem"])
    fracs = {}
    if not done:
        t0 = time.time()
        need = sorted(set(P["i"]) | set(P["same"]) | set(P["rand"]))
        bg_dir = out / "images" / "no_lesion"
        for k in need:                                         # lesion-free background of every image
            img, m = load(cache, stems[k])
            Image.fromarray(fill_hole(img, dilate(m, args.dilate))).save(bg_dir / f"{stems[k]}.jpg", quality=95)
        bg = lambda s: np.array(Image.open(bg_dir / f"{s}.jpg").convert("RGB"))
        for r in P.itertuples():
            img, m = load(cache, r.stem)
            region = dilate(m, args.dilate)
            grey = np.broadcast_to(GRAY, img.shape)
            outs = {"original": img,
                    "only_lesion": np.where(region[..., None], img, grey),
                    "mixed_same": paste(img, region, bg(r.same_stem)),
                    "mixed_rand": paste(img, region, bg(r.rand_stem))}
            for v, a in outs.items():
                Image.fromarray(np.ascontiguousarray(a)).save(out / "images" / v / f"{r.stem}.jpg", quality=95)
        print(f"composites for {len(P)} test images built in {time.time() - t0:.0f}s")
    for r in P.itertuples():
        fracs[r.stem] = float(load(cache, r.stem)[1].mean())
    P["lesion_frac"] = P["stem"].map(fracs)
    P.to_csv(out / "partners.csv", index=False)
    json.dump(cfg, open(cfg_file, "w"))
    return P


def example_sheet(P, out, n=6, px=160):
    rows = P.sample(min(n, len(P)), random_state=0)
    sheet = Image.new("RGB", (px * len(VARIANTS), px * len(rows)), "white")
    for a, r in enumerate(rows.itertuples()):
        for b, v in enumerate(VARIANTS):
            im = Image.open(out / "images" / v / f"{r.stem}.jpg").convert("RGB").resize((px, px))
            sheet.paste(im, (b * px, a * px))
    sheet.save(out / "examples.jpg", quality=90)


# ---------------------------------------------------------------- evaluation
class VariantDS(torch.utils.data.Dataset):
    def __init__(self, paths, size):
        self.paths, self.tf = paths, T.transforms(size)[1]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, k):
        img = np.array(Image.open(self.paths[k]).convert("RGB"))
        x = self.tf(tv_tensors.Image(torch.from_numpy(img).permute(2, 0, 1)))
        return (x.float() / 255 - T.MEAN) / T.STD


@torch.no_grad()
def run_logits(model, paths, size, device, args):
    dl = torch.utils.data.DataLoader(VariantDS(paths, size), args.batch, num_workers=args.workers)
    out = []
    for x in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            o = model(x.to(device))
        out.append((o[0] if isinstance(o, tuple) else o).float().cpu())
    return torch.cat(out).numpy()


def evaluate_run(run_dir, r, P, classes, out, device, args):
    a = r["args"]
    model = T.make_model(a, len(classes), pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    y, y_rand = P["y"].to_numpy(), P["y_rand"].to_numpy()
    preds, res = {}, {"run": run_dir.name, "args": a, "n": int(len(P)), "variants": {}}
    for v in VARIANTS:
        lg = run_logits(model, [str(out / "images" / v / f"{s}.jpg") for s in P["stem"]],
                        a["img_size"], device, args)
        preds[v] = lg.argmax(1)
        m = T.metrics(lg, y)
        res["variants"][v] = {k: m[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "ece_15bin")}
    acc = lambda v, sel: float((preds[v][sel] == y[sel]).mean()) if sel.any() else None
    every = np.ones(len(P), bool)
    res["bg_gap"] = acc("mixed_same", every) - acc("mixed_rand", every)
    res["background_wins"] = float((preds["mixed_rand"] == y_rand).mean())
    res["by_lesion_size"] = {}
    for name, lo, hi in SIZE_BINS:
        sel = (P["lesion_frac"].to_numpy() >= lo) & (P["lesion_frac"].to_numpy() < hi)
        d = {"n": int(sel.sum()), "accuracy": {v: acc(v, sel) for v in VARIANTS}}
        d["bg_gap"] = (d["accuracy"]["mixed_same"] - d["accuracy"]["mixed_rand"]) if sel.any() else None
        d["background_wins"] = float((preds["mixed_rand"][sel] == y_rand[sel]).mean()) if sel.any() else None
        res["by_lesion_size"][name] = d
    json.dump(res, open(out / f"{run_dir.name}.json", "w"), indent=2)
    return res


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = []
    for rj in sorted(Path(args.runs).rglob("results.json")):
        r = json.load(open(rj))
        if (rj.parent / "best.pt").exists() and r.get("args", {}).get("mode") in RGB_MODES:
            runs.append((rj.parent, r))
    if not runs:
        sys.exit(f"no RGB-input runs (mode image/lsc with best.pt) under {args.runs}")
    print(f"{len(runs)} runs to test: {[d.name for d, _ in runs]}")

    first = runs[0][1]["args"]
    ns = SimpleNamespace(data=args.data, splits=args.splits, min_train=first.get("min_train", 15), limit=0)
    data_root, df, classes = T.load_table(ns)
    te = df[df["split"] == "test"].reset_index(drop=True)
    cache, out = Path(args.cache_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    T.build_cache(data_root, te, cache, first.get("cache_size", 512))
    P = build_composites(te, cache, out, args)
    print(f"test images with a same-class partner: {len(P)} of {len(te)}")
    example_sheet(P, out)

    rows = []
    for run_dir, r in runs:
        if r.get("classes") != classes:
            print(f"SKIP {run_dir.name}: its class list differs from this test set")
            continue
        t0 = time.time()
        res = evaluate_run(run_dir, r, P, classes, out, device, args)
        v = res["variants"]
        rows.append({"run": run_dir.name, "group": re.sub(r"_s\d+(?=_|$)", "", run_dir.name),
                     "seed": r["args"].get("seed"), "n": res["n"],
                     **{f"acc_{k}": v[k]["accuracy"] for k in VARIANTS},
                     **{f"f1_{k}": v[k]["macro_f1"] for k in VARIANTS},
                     "bg_gap": res["bg_gap"], "background_wins": res["background_wins"],
                     **{f"bg_gap_{n.split()[0]}": res["by_lesion_size"][n]["bg_gap"] for n, _, _ in SIZE_BINS}})
        print(f"{run_dir.name}: original {v['original']['accuracy']:.3f} | only_lesion "
              f"{v['only_lesion']['accuracy']:.3f} | no_lesion {v['no_lesion']['accuracy']:.3f} | "
              f"mixed_same {v['mixed_same']['accuracy']:.3f} | mixed_rand {v['mixed_rand']['accuracy']:.3f}"
              f" | bg_gap {res['bg_gap']:+.3f} | background_wins {res['background_wins']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(out / "summary.csv", index=False)
    if len(S):
        cols = ["acc_original", "acc_only_lesion", "acc_no_lesion", "acc_mixed_same", "acc_mixed_rand",
                "bg_gap", "background_wins"]
        g = S.groupby("group")[cols].agg(["mean", "std"])
        print("\n=== mean (std) over seeds ===")
        for grp, row in g.iterrows():
            print(f"{grp:55s} " + "  ".join(f"{c.replace('acc_', '')} {row[(c, 'mean')]:.3f}"
                                             f"({0 if pd.isna(row[(c, 'std')]) else row[(c, 'std')]:.3f})"
                                             for c in cols))
    if not args.keep_images:
        shutil.rmtree(out / "images", ignore_errors=True)
    print(f"\nwrote {out / 'summary.csv'} and one JSON per run")


if __name__ == "__main__":
    main()
