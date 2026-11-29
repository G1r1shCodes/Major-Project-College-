#!/usr/bin/env python3
"""
Final ensemble under the rule declared in notes/lab_notebook.md (2026-11-29 05:10, before the round-2
and ViT-L results): equal weight per family, equal weight per run within a family, each family at its
validation-chosen test scale. Per-run equal weights over all members are printed as the secondary number.

Reads the per-run logit files written by eval_res.py (<out>/logits/<run>.npz with keys sizes, val, test;
sizes = [train size x scale for each scale]). A run that appears in several folders is used once.

    python scripts/final_ensemble.py \
        --family "PC24 ViT-B" 1.15 "res-eval-pc24/logits/*.npz" "kaggle/round2-output/res-eval/logits/*pc24*.npz" \
        --family "DINOv2 ViT-B" 1.15 "res-eval-vitb/logits/*.npz" \
        --exclude "pc24_lr1e-4" --save final/final_probs.npz

Test is evaluated once, after all members are trained. Prints full-test and copy-free metrics.
"""
import argparse, glob, re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def softmax(z):
    z = z.astype(np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def metrics(y, p, m):
    pr = p.argmax(1)
    top5 = (np.argsort(-p, 1)[:, :5] == y[:, None]).any(1)
    f = lambda a, b: f1_score(a, b, labels=np.unique(a), average="macro", zero_division=0) * 100
    return dict(acc=(pr == y).mean() * 100, f1=f(y, pr), top5=top5.mean() * 100,
                cf_acc=(pr[m] == y[m]).mean() * 100, cf_f1=f(y[m], pr[m]))


def fmt(d):
    return (f"test acc {d['acc']:.2f}  macro-F1 {d['f1']:.2f}  top-5 {d['top5']:.2f} | "
            f"copy-free acc {d['cf_acc']:.2f}  macro-F1 {d['cf_f1']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", nargs="+", action="append", required=True, metavar="NAME SCALE GLOB",
                    help="family name, test scale (1.0, 1.15, ...), then one or more globs of eval_res .npz files")
    ap.add_argument("--exclude", default="", help="regex on run names to leave out (declared membership rule)")
    ap.add_argument("--copyfree", default="splits/test_copyfree.csv")
    ap.add_argument("--save", default="", help="optional .npz for the final test probabilities")
    a = ap.parse_args()
    cf = pd.read_csv(a.copyfree)
    y, clean = cf["y"].to_numpy(), ~cf["has_near_dup"].to_numpy()
    print(f"test {len(y)} images, copy-free {clean.sum()}\n")
    seen, fam_probs, all_probs = set(), {}, []
    for spec in a.family:
        name, scale, globs = spec[0], float(spec[1]), spec[2:]
        files = sorted({f for g in globs for f in glob.glob(g)})
        probs = []
        for f in files:
            run = Path(f).stem
            if (a.exclude and re.search(a.exclude, run)) or run in seen:
                continue
            seen.add(run)
            z = np.load(f)
            sizes = z["sizes"].astype(float)
            k = int(np.argmin(np.abs(sizes / sizes[0] - scale)))
            if abs(sizes[k] / sizes[0] - scale) > 0.02:
                raise SystemExit(f"{run}: no test size for scale {scale} (sizes {sizes.tolist()})")
            p = softmax(z["test"][:, k])
            if len(p) != len(y):
                raise SystemExit(f"{run}: {len(p)} test rows, expected {len(y)}")
            probs.append(p)
            all_probs.append(p)
            print(f"  {name:14s} {run}  @ {int(sizes[k])} px: {fmt(metrics(y, p, clean))}")
        if not probs:
            raise SystemExit(f"family {name}: no members")
        fam_probs[name] = np.mean(probs, 0)
        print(f"  -> {name}: {len(probs)} runs, family ensemble: {fmt(metrics(y, fam_probs[name], clean))}\n")
    final = np.mean(list(fam_probs.values()), 0)
    print(f"FINAL (equal per family, {len(fam_probs)} families, {len(all_probs)} runs): {fmt(metrics(y, final, clean))}")
    print(f"secondary (equal per run):                       {fmt(metrics(y, np.mean(all_probs, 0), clean))}")
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save, probs=final.astype(np.float32), y=y, copyfree=clean)
        print(f"saved {a.save}")


if __name__ == "__main__":
    main()
