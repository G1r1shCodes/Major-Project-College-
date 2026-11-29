#!/usr/bin/env python3
"""
Full-test and copy-free test metrics for trained classifier runs.

The copy-free subset (splits/test_copyfree.csv, has_near_dup == False) holds the test images that
have no near-duplicate in train or val according to the second audit (DINOv2 retrieval + SIFT/RANSAC
verification; see notes/lab_notebook.md, 2026-11-29). Claims are judged on this subset.

Reads every <run>/results.json + <run>/test_logits.npy under the given folders, prints one line per
run, then per run family (folder name without the _s<seed> part): mean over seeds and the
probability-average ensemble.

    python scripts/copyfree_report.py kaggle/dinov2-improve-output/runs kaggle/pc24-output/runs
"""
import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def f1(y, p):
    return f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="folders searched recursively for results.json")
    ap.add_argument("--copyfree", default="splits/test_copyfree.csv")
    ap.add_argument("--exclude", default="", help="regex on run folder names")
    a = ap.parse_args()
    cf = pd.read_csv(a.copyfree)
    y, clean = cf["y"].to_numpy(), ~cf["has_near_dup"].to_numpy()
    rows, probs = [], {}
    for root in a.runs:
        for rj in sorted(Path(root).rglob("results.json")):
            d = rj.parent
            if not (d / "test_logits.npy").exists() or (a.exclude and re.search(a.exclude, d.name)):
                continue
            r = json.load(open(rj))
            L = np.load(d / "test_logits.npy").astype(np.float64)
            if len(L) != len(y):
                print(f"skip {d.name}: {len(L)} test rows, expected {len(y)}")
                continue
            p = L.argmax(1)
            if not np.isclose((p == y).mean(), r["test"]["accuracy"], atol=1e-4):
                raise SystemExit(f"{d.name}: test order differs from {a.copyfree}")
            e = np.exp(L - L.max(1, keepdims=True))
            fam = re.sub(r"_s\d+", "", d.name, count=1)
            probs.setdefault(fam, []).append(e / e.sum(1, keepdims=True))
            rows.append(dict(family=fam, run=d.name, val_f1=r["val"]["macro_f1"] * 100,
                             acc=(p == y).mean() * 100, f1=f1(y, p),
                             cf_acc=(p[clean] == y[clean]).mean() * 100, cf_f1=f1(y[clean], p[clean]),
                             trainval=bool(r["args"].get("trainval", False))))
    if not rows:
        raise SystemExit("no runs found")
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"test {len(y)} images, copy-free {clean.sum()}\n")
    print(df.drop(columns="family").round(2).to_string(index=False))
    print("\nper family: mean over seeds | probability-average ensemble")
    for fam, g in df.groupby("family", sort=False):
        P = np.mean(probs[fam], 0).argmax(1)
        print(f"{fam:60s} n={len(g)} val F1 {g.val_f1.mean():.2f}{' (train+val!)' if g.trainval.any() else ''} | "
              f"acc {g.acc.mean():.2f} cf {g.cf_acc.mean():.2f} (F1 {g.f1.mean():.2f} / cf {g.cf_f1.mean():.2f}) | "
              f"ens acc {(P == y).mean() * 100:.2f} cf {(P[clean] == y[clean]).mean() * 100:.2f}")


if __name__ == "__main__":
    main()
