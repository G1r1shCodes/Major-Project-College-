#!/usr/bin/env python3
"""
Summarise train_cls.py runs: mean +- std over seeds for every run group, plus test accuracy
and macro-F1 by lesion size (needs Metadata.csv for each image's lesion share, "Mask ratio").

    python summarize_runs.py kaggle/baseline-output kaggle/lsc-output --metadata plantseg/plantseg/Metadata.csv

A run group is the run folder name without its _s<seed> part, so seeds of the same variant are
pooled. Std is the sample std over seeds (ddof=1). Writes summary_groups.csv next to the first
folder unless --out is given.
"""
import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

BINS = [("small <5%", 0.0, 0.05), ("medium 5-20%", 0.05, 0.20), ("large >20%", 0.20, 1.01)]
METRICS = ["accuracy", "macro_f1", "balanced_accuracy", "top5_accuracy", "ece_15bin"]


def load_runs(folders):
    rows = []
    for folder in folders:
        for rj in sorted(Path(folder).rglob("results.json")):
            r = json.load(open(rj))
            row = {"run": rj.parent.name, "dir": rj.parent,
                   "group": re.sub(r"_s\d+(?=_|$)", "", rj.parent.name),
                   "seed": r["args"].get("seed"), "best_epoch": r.get("best_epoch"),
                   "minutes": r.get("train_minutes"), "gpu": r.get("gpu"),
                   "val_macro_f1": r["val"]["macro_f1"], "n_test": r["test"]["n"]}
            row.update({f"test_{m}": r["test"][m] for m in METRICS})
            if r.get("lesion_map_soft_dice", {}).get("test") is not None:
                row["lesion_dice_test"] = r["lesion_map_soft_dice"]["test"]
            rows.append(row)
    return pd.DataFrame(rows)


def by_lesion_size(df, metadata):
    meta = pd.read_csv(metadata, encoding="utf-8-sig")[["Name", "Mask ratio"]]
    frac = dict(zip(meta["Name"], meta["Mask ratio"].astype(float)))
    out = []
    for r in df.itertuples():
        p = r.dir / "test_preds.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        t["frac"] = t["name"].map(frac)
        for name, lo, hi in BINS:
            s = t[(t["frac"] >= lo) & (t["frac"] < hi)]
            if len(s):
                out.append({"group": r.group, "seed": r.seed, "bin": name, "n": len(s),
                            "acc": s["correct"].mean(),
                            "macro_f1": f1_score(s["label"], s["pred"], labels=sorted(s["label"].unique()),
                                                 average="macro", zero_division=0)})
    return pd.DataFrame(out)


def fmt(m, s):
    return f"{m:.4f} ± {0.0 if pd.isna(s) else s:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--metadata", help="Metadata.csv (adds the lesion-size breakdown)")
    ap.add_argument("--out")
    a = ap.parse_args()
    df = load_runs(a.folders)
    if df.empty:
        raise SystemExit("no results.json found")
    cols = [f"test_{m}" for m in METRICS] + ["val_macro_f1", "best_epoch", "minutes"] + \
           (["lesion_dice_test"] if "lesion_dice_test" in df else [])
    g = df.groupby("group")[cols].agg(["mean", "std"])
    g.insert(0, ("seeds", ""), df.groupby("group")["seed"].count())
    out = Path(a.out) if a.out else Path(a.folders[0]) / "summary_groups.csv"
    g.to_csv(out)
    print(f"{len(df)} runs in {len(g)} groups (mean ± std over seeds)\n")
    for grp, r in g.iterrows():
        print(f"{grp}  [{int(r[('seeds', '')])} seeds, {r[('minutes', 'mean')]:.0f} min/run, "
              f"best epoch {r[('best_epoch', 'mean')]:.1f}]")
        for c in cols[:6]:
            print(f"   {c:24s} {fmt(r[(c, 'mean')], r[(c, 'std')])}")
        if "lesion_dice_test" in cols and not pd.isna(r[("lesion_dice_test", "mean")]):
            print(f"   {'lesion_dice_test':24s} {fmt(r[('lesion_dice_test', 'mean')], r[('lesion_dice_test', 'std')])}")
    if a.metadata:
        b = by_lesion_size(df, a.metadata)
        if len(b):
            print("\n=== test results by lesion size (mean ± std over seeds) ===")
            t = b.groupby(["group", "bin"]).agg(n=("n", "first"), acc=("acc", "mean"), acc_sd=("acc", "std"),
                                                f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"))
            for (grp, bn), r in t.iterrows():
                print(f"{grp:45s} {bn:13s} n={int(r.n):4d}  acc {fmt(r.acc, r.acc_sd)}  macro-F1 {fmt(r.f1, r.f1_sd)}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
