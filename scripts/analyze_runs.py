#!/usr/bin/env python3
"""
Error analysis and post-hoc fixes for trained classifiers (train_cls.py runs).

For every run (a folder with results.json + best.pt) it recomputes validation and test logits,
plain and with a horizontal flip, and reports per run group (seeds pooled):
  * per-class F1 against the number of training images (long-tail effect)
  * host-level accuracy: is the PLANT right even when the disease is wrong?
  * the most frequent confusions
  * temperature scaling fitted on validation NLL (calibration: ECE before / after)
  * post-hoc logit adjustment (Menon et al., ICLR 2021), tau chosen on validation macro-F1
  * flip test-time augmentation (mean of plain and flipped logits)
  * seed ensemble (mean logits over the group's seeds)
Anything tuned (temperature, tau) is tuned on VALIDATION; test numbers are only reported.

    python analyze_runs.py kaggle/baseline-output --data plantseg/plantseg --splits splits/splits.csv
Writes <first folder>/analysis/analysis.json and the logits (*.npy) for reuse.
"""
import argparse, collections, json, re, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cls as T  # noqa: E402


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="folders searched for */results.json with best.pt")
    ap.add_argument("--data", help="folder with Metadata.csv (auto-found on Kaggle)")
    ap.add_argument("--splits", help="splits.csv (auto-found on Kaggle)")
    ap.add_argument("--cache-dir", default="/kaggle/working/cache" if T.ON_KAGGLE else "cache")
    ap.add_argument("--pred-dir", help="probs/ folder, only for pred_mask / prob_map runs")
    ap.add_argument("--out", help="default: <first runs folder>/analysis")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    return ap.parse_args()


@torch.no_grad()
def logits_plain_flip(model, ds, device, args):
    dl = torch.utils.data.DataLoader(ds, args.batch, num_workers=args.workers)
    plain, flip = [], []
    for b in dl:
        x = b[0].to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            o1, o2 = model(x), model(torch.flip(x, dims=[-1]))
        plain.append((o1[0] if isinstance(o1, tuple) else o1).float().cpu())
        flip.append((o2[0] if isinstance(o2, tuple) else o2).float().cpu())
    return torch.cat(plain).numpy(), torch.cat(flip).numpy()


def nll(lg, y, temp=1.0):
    z = lg / temp
    z = z - z.max(1, keepdims=True)
    return float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean())


def macro_f1(y, pred):
    return float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))


def short(m):
    return {k: round(m[k], 4) for k in ("accuracy", "macro_f1", "balanced_accuracy", "ece_15bin", "nll")}


def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [(rj.parent, json.load(open(rj))) for f in args.runs for rj in sorted(Path(f).rglob("results.json"))
            if (rj.parent / "best.pt").exists()]
    if not runs:
        sys.exit("no runs with results.json + best.pt found")
    first = runs[0][1]["args"]
    ns = SimpleNamespace(data=args.data, splits=args.splits, min_train=first.get("min_train", 15), limit=0)
    data_root, df, classes = T.load_table(ns)
    cache = Path(args.cache_dir)
    T.build_cache(data_root, df[df["split"] != "train"], cache, first.get("cache_size", 512))
    tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    yv, yt = va["y"].to_numpy(), te["y"].to_numpy()
    counts = np.bincount(tr["y"], minlength=len(classes))
    logp = np.log(counts / counts.sum())
    meta = pd.read_csv(data_root / "Metadata.csv", encoding="utf-8-sig")
    plant_of = dict(zip(meta["Disease"], meta["Plant"]))
    host = np.array([plant_of[c] for c in classes])
    # pathogen = class name without its host prefix ("zucchini powdery mildew" -> "powdery mildew");
    # an approximation that relies on consistent naming across hosts
    pathogen = np.array([c[len(p):].strip() if c.startswith(p.lower()) else c
                         for c, p in zip(classes, host)])
    out = Path(args.out) if args.out else Path(args.runs[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    per_run = {}
    for run_dir, r in runs:
        a = r["args"]
        if r.get("classes") != classes:
            print(f"SKIP {run_dir.name}: class list differs")
            continue
        t0 = time.time()
        files = {k: out / f"{run_dir.name}_{k}.npy" for k in ("val", "val_flip", "test", "test_flip")}
        if all(p.exists() for p in files.values()):
            lg = {k: np.load(p) for k, p in files.items()}
        else:
            model = T.make_model(a, len(classes), pretrained=False).to(device).eval()
            model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
            pool = tr["stem"].tolist()
            pred_dir = Path(args.pred_dir) if args.pred_dir else None
            mk = lambda d: T.PlantDS(d, cache, a["mode"], T.transforms(a["img_size"])[1], False, pool,
                                     a.get("seed", 0), pred_dir, a.get("mask_source", "gt"))
            lg = {}
            lg["val"], lg["val_flip"] = logits_plain_flip(model, mk(va), device, args)
            lg["test"], lg["test_flip"] = logits_plain_flip(model, mk(te), device, args)
            for k, p in files.items():
                np.save(p, lg[k])
        # reproducibility: recomputed test accuracy vs. the one saved by the training run
        saved = r["test"]["accuracy"]
        res = {"group": re.sub(r"_s\d+(?=_|$)", "", run_dir.name), "seed": a.get("seed"),
               "test_saved_acc": saved, "test": short(T.metrics(lg["test"], yt))}
        tta_v, tta_t = (lg["val"] + lg["val_flip"]) / 2, (lg["test"] + lg["test_flip"]) / 2
        res["test_flip_tta"] = short(T.metrics(tta_t, yt))
        res["val"], res["val_flip_tta"] = short(T.metrics(lg["val"], yv)), short(T.metrics(tta_v, yv))
        temps = np.exp(np.linspace(np.log(0.5), np.log(5.0), 61))
        tbest = float(min(temps, key=lambda t: nll(lg["val"], yv, t)))
        res["temperature"] = round(tbest, 3)
        res["test_temp_scaled"] = short(T.metrics(lg["test"] / tbest, yt))
        taus = np.round(np.arange(0, 2.01, 0.25), 2)
        tau = float(max(taus, key=lambda t: macro_f1(yv, (lg["val"] - t * logp).argmax(1))))
        res["logit_adjust_tau"] = tau
        res["test_logit_adjusted"] = short(T.metrics(lg["test"] - tau * logp, yt))
        pred = lg["test"].argmax(1)
        res["host_accuracy"] = float((host[pred] == host[yt]).mean())
        err = pred != yt
        res["errors_within_same_host"] = float((host[pred][err] == host[yt][err]).mean())
        same_h, same_p = host[pred] == host[yt], pathogen[pred] == pathogen[yt]
        res["pathogen_accuracy_any_host"] = float(same_p.mean())
        res["err_right_pathogen_wrong_host"] = float((same_p & ~same_h)[err].mean())
        res["err_right_host_wrong_pathogen"] = float((~same_p & same_h)[err].mean())
        res["err_both_wrong"] = float((~same_p & ~same_h)[err].mean())
        res["per_class_f1"] = f1_score(yt, pred, labels=np.arange(len(classes)), average=None, zero_division=0).tolist()
        res["confusions"] = collections.Counter(zip(yt[err].tolist(), pred[err].tolist()))
        res["_logits"] = lg
        per_run[run_dir.name] = res
        print(f"{run_dir.name}: test acc saved {saved:.4f} / recomputed {res['test']['accuracy']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    report = {}
    for grp in sorted({v["group"] for v in per_run.values()}):
        R = [v for v in per_run.values() if v["group"] == grp]
        mean = lambda f: (float(np.mean([f(v) for v in R])), float(np.std([f(v) for v in R], ddof=1)) if len(R) > 1 else 0.0)
        g = {"seeds": len(R)}
        for key in ("test", "test_flip_tta", "test_temp_scaled", "test_logit_adjusted", "val", "val_flip_tta"):
            g[key] = {m: mean(lambda v, k=key, m=m: v[k][m]) for m in R[0][key]}
        g["temperature"] = mean(lambda v: v["temperature"])
        g["logit_adjust_tau"] = mean(lambda v: v["logit_adjust_tau"])
        g["host_accuracy"] = mean(lambda v: v["host_accuracy"])
        g["errors_within_same_host"] = mean(lambda v: v["errors_within_same_host"])
        for k in ("pathogen_accuracy_any_host", "err_right_pathogen_wrong_host",
                  "err_right_host_wrong_pathogen", "err_both_wrong"):
            g[k] = mean(lambda v, k=k: v[k])
        ens = np.mean([v["_logits"]["test"] for v in R], 0)
        ens_tta = np.mean([(v["_logits"]["test"] + v["_logits"]["test_flip"]) / 2 for v in R], 0)
        g["seed_ensemble_test"], g["seed_ensemble_flip_tta_test"] = short(T.metrics(ens, yt)), short(T.metrics(ens_tta, yt))
        f1c = np.mean([v["per_class_f1"] for v in R], 0)
        present = np.isin(np.arange(len(classes)), yt)
        pc = pd.DataFrame({"class": classes, "host": host, "train_n": counts, "test_n": np.bincount(yt, minlength=len(classes)),
                           "f1": f1c})[present]
        pc.sort_values("f1").to_csv(out / f"{grp}_per_class.csv", index=False)
        g["spearman_f1_vs_train_n"] = float(pc[["f1", "train_n"]].corr(method="spearman").iloc[0, 1])
        bins = [(15, 30), (30, 60), (60, 10**6)]
        g["macro_f1_by_train_n"] = {f"{lo}-{hi - 1 if hi < 10**6 else 'max'}": round(float(pc[(pc.train_n >= lo) & (pc.train_n < hi)].f1.mean()), 4)
                                    for lo, hi in bins}
        g["worst_classes"] = pc.nsmallest(8, "f1")[["class", "train_n", "test_n", "f1"]].round(3).values.tolist()
        conf = collections.Counter()
        for v in R:
            conf.update(v["confusions"])
        g["top_confusions"] = [[classes[i], classes[j], n, bool(host[i] == host[j])] for (i, j), n in conf.most_common(12)]
        report[grp] = g

    for v in per_run.values():
        v.pop("_logits")
        v["confusions"] = {f"{classes[i]} -> {classes[j]}": n for (i, j), n in v["confusions"].most_common(20)}
    json.dump({"groups": report, "runs": per_run}, open(out / "analysis.json", "w"), indent=2, default=float)

    f = lambda t: f"{t[0] * 100:.2f} ± {t[1] * 100:.2f}"
    for grp, g in report.items():
        print(f"\n===== {grp} ({g['seeds']} seeds; test %, mean ± std) =====")
        for key, label in [("test", "plain"), ("test_flip_tta", "+ flip TTA"), ("test_temp_scaled", "+ temperature scaling"),
                           ("test_logit_adjusted", "+ logit adjustment")]:
            m = g[key]
            print(f"{label:24s} acc {f(m['accuracy'])}  macroF1 {f(m['macro_f1'])}  balAcc {f(m['balanced_accuracy'])}  "
                  f"ECE {f(m['ece_15bin'])}")
        for key, label in [("seed_ensemble_test", "seed ensemble"), ("seed_ensemble_flip_tta_test", "ensemble + flip")]:
            m = g[key]
            print(f"{label:24s} acc {m['accuracy'] * 100:.2f}  macroF1 {m['macro_f1'] * 100:.2f}  "
                  f"balAcc {m['balanced_accuracy'] * 100:.2f}  ECE {m['ece_15bin'] * 100:.2f}")
        print(f"temperature {g['temperature'][0]:.2f} | logit-adjust tau {g['logit_adjust_tau'][0]:.2f} | "
              f"host (plant) accuracy {f(g['host_accuracy'])} | errors within the same plant {f(g['errors_within_same_host'])}")
        print(f"pathogen accuracy (any host) {f(g['pathogen_accuracy_any_host'])} | errors: right pathogen/wrong host "
              f"{f(g['err_right_pathogen_wrong_host'])}, right host/wrong pathogen {f(g['err_right_host_wrong_pathogen'])}, "
              f"both wrong {f(g['err_both_wrong'])}")
        print(f"per-class F1 vs train images: Spearman {g['spearman_f1_vs_train_n']:.2f}; "
              f"macro-F1 by train-set size {g['macro_f1_by_train_n']}")
        print("worst classes (class, train_n, test_n, F1):")
        for row in g["worst_classes"]:
            print(f"   {row}")
        print("top confusions (true -> predicted, count over seeds, same plant?):")
        for row in g["top_confusions"]:
            print(f"   {row[0]} -> {row[1]}: {row[2]} ({'same plant' if row[3] else 'DIFFERENT plant'})")
    print(f"\nwrote {out / 'analysis.json'}")


if __name__ == "__main__":
    main()
