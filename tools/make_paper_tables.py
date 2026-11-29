#!/usr/bin/env python3
"""
Regenerate the paper tables (results/tables/*.md + *.csv) and figures (results/figures/*.png + *.pdf)
from the files in this repository only:

  results/runs/<source>/<run>/results.json            validation metrics, settings, training time
  results/predictions/test_predictions.npz            each run's predicted class + top-5 on the 1,405 test images
  results/predictions/ensemble_members_test_probs.npz  test probabilities of the final-ensemble members
  splits/*.csv, splits/split_summary.json             splits and the duplicate audits

    python tools/make_paper_tables.py

Every number is recomputed from predictions (accuracy, macro-F1, top-5, and the same on the copy-free
test subset). Paired comparisons match runs by seed; p-values are paired t-tests over seeds.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
RES, SPL = ROOT / "results", ROOT / "splits"
TAB, FIG = RES / "tables", RES / "figures"
PILOT = {"baseline", "lsc", "bde-dinov2"}      # ran on the image cache before the EXIF-orientation fix


def macro_f1(y, p):
    return f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0) * 100


def load_runs():
    P = np.load(RES / "predictions/test_predictions.npz", allow_pickle=False)
    y, cf = P["y"].astype(int), P["copyfree"].astype(bool)
    rows = []
    for i, (run, src) in enumerate(zip(P["run"], P["source"])):
        r = json.loads((RES / "runs" / src / run / "results.json").read_text(encoding="utf-8"))
        a, p, t5 = r["args"], P["pred"][i].astype(int), P["top5"][i].astype(int)
        rows.append(dict(
            source=src, pipeline=("pilot (pre-fix cache)" if src in PILOT else
                                  "laptop RTX 3050" if src == "laptop-budget" else "final"),
            run=run, mode=a.get("mode"), arch=a.get("arch"), seed=a.get("seed"), img_size=a.get("img_size"),
            epochs=a.get("epochs"), lr=a.get("lr"), label_smoothing=a.get("label_smoothing"),
            seg_weight=a.get("seg_weight"), mask_frac=a.get("mask_frac"), trainval=bool(a.get("trainval", False)),
            val_f1=r["val"]["macro_f1"] * 100, test_acc=(p == y).mean() * 100, test_f1=macro_f1(y, p),
            top5=(t5 == y[:, None]).any(1).mean() * 100, cf_acc=(p[cf] == y[cf]).mean() * 100,
            cf_f1=macro_f1(y[cf], p[cf]), train_min=r.get("train_minutes"), best_epoch=r.get("best_epoch"),
            gpu=r.get("gpu")))
    return pd.DataFrame(rows), y, cf


def pick(df, spec):
    """spec: list of (source, regex on the run folder name)."""
    m = np.zeros(len(df), bool)
    for src, rx in spec:
        m |= ((df.source == src) & df.run.str.fullmatch(rx)).to_numpy()
    return df[m].sort_values("seed").reset_index(drop=True)


METRICS = [("test_acc", "Test acc"), ("test_f1", "Test macro-F1"), ("cf_acc", "Copy-free acc"),
           ("cf_f1", "Copy-free macro-F1"), ("top5", "Top-5")]


def summarize(g, label, extra=None):
    row = {"Arm": label, "Runs": len(g), "Val macro-F1": g.val_f1.mean()}
    for c, name in METRICS:
        row[name] = g[c].mean()
        row[name + " SD"] = g[c].std(ddof=1) if len(g) > 1 else np.nan
    if extra:
        row.update(extra(g))
    return row


def paired(a, b, label):
    j = a.merge(b, on="seed", suffixes=("", "_ref"))
    row = {"Comparison": label, "Seeds": len(j)}
    for c, name in (("test_acc", "acc"), ("cf_acc", "copy-free acc"), ("test_f1", "macro-F1"), ("cf_f1", "copy-free F1")):
        d = j[c] - j[c + "_ref"]
        row[f"d {name}"] = d.mean()
        row[f"{name} up"] = f"{(d > 0).sum()}/{len(d)}"
        row[f"{name} p"] = stats.ttest_rel(j[c], j[c + "_ref"]).pvalue if len(j) > 2 else np.nan
    return row


def fmt_summary(df):
    out = pd.DataFrame({"Arm": df["Arm"], "Runs": df["Runs"], "Val macro-F1": df["Val macro-F1"].map("{:.2f}".format)})
    for _, name in METRICS:
        out[name] = [f"{m:.2f}" if np.isnan(s) else f"{m:.2f} ± {s:.2f}" for m, s in zip(df[name], df[name + " SD"])]
    for c in df.columns:
        if c not in out.columns and not c.endswith(" SD") and c not in [n for _, n in METRICS]:
            out[c] = df[c]
    return out


def fmt_paired(df):
    out = pd.DataFrame({"Comparison": df["Comparison"], "Seeds": df["Seeds"]})
    for name in ("acc", "copy-free acc", "macro-F1", "copy-free F1"):
        out["Δ " + name] = [f"{d:+.2f} ({u}{'' if np.isnan(p) else f', p={p:.3f}'})"
                            for d, u, p in zip(df[f"d {name}"], df[f"{name} up"], df[f"{name} p"])]
    return out


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write(name, title, note, *parts):
    """parts: (csv_df, md_df, subtitle) tuples."""
    md = [f"# {title}", "", note, ""]
    for k, (csv_df, md_df, sub) in enumerate(parts):
        csv_df.to_csv(TAB / f"{name}{'' if k == 0 else f'_{k + 1}'}.csv", index=False, float_format="%.4f")
        if sub:
            md += [f"## {sub}", ""]
        md += [md_table(md_df), ""]
    (TAB / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote results/tables/{name}.md")


# ------------------------------------------------------------------ tables
def table_dataset():
    s = json.loads((SPL / "split_summary.json").read_text())
    sp = pd.read_csv(SPL / "splits.csv")
    d = sp[(sp.split != "excluded") & ~sp.label_conflict.astype(str).str.lower().eq("true")]
    cnt = d[d.split == "train"].disease.value_counts()
    keep = cnt[cnt >= 15].index
    d = d[d.disease.isin(keep)]
    n = d.split.value_counts()
    tr, te = d[d.split == "train"].disease.value_counts(), d[d.split == "test"].disease.value_counts()
    cf = pd.read_csv(SPL / "test_copyfree.csv")
    tc = pd.read_csv(SPL / "train_conflicts.csv")
    pairs = pd.read_csv(SPL / "train_conflict_pairs.csv")
    rows = [
        ("PlantSeg images (image/mask pairs)", s["images"]),
        ("Official split train / val / test", f"{s['official_counts']['train']} / {s['official_counts']['val']} / {s['official_counts']['test']}"),
        ("Audit 1 (dHash <= 6 + thumbnail corr >= 0.90): confirmed near-duplicate pairs", s["confirmed_pairs"]),
        ("  pairs crossing official splits / with different labels", f"{s['pairs_crossing_official_splits']} / {s['pairs_with_different_labels']}"),
        ("  train/val images excluded as near-duplicates of test images", s["reasons"]["near-duplicate of a test image"]),
        ("  val images moved to train (near-duplicate of a train image)", s["reasons"]["near-duplicate of a train image (moved val->train)"]),
        ("  images dropped for label conflicts (all splits)", sum(s["label_conflict_images_by_split"].values())),
        ("Classes kept (>= 15 training images) / dropped", f"{len(keep)} / {len(cnt) - len(keep)}"),
        ("Classification split train / val / test", f"{n['train']} / {n['val']} / {n['test']}"),
        ("Training images per class min / median / max", f"{tr.min()} / {int(tr.median())} / {tr.max()}"),
        ("Test images per class min / median / max", f"{te.min()} / {int(te.median())} / {te.max()}"),
        ("Audit 2 (DINOv2 retrieval + SIFT/RANSAC): test images with a train/val near-duplicate",
         f"{int(cf.has_near_dup.sum())} ({cf.has_near_dup.mean() * 100:.1f}%, lower bound)"),
        ("  of which the near-duplicate has a different label", int(cf.near_dup_diff_label.sum())),
        ("Copy-free test subset", int((~cf.has_near_dup).sum())),
        ("Audit 3: same photo under two labels inside train+val (images / pairs)", f"{len(tc)} / {len(pairs)}"),
    ]
    t = pd.DataFrame(rows, columns=["Quantity", "Value"])
    write("T1_dataset_and_audits", "Dataset, splits and duplicate audits",
          "PlantSeg as used here; the classification task has 94 classes (never 115).", (t, t, None))


def table_b0(df):
    A = [("recipe", r"image_efficientnet_b0_s[0-2]_ls01"), ("final-b0", r"image_efficientnet_b0_s[34]")]
    arms = [
        ("A whole image", A),
        ("B true lesion mask as 4th channel (oracle, test needs the mask)", [("final-b0-extra", r"gt_mask_efficientnet_b0_s\d")]),
        ("C predicted mask as 4th channel, binary", [("expc", r"pred_mask_efficientnet_b0_s\d")]),
        ("C predicted mask as 4th channel, soft", [("expc", r"prob_map_efficientnet_b0_s\d")]),
        ("D random mask as 4th channel (control)", [("final-b0-extra", r"random_mask_efficientnet_b0_s\d")]),
        ("E lesion pixels only", [("final-b0-extra", r"lesion_only_efficientnet_b0_s\d")]),
        ("E lesion erased (context only)", [("final-b0-extra", r"background_only_efficientnet_b0_s\d")]),
        ("LSC reference (lesion head, loss weight 0)", [("final-b0", r"lsc-gap-w0-gt-f1_efficientnet_b0_s\d")]),
        ("LSC lesion loss (masks in training only)", [("final-b0", r"lsc-gap-w1-gt-f1_efficientnet_b0_s\d")]),
        ("LSC lesion loss on random masks (control)", [("final-b0", r"lsc-gap-w1-random-f1_efficientnet_b0_s\d")]),
        ("LSC lesion-weighted pooling + loss", [("final-b0-extra", r"lsc-lesion-w1-gt-f1_efficientnet_b0_s\d")]),
    ]
    G = {lab: pick(df, spec) for lab, spec in arms}
    s = pd.DataFrame([summarize(g, lab) for lab, g in G.items()])
    k = list(G)
    comps = pd.DataFrame([
        paired(G[k[8]], G[k[7]], "LSC lesion loss vs LSC reference"),
        paired(G[k[9]], G[k[7]], "LSC random-mask control vs LSC reference"),
        paired(G[k[8]], G[k[9]], "LSC lesion loss vs random-mask control"),
        paired(G[k[8]], G[k[0]], "LSC lesion loss vs whole image"),
        paired(G[k[10]], G[k[7]], "Lesion pooling + loss vs LSC reference"),
        paired(G[k[10]], G[k[8]], "Lesion pooling + loss vs LSC lesion loss"),
        paired(G[k[1]], G[k[0]], "B oracle mask channel vs whole image"),
        paired(G[k[2]], G[k[0]], "C predicted mask (binary) vs whole image"),
        paired(G[k[2]], G[k[4]], "C predicted mask (binary) vs random mask channel"),
        paired(G[k[4]], G[k[0]], "D random mask channel vs whole image"),
        paired(G[k[5]], G[k[0]], "E lesion only vs whole image"),
        paired(G[k[6]], G[k[0]], "E lesion erased vs whole image"),
    ])
    write("T2_efficientnet_b0_lesion_experiments", "EfficientNet-B0: lesion supervision, mask inputs and context",
          "Final recipe (320 px, label smoothing 0.1, 30 epochs, Kaggle T4). Mean ± SD over seeds; paired "
          "comparisons match seeds (seeds up / seeds, paired t-test p).",
          (s, fmt_summary(s), "Arms"), (comps, fmt_paired(comps), "Paired comparisons"))
    return G


def table_vits(df):
    arms = [
        ("Whole image", [("final-dinov2", r"image_vit_small_patch14_dinov2\.lvd142m_s\d_lr2e-4")]),
        ("LSC reference (lesion head, loss weight 0)", [("final-dinov2", r"lsc-gap-w0-gt-f1_vit_small_patch14_dinov2\.lvd142m_s\d_lr2e-4")]),
        ("LSC lesion loss", [("final-dinov2", r"lsc-gap-w1-gt-f1_vit_small_patch14_dinov2\.lvd142m_s\d_lr2e-4")]),
        ("LSC lesion loss on random masks (control)", [("final-dinov2", r"lsc-gap-w1-random-f1_vit_small_patch14_dinov2\.lvd142m_s\d_lr2e-4")]),
        ("True lesion mask as 4th channel (oracle, test needs the mask)",
         [("dinov2-part2", r"gt_mask_vit_small_patch14_dinov2\.lvd142m_s\d_lr2e-4_split")]),
    ]
    G = {lab: pick(df, spec) for lab, spec in arms}
    s = pd.DataFrame([summarize(g, lab) for lab, g in G.items()])
    k = list(G)
    comps = pd.DataFrame([paired(G[k[2]], G[k[1]], "LSC lesion loss vs LSC reference"),
                          paired(G[k[3]], G[k[1]], "LSC random-mask control vs LSC reference"),
                          paired(G[k[2]], G[k[0]], "LSC lesion loss vs whole image"),
                          paired(G[k[4]], G[k[0]], "Oracle mask channel vs whole image")])
    write("T3_dinov2_vits_lesion_supervision", "DINOv2 ViT-S/14: lesion supervision",
          "280 px, head LR 2e-4, backbone x0.1, drop-path 0.1, batch 32, 30 epochs. Mean ± SD over 3 seeds.",
          (s, fmt_summary(s), "Arms"), (comps, fmt_paired(comps), "Paired comparisons"))
    return G


PC24_BASE = [("pc24", r"image_vit_base_patch14_reg4_dinov2\.lvd142m_s0_pc24_lr2e-4"),
             ("round2", r"image_vit_base_patch14_reg4_dinov2\.lvd142m_s[12]_pc24_lr2e-4")]


def table_backbones(df, b0_whole):
    tm = lambda g: {"Train min (T4)": round(g.train_min.mean(), 1), "Test px": int(g.img_size.iloc[0])}
    arms = [
        ("EfficientNet-B0 (ImageNet)", b0_whole),
        ("DINOv2 ViT-S/14", pick(df, [("final-dinov2", r"image_vit_small_patch14_dinov2\.lvd142m_s\d_lr2e-4")])),
        ("DINOv2 ViT-B/14", pick(df, [("dinov2-improve", r"image_vit_base_patch14_dinov2\.lvd142m_s0_b280_lr2e-4")])),
        ("PlantCLEF2024 DINOv2 ViT-B/14 (plant pretraining)", pick(df, PC24_BASE)),
        ("DINOv2 ViT-L/14", pick(df, [("vitl", r"image_vit_large_patch14_dinov2\.lvd142m_s\d_l224")])),
    ]
    s = pd.DataFrame([summarize(g, lab, tm) for lab, g in arms])
    write("T4_backbones", "Backbones (whole image, single models)",
          "Mean ± SD over runs (seeds). Training size = the test size listed (x1 scale). Validation-chosen test "
          "scales and ensembles are in T6.", (s, fmt_summary(s), None))
    return dict(arms)


def table_pc24_round2(df):
    arms = [
        ("Base recipe (3 seeds)", pick(df, PC24_BASE)),
        ("Base recipe, seed 0", pick(df, PC24_BASE[:1])),
        ("+ lesion loss (LSC, seed 0)", pick(df, [("round2", r"lsc-gap-w1-gt-f1_vit_base_patch14_reg4_dinov2\.lvd142m_s0_pc24")])),
        ("+ label smoothing 0.1 (seed 0)", pick(df, [("round2", r".*_s0_pc24_ls01")])),
        ("+ layer-wise LR decay 0.85, backbone x0.3 (seed 0)", pick(df, [("round2", r".*_s0_pc24_llrd")])),
        ("+ lesion-centred training crops p 0.5 (seed 0)", pick(df, [("round2", r".*_s0_pc24_lcrop")])),
        ("head LR 1e-4 instead of 2e-4 (seed 0)", pick(df, [("pc24", r".*_s0_pc24_lr1e-4")])),
    ]
    s = pd.DataFrame([summarize(g, lab) for lab, g in arms])
    write("T5_plantclef_vitb_changes", "PlantCLEF2024 ViT-B/14: one change at a time (round 2)",
          "Each change was screened on validation macro-F1 against the base recipe (adopt only if >= +1 point; "
          "none was). Note the seed range of the base recipe on validation (see the SD).", (s, fmt_summary(s), None))


def table_mask_budget(df):
    arms = [("0% (no lesion loss)", r"lsc-gap-w0-gt-f1_efficientnet_b0_s\d", 0.0)] + [
        (f"{int(f * 100)}%", rf"lsc-gap-w1-gt-f{f:g}_efficientnet_b0_s\d", f) for f in (0.1, 0.25, 0.5, 1.0)]
    rows = []
    for lab, rx, f in arms:
        g = pick(df, [("laptop-budget", rx)])
        if len(g):
            rows.append(summarize(g, lab, lambda g, f=f: {"Mask fraction": f}))
    s = pd.DataFrame(rows)
    write("T7_mask_annotation_budget", "Lesion-mask annotation budget (EfficientNet-B0, laptop GPU)",
          "Fraction of training images whose lesion mask is used by the lesion loss; all runs on the same laptop "
          "(RTX 3050), so compare only within this table. The 0% point has fewer seeds (the queue was stopped).",
          (s, fmt_summary(s), None))
    return s


def table_ensembles():
    E = np.load(RES / "predictions/ensemble_members_test_probs.npz", allow_pickle=False)
    y, cf, fam, prob = E["y"].astype(int), E["copyfree"].astype(bool), E["family"], E["prob"].astype(np.float64)

    def m(p, label, n):
        pr = p.argmax(1)
        return {"Ensemble": label, "Models": n, "Test acc": (pr == y).mean() * 100, "Test macro-F1": macro_f1(y, pr),
                "Top-5": (np.argsort(-p, 1)[:, :5] == y[:, None]).any(1).mean() * 100,
                "Copy-free acc": (pr[cf] == y[cf]).mean() * 100, "Copy-free macro-F1": macro_f1(y[cf], pr[cf])}
    rows, fams = [], {}
    for f in dict.fromkeys(fam):
        fams[f] = prob[fam == f].mean(0)
        rows.append(m(fams[f], f"{f} family", int((fam == f).sum())))
    rows.append(m(np.mean(list(fams.values()), 0), "FINAL: equal weight per family", len(fam)))
    rows.append(m(prob.mean(0), "secondary: equal weight per model", len(fam)))
    s = pd.DataFrame(rows)
    members = pd.DataFrame({"Family": fam, "Run": E["run"]})
    md = s.copy()
    for c in md.columns[2:]:
        md[c] = md[c].map("{:.2f}".format)
    write("T6_ensembles", "Ensembles (rule declared before the results; scripts/final_ensemble.py)",
          "Probability averaging; equal weight per family, equal weight per model inside a family. PC24 and plain "
          "ViT-B tested at 1.15x their training size, ViT-L at 1x (validation choices).",
          (s, md, "Results"), (members, members, "Members"))
    return s


# ------------------------------------------------------------------ figures
BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis="x" if ax.get_xlim() else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote results/figures/{name}.png/.pdf")


def fig_lesion_effect(b0, vits, df):
    import matplotlib.pyplot as plt
    k0, kv = list(b0), list(vits)
    pc_base = pick(df, PC24_BASE[:1])
    pc_lsc = pick(df, [("round2", r"lsc-gap-w1-gt-f1_vit_base_patch14_reg4_dinov2\.lvd142m_s0_pc24")])
    groups = [("EfficientNet-B0\nlesion loss", b0[k0[8]], b0[k0[7]], BLUE),
              ("EfficientNet-B0\nrandom masks", b0[k0[9]], b0[k0[7]], ORANGE),
              ("DINOv2 ViT-S\nlesion loss", vits[kv[2]], vits[kv[1]], BLUE),
              ("DINOv2 ViT-S\nrandom masks", vits[kv[3]], vits[kv[1]], ORANGE),
              ("PlantCLEF ViT-B\nlesion loss\n(1 seed)", pc_lsc, pc_base, BLUE)]
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    for i, (lab, a, b, col) in enumerate(groups):
        j = a.merge(b, on="seed", suffixes=("", "_ref"))
        d = (j.cf_acc - j.cf_acc_ref).to_numpy()
        xs = i + np.linspace(-0.12, 0.12, len(d)) if len(d) > 1 else np.array([i])
        ax.scatter(xs, d, s=46, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.hlines(d.mean(), i - 0.25, i + 0.25, color=INK, linewidth=2, zorder=4)
        ax.annotate(f"{d.mean():+.2f}", (i + 0.28, d.mean()), va="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8.5, color=INK)
    ax.set_ylabel("Change in copy-free test accuracy\nvs. same model without lesion loss (points)", fontsize=9, color=INK)
    ax.set_xlim(-0.5, len(groups) - 0.3)
    style(ax)
    ax.grid(axis="x", visible=False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="lesion loss (true masks)"),
                       Line2D([], [], marker="o", ls="", color=ORANGE, label="same loss on random masks"),
                       Line2D([], [], color=INK, lw=2, label="mean over seeds")],
              frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "F1_lesion_supervision_effect")
    plt.close(fig)


def fig_backbones(bb, ens):
    import matplotlib.pyplot as plt
    short = {"EfficientNet-B0 (ImageNet)": "EfficientNet-B0", "DINOv2 ViT-S/14": "DINOv2 ViT-S/14",
             "DINOv2 ViT-B/14": "DINOv2 ViT-B/14", "DINOv2 ViT-L/14": "DINOv2 ViT-L/14",
             "PlantCLEF2024 DINOv2 ViT-B/14 (plant pretraining)": "PlantCLEF2024 ViT-B/14"}
    n_ens = int(ens.iloc[3]["Models"])
    labels = [short.get(k, k) for k in bb] + [f"Ensemble of {n_ens} ViTs"]
    full = [g.test_acc.mean() for g in bb.values()] + [float(ens.iloc[3]["Test acc"])]
    cf = [g.cf_acc.mean() for g in bb.values()] + [float(ens.iloc[3]["Copy-free acc"])]
    sdf = [g.test_acc.std(ddof=1) if len(g) > 1 else 0 for g in bb.values()] + [0]
    sdc = [g.cf_acc.std(ddof=1) if len(g) > 1 else 0 for g in bb.values()] + [0]
    n = [f"n={len(g)}" for g in bb.values()] + ["1 ensemble"]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    yy = np.arange(len(labels))[::-1]
    for v, sd, col, off, lab in ((full, sdf, BLUE, 0.15, "full test (1,405 images)"),
                                 (cf, sdc, ORANGE, -0.15, "copy-free test (1,175 images)")):
        ax.errorbar(v, yy + off, xerr=sd, fmt="o", ms=7, color=col, ecolor=col, elinewidth=1.5, capsize=3,
                    markeredgecolor="white", markeredgewidth=1.5, label=lab, zorder=3)
        for x, s_, y_ in zip(v, sd, yy + off):
            ax.annotate(f"{x:.1f}", (x + s_, y_), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
    ax.set_yticks(yy, [f"{l}  ({k})" for l, k in zip(labels, n)], fontsize=8.5, color=INK)
    ax.set_xlabel("Top-1 accuracy, 94 classes (%); mean ± SD over seeds", fontsize=9, color=INK)
    ax.set_xlim(72, 91)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "F2_backbones_and_ensemble")
    plt.close(fig)


def fig_mask_budget(s):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    x = s["Mask fraction"].to_numpy() * 100
    for col, sdcol, colr, lab in (("Test acc", "Test acc SD", BLUE, "full test"), ("Copy-free acc", "Copy-free acc SD", ORANGE, "copy-free test")):
        ax.errorbar(x, s[col], yerr=s[sdcol].fillna(0), fmt="-o", lw=2, ms=7, color=colr, capsize=3,
                    markeredgecolor="white", markeredgewidth=1.5, label=lab)
        ax.annotate(lab, (x[-1], s[col].iloc[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [f"{v:g}%\nn={k}" for v, k in zip(x, s["Runs"])], color=INK, fontsize=8.5)
    ax.set_xlabel("Training images whose lesion mask is used by the lesion loss (n = seeds)", fontsize=9, color=INK)
    ax.set_ylabel("Test accuracy (%), mean ± SD", fontsize=9, color=INK)
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "F3_mask_annotation_budget")
    plt.close(fig)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df, y, cf = load_runs()
    df.to_csv(TAB / "all_runs.csv", index=False, float_format="%.4f")
    print(f"wrote results/tables/all_runs.csv ({len(df)} runs)")
    table_dataset()
    b0 = table_b0(df)
    vits = table_vits(df)
    bb = table_backbones(df, b0["A whole image"])
    table_pc24_round2(df)
    ens = table_ensembles()
    budget = table_mask_budget(df)
    fig_lesion_effect(b0, vits, df)
    fig_backbones(bb, ens)
    fig_mask_budget(budget)


if __name__ == "__main__":
    main()
