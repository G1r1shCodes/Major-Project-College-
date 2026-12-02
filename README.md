# Lesion-aware plant disease classification on PlantSeg

B.Tech AI/ML major project. We ask whether pixel-level lesion masks, used **only during training**, make
an in-the-wild plant disease classifier better. Along the way we audit the PlantSeg data for leakage and
build the strongest honest 94-class classifier we can on free GPUs.

> **Writing the paper?** Start with [`PAPER_GUIDE.md`](PAPER_GUIDE.md): contributions, every number with
> its source table, reporting rules, a section-by-section outline and the related work.

## Headline results

All numbers are top-1 accuracy on the PlantSeg **94-class** test set (1,405 images) and on its
**copy-free** subset (1,175 images with no near-duplicate in train/val). Mean ± SD over seeds.

| Result | Full test | Copy-free | Source |
|---|---|---|---|
| Lesion loss on EfficientNet-B0 (masks in training only), gain over the same model without it, 5 seeds | **+1.15** (5/5, p = 0.011) | **+1.36** (5/5, p = 0.014) | [T2](results/tables/T2_efficientnet_b0_lesion_experiments.md) |
| Same loss on random masks (control) | +0.23 (p = 0.23) | +0.48 (p = 0.12) | T2 |
| Lesion loss on DINOv2 ViT-S (3 seeds) / PlantCLEF ViT-B (1 seed) | -0.55 / -0.71 | -0.37 / -0.42 | [T3](results/tables/T3_dinov2_vits_lesion_supervision.md), [T5](results/tables/T5_plantclef_vitb_changes.md) |
| Best single model: PlantCLEF2024 DINOv2 ViT-B/14, 3 seeds | 86.38 ± 0.34 | 84.68 ± 0.53 | [T4](results/tables/T4_backbones.md) |
| Best single model overall: DINOv2 ViT-L/14 refit on train+val (2 seeds) | 87.54 / 86.98 | 86.13 / 85.62 | [T6](results/tables/T6_ensembles.md) |
| **Final ensemble: 14 ViTs, 3 families, equal weights fixed in advance** | **88.75** | **87.40** | [T6](results/tables/T6_ensembles.md) |
| Test images with a near-duplicate in train/val (second audit) | 230 of 1,405 (16.4%) | – | [T1](results/tables/T1_dataset_and_audits.md) |

Status (2026-12-02): final. The ensemble includes 4 train+val refits (2 DINOv2 ViT-B, 2 ViT-L); the
4 PlantCLEF ViT-B refits were never run, so that family uses its 6 train-only models. Training the
PlantCLEF ViT-B at 392 px instead of 280 px did not pass its validation rule (see PAPER_GUIDE section 10).

**Live demo:** [`demo/`](demo/) is a Streamlit app (sample photos or upload; disease name plus a lesion
highlight). See [`demo/README.md`](demo/README.md) for running it locally or on Streamlit Community Cloud.

![Lesion supervision effect](results/figures/F1_lesion_supervision_effect.png)

![Backbones and ensemble](results/figures/F2_backbones_and_ensemble.png)

## Repository map

| Path | What it holds |
|---|---|
| `PAPER_GUIDE.md` | Everything the paper needs: claims, numbers, protocol, outline, limitations, related work |
| `results/tables/` | Paper-ready tables (Markdown + CSV), generated from the raw results; `all_runs.csv` lists all runs |
| `results/figures/` | Paper-ready figures (PNG 300 dpi + PDF) |
| `results/runs/<source>/<run>/` | `results.json` (settings, validation/test metrics, training time) and `log.csv` (per-epoch curves) of every run |
| `results/predictions/` | Every run's test predictions (`test_predictions.npz`) and the ensemble members' test probabilities |
| `demo/` | Streamlit demo app (cloud model weights included, about 210 MB) |
| `results/eval_summaries/` | Test-resolution and test-time-view evaluations |
| `docs/lab_notebook.md` | The full research log: every experiment, decision rule and result, in order |
| `docs/related_work.md` | Related work and published accuracies, with DOIs |
| `docs/data_audit_report.txt` | First dataset audit (masks, metadata, duplicates) |
| `scripts/` | All code (training, evaluation, splits, audits) |
| `splits/` | Split file and the duplicate / label-conflict lists |
| `kaggle/kernels/` | The Kaggle notebooks that ran each experiment; `kaggle/kaggle_tools.ps1` pushes and watches them |
| `tools/make_paper_tables.py` | Regenerates `results/tables` and `results/figures` from this repository alone |

`results/runs/` sources: `baseline`, `lsc`, `bde-dinov2` are pilot runs made before an image-orientation
fix (use them only as pilots); `recipe`, `final-b0`, `final-b0-extra`, `expc`, `final-dinov2`,
`dinov2-part2`, `dinov2-improve`, `pc24`, `round2`, `vitl` are on the final pipeline (Kaggle T4);
`laptop-budget` ran on an RTX 3050 laptop (compare only within itself).

## Method in one paragraph

The lesion-supervised classifier (LSC) adds a 1x1 lesion head on the backbone's last feature map (CNN
grid or ViT patch-token grid). Training loss = cross-entropy + λ·(BCE + soft Dice) between the lesion
logits and the binarised mask averaged into the same grid (λ = 1). The classifier still sees global
average pooling, so **inference needs only the RGB photo**. Controls: the same head with λ = 0
(reference), and the same loss on another image's mask (random-mask control). Backbones: EfficientNet-B0
(ImageNet), DINOv2 ViT-S/B/L, and the PlantCLEF2024 DINOv2 ViT-B/14 (plant-pretrained).

## Reproducing

Software: Python 3.10+, PyTorch 2.x (runs used 2.11 on Kaggle T4), timm 1.0.x, scikit-learn, pandas,
OpenCV, matplotlib (`pip install -r requirements.txt`).

1. Get PlantSeg (the 7,774-image release with `Metadata.csv`, `images/`, `annotations/`) from its
   official source and place it at `plantseg/plantseg/`. The data is not in this repository.
2. Splits are already in `splits/`; `python scripts/make_splits.py plantseg/plantseg --out splits`
   rebuilds the first audit.
3. Train (examples; all options are documented at the top of `scripts/train_cls.py`):

```
# EfficientNet-B0, LSC reference (λ = 0) and lesion loss (λ = 1); 320 px, label smoothing 0.1, 30 epochs
python scripts/train_cls.py --mode lsc --pool gap --seg-weight 0 --label-smoothing 0.1 --seed 0 --data plantseg/plantseg --splits splits/splits.csv
python scripts/train_cls.py --mode lsc --pool gap --seg-weight 1 --label-smoothing 0.1 --seed 0 --data plantseg/plantseg --splits splits/splits.csv
# PlantCLEF2024 ViT-B/14 (checkpoint: Zenodo record 10848263, CC BY 4.0)
python scripts/train_cls.py --mode image --arch vit_base_patch14_reg4_dinov2.lvd142m --init-ckpt <checkpoint> --batch 32 --drop-path 0.1 --backbone-lr-mult 0.1 --img-size 280 --lr 2e-4 --seed 0 --data plantseg/plantseg --splits splits/splits.csv
```

4. Evaluate: `python scripts/copyfree_report.py <runs folder>` (full + copy-free metrics),
   `scripts/eval_res.py` (test resolution), `scripts/final_ensemble.py` (the declared ensemble rule).
5. Tables and figures: `python tools/make_paper_tables.py`.

Model weights (several GB) are not included; ask the authors.

## Data and model credits

- PlantSeg: in-the-wild plant disease segmentation dataset (cite the PlantSeg paper; respect its licence).
- DINOv2 (Oquab et al., 2023) weights via timm.
- PlantCLEF2024 pretrained DINOv2 ViT-B/14 (Pl@ntNet; Zenodo 10848263, CC BY 4.0).
- PlantDoc (Singh et al., CODS-COMAD 2020) for the cross-dataset test.
