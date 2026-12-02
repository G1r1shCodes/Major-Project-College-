# Paper guide

Everything needed to write the paper from this repository. Every number here comes from a table in
`results/tables/` (regenerated from raw predictions by `tools/make_paper_tables.py`) or from a named
section of `docs/lab_notebook.md`. If a number is not in either place, do not use it.

## 1. The story in one paragraph

Pixel-level lesion masks are expensive. We test whether using them **only as a training signal**
(an auxiliary lesion-segmentation loss, no mask at test time) improves in-the-wild plant disease
classification on PlantSeg (94 classes). It does for an ImageNet CNN (EfficientNet-B0: +1.15 test,
+1.36 on copy-free test images, 5/5 seeds), and a random-mask control shows the gain comes from the
mask content. It does not for self-supervised ViTs (DINOv2, PlantCLEF-pretrained DINOv2), whose
features already encode most of the lesion map (linear probes). We also show that PlantSeg's test set
contains near-duplicates of training images (16.4% of test images, a lower bound) and same-photo label
conflicts, release a copy-free test subset, and report a strong 94-class baseline (88.75% full /
87.40% copy-free with an ensemble of plant-pretrained and generic DINOv2 ViTs).

Suggested titles:
- "When do lesion masks help? Training-only lesion supervision for in-the-wild plant disease classification"
- "Lesion supervision helps CNNs, not foundation ViTs: a controlled study on PlantSeg with a leakage-free test set"

## 2. Contributions (each with its evidence)

1. **Controlled test of training-only lesion supervision** with a reference (same head, λ = 0) and a
   random-mask control, across backbones and seeds. Evidence: T2, T3, T5, Figure F1.
2. **Why the effect depends on the backbone**: linear lesion probes on frozen features show that
   DINOv2 features already hold most lesion information (87% of the lesion-trained level without
   lesion training, vs 77% for B0). Evidence: lab notebook, "linear lesion probes".
3. **Data audit of PlantSeg for classification**: near-duplicates across splits, same-photo label
   conflicts, and a copy-free test subset (1,175 images) that we release. Evidence: T1, `splits/`.
4. **Strong, honest 94-class baseline**: backbone comparison (CNN → DINOv2 S/B/L → plant-pretrained
   ViT-B) and a pre-declared equal-weight ensemble. Evidence: T4, T6, Figure F2.
5. Supporting analyses: mask as an input channel (oracle and predicted masks), context ablations,
   annotation budget, cross-dataset test on PlantDoc, background reliance. Evidence: T2, T3, T7, F3,
   lab notebook.

## 3. Numbers to cite

Accuracy = top-1 on the 94-class test set (1,405 images); copy-free = the 1,175 test images with no
near-duplicate in train/val. Mean ± SD over seeds. p = paired t-test over seeds.

| What | Value | Table |
|---|---|---|
| Classes / train / val / test | 94 / 4,838 / 666 / 1,405 | T1 |
| Test images with a train/val near-duplicate | 230 (16.4%, lower bound); 22 under a different label | T1 |
| Same photo under two labels inside train+val | 46 pairs, 80 images | T1 |
| B0 whole image | 76.80 ± 0.78 (copy-free 74.03 ± 0.94) | T2 |
| B0 lesion loss vs LSC reference | +1.15 (5/5, p = 0.011); copy-free +1.36 (5/5, p = 0.014); macro-F1 +1.39 (p = 0.030) | T2 |
| B0 random-mask control vs reference | +0.23 (p = 0.23); copy-free +0.48 (p = 0.12) | T2 |
| B0 lesion loss vs random-mask control | +0.93 (5/5, p = 0.010); copy-free +0.89 (5/5, p = 0.038) | T2 |
| B0 oracle mask as 4th channel vs whole image | +1.99 (3/3, p = 0.115); copy-free +2.13 | T2 |
| B0 predicted mask (segmenter) vs random mask channel | +1.30 (3/3, p = 0.023) | T2 |
| B0 lesion pixels only / lesion erased vs whole image | -7.00 / -8.04 | T2 |
| ViT-S lesion loss vs reference | -0.55 (0/3, p = 0.18); copy-free -0.37 (0/3) | T3 |
| ViT-S oracle mask channel vs whole image | +1.23 (3/3, p = 0.016); copy-free +1.19 (p = 0.043) | T3 |
| PlantCLEF ViT-B lesion loss vs base (seed 0) | -0.71; copy-free -0.42 | T5 |
| Backbones (test / copy-free) | B0 76.80 / 74.03; ViT-S 82.37 / 80.31; ViT-B 85.41 / 83.66 (1 seed); PlantCLEF ViT-B 86.38 / 84.68; ViT-L 85.73 / 84.04 | T4 |
| Final ensemble (14 ViTs incl. 4 train+val refits, 3 families, equal weights declared in advance) | 88.75 test, 87.40 copy-free, macro-F1 86.29 (copy-free 84.98), top-5 98.79 | T6 |
| Without the refits (10 train-only ViTs) | 87.76 test, 86.38 copy-free | lab notebook |
| Refits alone (train+val, last epoch) | ViT-L 87.54 / 86.98 test (copy-free 86.13 / 85.62); ViT-B 86.05 / 86.83 | T6 |
| Mask budget (laptop, B0): 0% / 10% / 25% / 50% / 100% masks | 77.26 / 75.59 / 77.70 / 76.84 / 77.96 (copy-free 74.60 / 72.65 / 74.89 / 73.90 / 75.21) | T7 |

Numbers from the lab notebook (not regenerated here):

| What | Value | Notebook section |
|---|---|---|
| Linear lesion probe (test soft Dice): B0 reference → lesion loss | 0.451 → 0.583 | linear lesion probes |
| Same for DINOv2 ViT-S | 0.557 → 0.640 | linear lesion probes |
| PlantDoc (17 shared classes, 10.8% near-duplicates of PlantSeg removed): B0 lesion loss vs reference | +0.40 (p = 0.40); random masks -1.33 (p = 0.016) | cross-dataset test on PlantDoc |
| Background reliance (bg_gap), B0 lesion loss vs reference | +2.52 (p = 0.017): the loss does not reduce context use | background-reliance test |
| Errors that name the wrong host plant (older 85.20% ensemble) | 64% of errors; plant-level accuracy 90.96% | error analysis of the best ensemble |
| Crop-conditioned accuracy (user names the crop; older ensemble) | 92.88% | error analysis (separate protocol!) |

## 4. Reporting rules

1. The task has **94 classes** (21 classes with < 15 training images are dropped). Never write 115.
2. Report **full test and copy-free** numbers side by side; make claims on copy-free.
3. Every choice was made on validation macro-F1; test was evaluated once per run. Ensemble members and
   weights were declared before the results (lab notebook, 2026-11-29 05:10).
4. Give seeds, mean ± SD and paired tests. Single-seed results (ViT-B plain, PlantCLEF arms) must be
   labelled as such.
5. The crop-conditioned 92.9% is a different (easier) protocol; it can appear only as a separate,
   clearly labelled deployment scenario, never as the 94-class accuracy.
6. Do not claim 90%. Comparable in-the-wild benchmarks report about 76-82% (PlantWild) and 65-77%
   (PlantDoc); there is no published PlantSeg classification result (see `docs/related_work.md`).
7. Pilot runs (`results/runs/baseline`, `lsc`, `bde-dinov2`) used an image cache before an EXIF
   orientation fix; do not put them in final tables.

## 5. Suggested outline

1. **Introduction**: masks are costly; does training-only lesion supervision help, and when? Leakage in
   web-scraped plant datasets. Contributions (section 2).
2. **Related work**: plant disease classification in the wild; joint segmentation + classification;
   privileged information / attention supervision; dataset leakage (`docs/related_work.md`).
3. **Data**: PlantSeg, the 94-class task, splits, the three audits, the copy-free subset (T1).
4. **Method**: LSC (lesion head, CE + λ(BCE + Dice), λ = 1, GAP classifier, no mask at test time);
   reference and random-mask control; backbones (section 6 below).
5. **Experimental protocol**: validation-only selection, seeds, paired tests, copy-free evaluation.
6. **Results**:
   - 6.1 Lesion supervision across backbones (T2, T3, T5, Figure F1).
   - 6.2 Why: lesion probes; mask as input (oracle / predicted); context ablations (T2, T3, notebook).
   - 6.3 Annotation budget (T7, Figure F3).
   - 6.4 Robustness: PlantDoc, background reliance (notebook).
   - 6.5 Best accuracy: backbones and ensemble (T4, T6, Figure F2); error analysis.
7. **Discussion**: lesion supervision pays off when the backbone lacks lesion localisation; foundation
   ViTs already have it; masks are better spent at test time (segmenter → mask channel) for small lesions.
8. **Limitations** (section 8) and **conclusion**.

## 6. Method details (for the Methods section)

- Input: RGB resized to a square (B0 320 px; ViT-S/B 280 px = 20x20 patches; ViT-L 224 px).
- Augmentation: RandomResizedCrop (scale 0.5-1.0), horizontal and vertical flips, colour jitter
  (brightness/contrast/saturation 0.2, hue 0.02). Test: resize only.
- Optimiser: AdamW, weight decay 0.05, batch 32, 30 epochs, 1 warm-up epoch then cosine decay, mixed
  precision. B0: LR 1e-3, label smoothing 0.1. ViTs: head LR 2e-4, backbone LR x0.1, drop-path 0.1.
- Masks: binarised (pixel > 0); averaged into the lesion head's grid (each cell = lesion fraction).
- Lesion loss: BCE + soft Dice (smooth 1), weight λ = 1; the classifier uses global average pooling.
- LSC reference: identical model with λ = 0 (the lesion head exists but is not trained); it differs
  from the plain classifier by a dropout layer, so lesion effects are measured against it.
- Random-mask control: the same loss with the mask of another training image.
- Checkpoint: the epoch with the best validation macro-F1 (train+val refits keep the last epoch).
- Test-time resolution for the ensemble: chosen on validation per backbone family (1.15x for ViT-B,
  1x for ViT-L).
- Hardware: Kaggle Tesla T4 (main runs; B0 about 20 min, ViT-B about 53 min, ViT-L about 134 min per
  run); laptop RTX 3050 for the mask-budget runs.

## 7. Things to report honestly (they make the paper stronger)

- The lesion loss does not help DINOv2 ViTs (T3, T5), and its B0 gain does not transfer to PlantDoc.
- A predicted-mask input channel keeps about two thirds of the oracle gain on test, but validation
  did not confirm it (report as a test-set observation).
- Lesion-centred crops at test time are no better than centre or random crops (lab notebook).
- Validation macro-F1 is noisy at 666 images: one recipe gives 78.92-82.45 across seeds while test
  stays within 86.12-86.76 (T5). This is why decisions use seeds and paired tests.
- The 10% mask budget is below the 0% point (T7); the curve is not monotonic at 2-3 seeds.

## 8. Limitations

- One dataset for training (PlantSeg); PlantDoc is the only external test, with 17 shared classes.
- 3-5 seeds for most claims; single seeds for some ViT-B variants.
- The near-duplicate audit is a lower bound (retrieval + SIFT; some copies may be missed).
- Some hosts cannot be told apart from a leaf photo (squash vs zucchini powdery mildew), and the data
  has label noise (46 same-photo/two-label pairs in training), which caps achievable accuracy.
- Free GPU budget (Kaggle T4): no larger backbones or higher training resolutions were explored fully.

## 9. Where the details are (docs/lab_notebook.md section titles)

- Decision rules (fixed before the results)
- lesion-supervised classifier pilot; mask-as-input and context experiments (pilot pipeline)
- training-recipe tuning (EfficientNet-B0); final runs, main claim on two backbones
- ensembles of the trained models; published accuracies and routes toward 90%
- accuracy improvement round 1; Round 1 / Round 2 / ViT-L results; interim ensemble; final round
- test-time views and lesion zoom; DINOv2 with the true lesion mask as input
- linear lesion probes; background-reliance test; all EfficientNet-B0 experiments on the final recipe
- cross-dataset test on PlantDoc; lesion segmenter for Experiment C
- error analysis of the best ensemble; second near-duplicate audit; label conflicts inside the training pool

## 10. Status

Final as of 2026-12-02. The 4 PlantCLEF ViT-B refits were never run (GPU quota), so that family
uses its 6 train-only models. A 392-px PlantCLEF ViT-B screen (2 seeds) reached validation macro-F1
81.12 against a pre-declared bar of 81.36 and was not adopted (test 86.55 / copy-free 84.94, slightly
above the 280-px runs; report it as a negative result of the declared rule). 90% accuracy was not
reached; in-the-wild 94-class results near 89% compare well with PlantWild/PlantDoc (docs/related_work.md).
