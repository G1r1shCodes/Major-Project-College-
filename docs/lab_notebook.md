# Lab notebook: lesion-aware plant disease classification (PlantSeg v7)

Facts, hypotheses and decisions, in order. Numbers are test-set results averaged over seeds
(mean ± std) unless stated. Split sizes after deduplication and the 15-image class filter:
train 4,838, val 666, test 1,405 images, 94 classes. (PlantSeg has 115 diseases; the 21 with fewer
than 15 training images are dropped. Earlier versions of these notes said 115 classes, which was
wrong for the classifier.)

## Decision rules (fixed before the results)

- Tune on the validation split only. Adopt a recipe change only if it improves validation
  macro-F1 by at least 1 point. Every variant uses the same recipe.
- The main claim is lesion supervision (lsc) against its matched reference `lsc-gap-w0`, which has
  the same architecture with the lesion loss switched off.
- Final tables are re-run on the final pipeline (EXIF fix, FastHue, RAM preload). Pilot numbers
  below come from the earlier pipeline and are for planning only.

## 2026-11-27: Experiment A pilot (EfficientNet-B0, whole image, 3 seeds)

- Accuracy 75.30 ± 0.25, macro-F1 70.64 ± 0.74, balanced accuracy 70.80 ± 0.80, ECE 13.4%.
- Temperature scaling (T = 1.80, fitted on val) lowers ECE to 3.0%. Flip TTA gives nothing.
  A 3-seed ensemble reaches 78.0% accuracy and 73.7% macro-F1.
- Errors: 34.0% right host but wrong disease, 19.3% right pathogen but wrong host (cucurbit
  swaps are 12.2% of all errors), 46.7% both wrong. Rare classes are worse (Spearman 0.30).

## 2026-11-28: lesion-supervised classifier pilot (EfficientNet-B0, 3 seeds, 15 runs)

| Variant | Val macro-F1 | Test acc | Test macro-F1 | Bal. acc | ECE | Lesion soft Dice |
|---|---|---|---|---|---|---|
| gap-w0 (reference, no lesion loss) | 64.51 ± 0.78 | 75.26 ± 0.72 | 70.41 ± 0.67 | 70.57 ± 0.68 | 14.0 | 0.26 (untrained head) |
| gap-w1 (lesion loss, plain pooling) | 65.38 ± 0.43 | **76.44 ± 0.56** | **72.15 ± 0.46** | **72.28 ± 1.01** | 12.1 | 0.58 |
| lesion-w0 (lesion pooling, no loss) | 63.79 ± 1.84 | 74.66 ± 0.43 | 69.56 ± 1.28 | 69.79 ± 1.27 | 14.9 | 0.43 |
| lesion-w1 (lesion pooling + loss) | **66.65 ± 2.14** | 75.94 ± 0.50 | 71.30 ± 0.46 | 71.62 ± 0.17 | 14.3 | 0.57 |
| lesion-w1, random masks (control) | 64.25 ± 1.02 | 75.37 ± 0.31 | 71.06 ± 0.45 | 71.18 ± 0.47 | 13.8 | 0.30 |

Paired by seed against gap-w0:

- gap-w1: accuracy +1.19 (per seed +0.00, +1.07, +2.49), macro-F1 +1.74 (+0.60, +1.86, +2.77).
  An image-level paired bootstrap gives a 95% interval of [+0.21, +2.23] points of accuracy,
  but that interval covers only test-set sampling for these three seeds. A paired t-test over
  seeds is not significant with n = 3.
- lesion-w1: macro-F1 +0.89; lesion-w0: −0.85; random-mask control: +0.65.

What this supports:

1. The reference matches the plain whole-image baseline (75.26 vs 75.30 accuracy), so the
   added head and dropout change nothing by themselves.
2. The lesion loss is the active ingredient: it adds about +1.7 macro-F1 with either pooling.
   Lesion-weighted pooling adds nothing (−0.85 F1 with or without the loss).
3. The lesion loss lowers raw calibration error (ECE 14.0 → 12.1 with plain pooling), but after
   temperature scaling both are the same (3.7% vs 3.8%). So this is only a shift in confidence
   scale, not better calibration; do not claim it.
4. The gain is spread over lesion sizes (accuracy: large +1.25, medium +1.35, small +0.71),
   so "lesion supervision helps small lesions most" is not supported.
5. The gain is largest for rare classes. Macro-F1 by training-set size of the class, gap-w1 vs
   gap-w0: 15–29 images 66.7 vs 63.8 (+2.9), 30–59 images 71.6 vs 69.6 (+2.0), 60+ images
   78.6 vs 78.2 (+0.5). This fits the "privileged information helps most when data is scarce"
   hypothesis, but the random-mask control also scores high on the rarest bin (67.2), so it
   needs the plain-pooling control and more seeds before it can be claimed.
6. The gain survives seed ensembling (3-seed ensemble accuracy 79.0 vs 77.4) and the error
   types barely change: plant accuracy 83.6 vs 83.0, pathogen accuracy 81.0 vs 80.4.

What is still open:

- With lesion pooling, random masks recover most of the test gain (71.06 vs 71.30 F1) but not the
  validation gain (64.25 vs 66.65). So the effect may be partly generic regularisation from a
  dense auxiliary loss rather than lesion information. The control was never run with plain
  pooling, the best variant, so `lsc-gap-w1 --mask-source random` goes into the final runs.
- The effect is about two seed standard deviations, so the final runs use 5 seeds for the
  three main arms (reference, lesion loss, random-mask control).

## 2026-11-28: mask-as-input and context experiments (EfficientNet-B0, 3 seeds, pilot pipeline)

Each model is trained and tested on the same kind of input.

| Mode | What the model sees | Test acc | Test macro-F1 | Val macro-F1 |
|---|---|---|---|---|
| A image | whole image | 75.30 ± 0.25 | 70.64 ± 0.74 | 65.54 |
| B gt_mask | image plus the true lesion mask as a 4th channel | 77.08 ± 0.44 | 72.04 ± 0.68 | 65.38 |
| D random_mask | image plus another image's mask | 75.28 ± 0.95 | 70.73 ± 0.68 | 64.18 |
| E lesion_only | lesion pixels only, rest set to zero | 68.94 ± 0.15 | 61.41 ± 0.94 | 59.53 |
| E background_only | everything except the lesion | 65.08 ± 1.73 | 59.71 ± 1.80 | 56.96 |
| lsc gap-w1 (for reference) | whole image; mask used only in training | 76.44 ± 0.56 | 72.15 ± 0.46 | 65.38 |

Accuracy by lesion size (share of image area covered by lesion):

| Mode | small, under 5% (n = 281) | medium, 5–20% (n = 592) | large, over 20% (n = 532) |
|---|---|---|---|
| A image | 70.9 | 78.7 | 73.8 |
| B gt_mask | 74.7 (+3.8) | 80.4 (+1.6) | 74.7 (+0.9) |
| lsc gap-w1 | 72.2 (+1.3) | 79.5 (+0.7) | 75.3 (+1.5) |
| E lesion_only | 57.3 | 71.6 | 72.2 |
| E background_only | 68.5 | 70.6 | 57.2 |

What this supports:

1. Giving the true mask at test time helps (+1.8 accuracy, +1.4 macro-F1), mostly for small
   lesions (+3.8). A random mask channel gives nothing, so the gain comes from the mask content.
2. Lesion supervision during training only (lsc gap-w1) gets a similar overall gain (+1.1
   accuracy, +1.5 macro-F1) without needing a mask at test time, but less of the small-lesion
   gain (+1.3 vs +3.8). Hypothesis: the lesion head works on a 10×10 grid (stride 32 at 320 px),
   too coarse for small lesions. A finer lesion head, or the 384 px recipe arm, would test this.
3. Context carries a lot of class information: with the lesion erased, a model still reaches 65%
   accuracy on 94 classes. Lesion pixels and context cross over with lesion size: for small
   lesions context beats lesion pixels (68.5 vs 57.3), for large lesions the reverse (72.2 vs
   57.2). Neither alone matches the whole image, so a classifier uses both.

Caveats: the E models are trained on masked images, so they measure how much information each
region holds, not how much a normal classifier relies on it; the background-reliance test
measures reliance. Masks may also miss some diseased tissue (halos, tiny spots), so
"background only" may still contain lesion pixels.

## 2026-11-28: DINOv2 ViT-S/14 learning-rate sweep (whole image, seed 0, pilot pipeline)

Head learning rate shown; the backbone gets 0.1× of it. 280 px input, 30 epochs.

| Head LR | Val macro-F1 | Test acc | Test macro-F1 | ECE |
|---|---|---|---|---|
| 1e-3 | 62.42 | 73.24 | 66.93 | 13.7 |
| 5e-4 | 71.07 | 78.65 | 75.56 | 8.2 |
| 2e-4 | **77.64** | **81.49** | **77.66** | **6.7** |

- DINOv2 at 2e-4 beats B0 by 6.2 accuracy points (one seed), with half the calibration error.
  Its largest gain is on small lesions: 79.4 vs 70.9 accuracy (+8.4), against +4.7 for medium and
  +6.7 for large. Its 20×20 patch grid is finer than B0's 10×10 feature map.
- Decision: 2e-4 is the edge of the grid and validation F1 still rises as the LR falls, so the
  final DINOv2 kernel first runs 2e-4 and 1e-4 on the final pipeline. It adopts 1e-4 only if
  validation macro-F1 improves by at least 1 point.
- Decision: DINOv2 uses the default recipe plus the tuned LR, not the B0 recipe flags, because
  those flags were never validated on a ViT. All DINOv2 variants share this recipe.

## 2026-11-28: training-recipe tuning (EfficientNet-B0, whole image, 3 seeds, final pipeline)

One change at a time against the current recipe.

| Config | Val macro-F1 | Test acc | Test macro-F1 | Bal. acc | ECE | Min per run |
|---|---|---|---|---|---|---|
| base (current recipe) | 64.21 ± 1.30 | 75.33 ± 0.58 | 70.37 ± 0.45 | 70.36 ± 0.49 | 13.3 | 20 |
| + label smoothing 0.1 | **67.02 ± 0.30** | **76.99 ± 0.82** | **72.15 ± 1.04** | **71.85 ± 0.87** | 11.8 | 20 |
| + 384 px input | 65.03 ± 1.24 | 76.20 ± 0.97 | 71.57 ± 1.40 | 71.62 ± 1.41 | 12.8 | 27 |
| + logit-adjusted loss | 65.45 ± 1.10 | 74.95 ± 1.00 | 70.32 ± 0.37 | 71.61 ± 0.80 | 13.3 | 20 |
| + strong augmentation | 64.41 ± 1.19 | 75.87 ± 0.19 | 71.52 ± 0.55 | 71.66 ± 0.70 | 11.9 | 38 |

Validation macro-F1, paired by seed against base: label smoothing +2.81 (+1.33, +4.21, +2.89),
logit adjustment +1.25 (+1.07, +1.68, +0.99), 384 px +0.82 (−1.84, +3.16, +1.13), strong
augmentation +0.21 (−2.59, +2.15, +1.06).

Decision: every EfficientNet-B0 variant uses label smoothing 0.1. It is the best configuration on
validation and helps on every seed. Logit adjustment also clears the 1-point bar on its own, but
it was never tested together with label smoothing, so it is not added. These three runs are
Experiment A, seeds 0–2, on the final pipeline.

Observations on the test set (not used for the decision):

1. The base recipe on the final pipeline reproduces the pilot (75.33 vs 75.30 accuracy), so the
   EXIF fix and the faster loader did not change results.
2. Label smoothing: +1.66 accuracy (image-level paired bootstrap 95% interval [+0.52, +2.73]),
   +1.78 macro-F1, 3-seed ensemble 79.00 vs 78.01. The gain is spread over class sizes (macro-F1
   by training count: 15–29 images +1.7, 30–59 +2.1, 60+ +1.5) and over lesion sizes (small +1.0,
   medium +1.3, large +2.5).
3. 384 px helps small lesions most (74.0 vs 72.1 accuracy), which fits the coarse-grid hypothesis,
   but the validation gain is below the bar.
4. Logit adjustment raises balanced accuracy (+1.25), as designed, but not accuracy (−0.38).

Risk for the main claim, written before the final runs: label smoothing and the lesion loss may
both work as regularisers, and the pilot LSC gain (+1.7 macro-F1) is the same size as the label
smoothing gain here. If the LSC gain is only regularisation, it should shrink on the new recipe and
the random-mask control should match it. If it carries lesion information, it should stay above
the label-smoothed reference and above the random-mask control.

## 2026-11-28: final runs, main claim on two backbones (final pipeline)

EfficientNet-B0, label smoothing 0.1, 5 seeds (whole-image seeds 0–2 are the recipe-tuning runs):

| Arm | Val macro-F1 | Test acc | Test macro-F1 | Bal. acc | ECE |
|---|---|---|---|---|---|
| whole image | 67.59 ± 0.88 | 76.80 ± 0.78 | 71.86 ± 1.01 | 71.67 ± 0.89 | 11.3 |
| reference lsc-gap-w0 | 65.78 ± 1.06 | 76.53 ± 0.47 | 72.40 ± 0.60 | 72.04 ± 0.74 | 6.1 |
| lesion loss lsc-gap-w1 | 67.40 ± 0.73 | **77.68 ± 0.45** | **73.79 ± 0.74** | **73.79 ± 0.96** | 9.1 |
| random-mask control | 65.77 ± 1.40 | 76.75 ± 0.41 | 72.53 ± 0.70 | 72.32 ± 0.71 | 7.6 |

Paired by seed against the reference:

- Lesion loss: accuracy +1.15 (+0.71, +2.14, +0.93, +1.21, +0.78; better on 5 of 5 seeds; paired
  t-test p = 0.011), macro-F1 +1.39 (5 of 5, p = 0.030), validation macro-F1 +1.62 (5 of 5,
  p = 0.063). Image-level paired bootstrap of accuracy: 95% interval [+0.33, +1.98].
- Random-mask control: accuracy +0.23 (p = 0.23), macro-F1 +0.13 (p = 0.68), validation −0.02.
  The gain needs the true lesion locations; a dense auxiliary loss on wrong masks gives nothing.
- The pre-registered risk did not happen: on top of label smoothing the gain (+1.15) is the same
  size as in the pilot (+1.19).
- By lesion size (accuracy): small 73.5 vs 72.2, medium 80.5 vs 79.9, large 76.7 vs 75.0.
- By class training count (macro-F1): 15–29 images 68.6 vs 67.0, 30–59 73.6 vs 71.6, 60+ 78.7 vs
  78.4. The gain is again concentrated in the rarer classes; the random control does not show it
  (67.5, 71.2, 78.8).
- 5-seed ensembles: 80.21 accuracy / 76.34 macro-F1 vs 79.07 / 75.42.
- Calibration: the lesion loss now has higher raw ECE than the reference (9.1 vs 6.1), the
  opposite of the pilot. No calibration claim either way.

DINOv2 ViT-S/14, default recipe, head LR 2e-4 (1e-4 reached validation macro-F1 77.42 vs 76.96,
under the 1-point bar, so 2e-4 was kept), 3 seeds:

| Arm | Val macro-F1 | Test acc | Test macro-F1 | Bal. acc | ECE |
|---|---|---|---|---|---|
| whole image | 76.12 ± 0.78 | **82.37 ± 0.67** | **78.80 ± 0.68** | 78.98 ± 0.67 | 5.9 |
| reference lsc-gap-w0 | 75.77 ± 0.81 | 81.73 ± 0.11 | 78.26 ± 0.20 | 78.53 ± 0.32 | 6.3 |
| lesion loss lsc-gap-w1 | 75.39 ± 1.33 | 81.19 ± 0.36 | 77.92 ± 0.81 | 78.17 ± 0.75 | 6.8 |
| random-mask control | 75.55 ± 1.85 | 81.42 ± 0.07 | 78.17 ± 0.34 | 78.41 ± 0.29 | 6.8 |

- Lesion loss against the reference: accuracy −0.55 (−1.00, −0.57, −0.07; better on 0 of 3 seeds;
  p = 0.18), macro-F1 −0.35, validation macro-F1 −0.38; bootstrap 95% interval [−1.40, +0.31].
  The lesion loss does not help DINOv2.
- It is not that DINOv2 fails to learn the lesion maps: its lesion head reaches test soft Dice
  0.649, higher than B0's 0.585 (random masks: 0.29 for both).
- The best model is DINOv2 on the whole image: 82.37% accuracy, 78.80 macro-F1 (3-seed ensemble
  83.42 / 80.03). Against B0 it gains most on small lesions (80.5 vs 72.9 accuracy).

Post-hoc checks (in-kernel analysis, temperature fitted on validation):

- After temperature scaling all arms are equally calibrated: B0 ECE 3.3–4.0, DINOv2 1.9–2.2. The
  raw ECE differences above are only confidence scale.
- Flip test-time augmentation changes accuracy by −0.2 to +0.5; not used.
- Host (plant) accuracy: B0 lesion loss 84.8 vs reference 84.2; DINOv2 87.7–88.9 for all arms.
  About a fifth of B0 errors and a quarter of DINOv2 errors have the right pathogen on the wrong
  host (cucurbit powdery mildews and similar).

What this supports: lesion supervision during training helps a CNN by a small, consistent,
location-specific amount, but it does not transfer to a strong self-supervised ViT. Two hypotheses
for the difference, being tested:

- H1 (redundancy): DINOv2 features already encode lesion location without lesion training, so the
  loss has nothing to add. Test: linear lesion probes on frozen features (pretrained, reference,
  lesion-trained), and the true mask as input on DINOv2 (if even the oracle does not help, lesion
  location is redundant).
- H2 (pathway): in the ViT the classifier reads the CLS token while the lesion head reads the
  patch tokens, whereas in B0 both read the same feature map. Test: lesion supervision with the
  ViT classifier reading the mean of the patch tokens (`--token-pool avg`).

## 2026-11-28: ensembles of the trained models (no masks at test time)

Probability averaging; the B0 weight in the mixed ensemble is chosen on validation macro-F1.

| Ensemble | Val acc / F1 | Test acc | Test macro-F1 |
|---|---|---|---|
| best single model, DINOv2 ViT-S (3-seed mean) | – | 82.37 | 78.80 |
| DINOv2 whole image × 3 seeds | 81.38 / 77.92 | 83.42 | 80.03 |
| all 12 DINOv2 RGB runs (image, reference, lesion loss, random) | 81.23 / 77.29 | 84.13 | 81.30 |
| all 17 B0 RGB runs | 77.03 / 70.42 | 80.36 | 76.91 |
| 12 DINOv2 + 17 B0 (B0 weight 0.25) | – / 78.13 | **84.56** | **81.66** |

Top-5 accuracy of the last ensemble: 98.0%. Ensembling what exists tops out near 84.6% top-1.

On a 90% top-1 target (user request 2026-11-28): unlikely on this benchmark with honest
evaluation. For context, in-the-wild state of the art is about 80% on PlantWild (89 classes,
3-backbone fusion) and 77% on PlantDoc; papers reporting 95–99% use PlantVillage (lab photos) and
are not comparable. Many remaining errors are near-identical classes (same pathogen on different
cucurbit hosts) and rare classes with 15–30 training images. Honest routes upward: a larger
DINOv2 (ViT-B), higher input resolution for small lesions, and ensembles of those. Off limits,
because they inflate numbers without improving the model: dropping hard classes, merging classes
after seeing results, tuning on test, or leaving near-duplicates in.

## 2026-11-28: published accuracies and routes toward 90%

Published numbers (web search 2026-11-28; mostly self-reported, protocols differ):

- PlantSeg: no classification results published. It is a segmentation benchmark (best mIoU 44.52,
  SegNeXt MSCAN-L). CPG-Net (joint lesion segmentation + classification, PlantSeg v7, official split
  without deduplication, 115 classes) publishes no accuracy. Our 94-class, deduplicated split has
  no direct comparator.
- PlantWild (89 classes, in the wild): 76.18% (MVPDR, original baseline), 80.23% (text prototypes +
  fusion, Frontiers 2026), 81.4–81.7% (fusion of frozen foundation models, MDPI 2026, best reported).
- PlantDoc (27 classes, in the wild): strong single CNNs 65–75%, MVPDR 77.23%.
- Claims above 90% come from easier settings (PlantVillage lab photos ~99%; one crop with 7
  classes, e.g. strawberry CALP-CNN 92.6%) or non-standard splits.

Ours: 82.37% single model (DINOv2 ViT-S, 3 seeds), 84.56% ensemble, already at or above the best
reported in-the-wild numbers (different datasets, so only indicative).

Honest routes upward, with my guess of the gain (to be tested, not facts):

1. Larger backbone, DINOv2 ViT-B (running): +1.5 to +3.
2. Plant-domain pretraining: PlantCLEF2024 DINOv2 ViT-B/14 reg4 fine-tuned on ~1.4M Pl@ntNet
   images of 7,806 species (Zenodo 10848263, CC BY 4.0, 2.3 GB). About a quarter of DINOv2 errors
   are the right pathogen on the wrong host, which plant-identity pretraining targets: +1 to +2.
3. DINOv2 ViT-L (about 4–5 h per run on a T4): +1 to +2 over ViT-B.
4. Higher resolution (392–518 px) for small lesions (running for ViT-S): +0.5 to +1.5.
5. Lesion zoom (lesion-aware, deployable): crop around the segmenter's predicted lesions at high
   resolution and fuse with the full-image prediction. Targets small lesions, where the true mask
   gave +3.9 to +4.7: +0.5 to +1.5.
6. Ensemble of the best models: +1 to +2 over the best single model.

Combined, a realistic outcome is 86–89%; 90% is possible but not likely. Off limits: dropping
hard classes, merging classes after seeing results, tuning on test, using the official split with
near-duplicates, or adding outside data (PlantDoc/PlantWild) without deduplicating against our
test set (10.8% of PlantDoc already overlaps PlantSeg).

## 2026-11-28: accuracy improvement round 1 (DINOv2 screening, seed 0, on Kaggle)

Kaggle GPU quota (from `kaggle quota`, 19:35): 11.87 h used, 18.13 h left, resets
2026-12-05 00:00 UTC (Saturdays, 05:30 IST). My earlier "about 1 hour left" was wrong: the quota
had already reset this morning.

Screening kernel girishcodes/plantseg-dinov2-improve, pushed 19:37. One change per arm against the
ViT-S/280 baseline (seed-0 validation macro-F1 76.96):

- ViT-B/14 at 280 px, head LR 2e-4 and 1e-4 (capacity)
- ViT-S at 392 px (resolution for small lesions)
- ViT-S + label smoothing 0.1
- ViT-S + the segmenter's predicted mask as a 4th channel (deployable two-stage model)

Rule: an arm that gains at least 1 validation macro-F1 point gets 3 seeds; winners are then
combined and ensembled.

Second screening kernel girishcodes/plantseg-pc24 (pushed about 20:05, runs alongside): the
PlantCLEF2024 DINOv2 ViT-B/14 reg4 checkpoint (fine-tuned on ~1.4M Pl@ntNet plant images; Zenodo
10848263, CC BY 4.0, MD5-checked in the kernel) at 280 px, head LR 2e-4 and 1e-4, seed 0. It
compares directly with the plain DINOv2 ViT-B arms (which have no register tokens). New train_cls
option --init-ckpt loads a timm checkpoint safely (weights_only, EMA weights, position embeddings
resized, head skipped). Tested on a synthetic checkpoint: 175 tensors loaded, nothing missing or
unexpected.

21:46: both kernels still QUEUED (about 2 h). No other session of ours is running and the quota is
unchanged (11.87 h used), so this is Kaggle GPU capacity, not our inputs. The CLI knows only one
GPU type (T4 x2; P100 is retired), so there is nothing to switch to. Waiting.

2026-11-29 01:07: the screening kernel started (5.5 h in the queue); PlantCLEF started 01:13.
Only after both had started, the scripts dataset (girishcodes/plantseg-lesion-scripts) got a new
version (ready 01:16) with train_cls.py --layer-decay / --lesion-crop-p / --grad-ckpt (all
default off, tested locally) plus eval_tta.py and eval_res.py, for round 2.

### Round 1 result: PlantCLEF2024 pretraining (kaggle/pc24-output; COMPLETE 02:16, 53 min per run)

The checkpoint loaded cleanly (Zenodo MD5 matched; 175 tensors loaded, head skipped, nothing
missing or unexpected). Seed 0, 280 px, same recipe as the ViT-S baseline:

| Run | val macro-F1 | test acc | test macro-F1 | copy-free acc / F1 | top-5 |
|---|---|---|---|---|---|
| ViT-S/280 baseline (seed 0) | 76.96 | 82.14 | – | 80.00 / – | – |
| PC24 ViT-B/14 reg4, head LR 2e-4 | **79.70** | **86.26** | **83.53** | **84.51** / 81.54 | 98.15 |
| PC24 ViT-B/14 reg4, head LR 1e-4 | 78.24 | 85.77 | 82.44 | 84.00 / 80.33 | 98.65 |

- LR 2e-4 wins on validation (+2.74 over the ViT-S baseline, above the 1-point bar): adopted.
- ONE model now beats the whole earlier 29-model ensemble (85.20 full / 83.32 copy-free).
- It fixes what it was chosen for: wrong-host errors 110 (ViT-S single 155, old ensemble 133); host
  accuracy 92.2%. Small lesions (< 5% of the image) 87.9% vs 78.7% for ViT-S. Same-host errors 83
  (ViT-S 96). The cucurbit confusions remain (zucchini <-> squash powdery mildew 16, cucumber ->
  zucchini bacterial wilt 6): those hosts are probably not separable from a leaf photo.
- Caveat: one seed, and plain DINOv2 ViT-B (same size, no plant pretraining) is still running in
  the screening kernel, so part of the gain may be model size rather than plant pretraining.
- Kaggle quota at 02:25: 14.16 h used, 15.84 h left until 2026-12-05.

### Round 1 result: screening kernel (kaggle/dinov2-improve-output; COMPLETE 02:47)

Seed 0 each, against ViT-S/280 seed 0 (val macro-F1 76.96, test 82.14, copy-free 80.00):

| Arm | val macro-F1 | test acc | copy-free acc | wrong-host / same-host errors | decision |
|---|---|---|---|---|---|
| ViT-B/14 280 px, LR 2e-4 | 79.42 (+2.46) | 85.41 | 83.66 | 124 / 81 | adopt (capacity) |
| ViT-B/14 280 px, LR 1e-4 | 79.03 (+2.07) | 85.34 | 83.57 | 129 / 77 | (LR 2e-4 kept) |
| ViT-S 392 px | 77.57 (+0.61) | 83.42 | 81.19 | 144 / 89 | reject by rule |
| ViT-S + label smoothing 0.1 | 77.48 (+0.52) | 82.21 | 80.17 | – | reject by rule |
| ViT-S + predicted-mask channel | 74.17 (-2.79) | 81.21 | 78.89 | – | reject |

- 392 px raised test accuracy by 1.3 but validation by only 0.6, under the 1-point bar. By the
  pre-registered rule it is not adopted (no 392-px PlantCLEF run).
- The deployable two-stage model (segmenter mask as a 4th channel) is worse, unlike the true mask.
- Capacity explains most of the PlantCLEF gain: ViT-S -> ViT-B gives +3.3 test (seed 0). Plant
  pretraining on top (PC24 vs plain ViT-B, same LR and seed): +0.85 test at LR 2e-4 (McNemar p =
  0.29), +0.43 at 1e-4 (p = 0.66); copy-free +0.85 / +0.43. Not significant on one seed, but it
  lowers wrong-host errors at both LRs (124 -> 110, 129 -> 112) while same-host errors do not move.
- The two pretrainings make different mistakes (about 50 images each way), so they ensemble well.
  Equal weights fixed in advance (no tuning on test), all four ViT-B runs: **87.19 test, 85.70
  copy-free, macro-F1 84.23, top-5 98.58**. PC24 x2 alone 86.19 / 84.34; plain ViT-B x2 85.98 / 84.34.

Validation logits for the two PC24 runs (laptop CPU, res-eval-pc24/, 77 min): testing at 1.15x
(322 px) raises validation macro-F1 by +1.14 but lowers test accuracy by -0.50 (0/2 runs up), so
the FixRes gain seen on ViT-S/B0 is not clear here; round 2 decides it on 8 PC24 runs.

Plain ViT-B validation logits (res-eval-vitb/, laptop CPU, 107 min) pooled with the two PC24 runs
(4 ViT-B/14 runs, scratchpad pool_scale.py):

| Test scale | Val macro-F1 (mean) | Test acc (mean) | Copy-free (mean) | 4x equal-weight ensemble: val F1 / test / copy-free / F1 / top-5 |
|---|---|---|---|---|
| x1 (280 px) | 79.10 | 85.69 | 83.94 | 80.18 / 87.19 / 85.70 / 84.23 / 98.58 |
| x1.15 (322 px) | 80.71 (+1.61, 4/4 up) | 85.50 (-0.20, 2/4 up, p=0.42) | 83.62 (-0.32) | 83.20 / 87.26 / 85.70 / 84.45 / 98.86 |
| x1 + x1.15 | 79.73 (+0.62, 4/4 up) | 85.71 (+0.02) | 83.87 (-0.06) | 81.74 / 86.90 / 85.28 / 83.95 / 98.72 |

Validation consistently prefers 322 px (4/4 runs, ensemble +3.0 val F1), but held-out test does
not move (single runs -0.2, ensemble +0.07, copy-free +0.00). By the rule (choose on validation)
ViT-B keeps x1.15 as the provisional test setting; it is re-decided on the pooled round-2 runs.
Either way it is worth at most a few tenths on test: the gap between validation and test gains is
itself a finding (validation is 666 images, about 7 per class, and macro-F1 there swings with a
handful of images).

Post-hoc logit adjustment (p / prior^tau, train class frequencies; scratchpad logit_adjust.py) is
rejected: the test class distribution follows the training one (count correlation 0.978), pooled
validation F1 does not rise for any tau in 0.25-1 (79.10 -> 78.64-79.05 at x1), and the 4x ensemble
loses test accuracy monotonically (87.19 -> 86.05 at tau 1).

**Final-ensemble rule, declared 2026-11-29 05:10, before the round-2 and ViT-L results are seen:**

- Families: PC24 ViT-B/14, plain DINOv2 ViT-B/14, and DINOv2 ViT-L/14 if its validation macro-F1
  (seed mean) beats plain ViT-B seed 0 (79.42). EfficientNet-B0 and ViT-S are not members.
- Members of a family: every run of a configuration whose validation macro-F1 (seed 0, or the seed
  mean when there are more) is at most 1.0 point below that family's base recipe (PC24: 79.70; plain
  ViT-B: 79.42), plus every train+val refit of such a configuration. Runs are never picked one by one.
- Weights: equal per family, equal per run within a family (the 4x result above is this rule with
  two families). Per-run equal weights over all members are reported as a secondary number.
- Test scale per family: the pooled validation choice (x1 or x1.15; round-2 runs added to the pool).
- The final number is computed once, after all members are trained; full test and copy-free both.

Ensemble weights chosen on validation are unreliable at this size (666 images, ~7 per class):
the validation F1 curve over the mixing weight is flat and noisy (79.2-80.2), and the old 85.20
pipeline's validation score is inflated because its own settings (scale, crop, B0 weight) were
chosen on the same images, so the search wrongly picks the old ensemble alone (test 85.20 vs
86.26 for the two PC24 runs). Rule from now on: the final ensemble is an EQUAL-weight probability
average over members declared in advance (runs that passed the validation rule); only settings
pooled over many runs (test scale, crop) are chosen on validation.

### Round 2 and ViT-L (pushed 2026-11-29 02:44 and 02:54; both started at once)

- girishcodes/plantseg-round2: PC24 seeds 1 and 2; one change each on PC24 seed 0: lesion loss
  (lsc-gap-w1), label smoothing 0.1, layer-wise LR decay 0.85 with backbone x0.3, lesion-centred
  training crops (p 0.5). Then in-kernel eval_res (1, 1.15, 1.3x), eval_tta and the copy-free report
  for all PC24 runs (round 1 attached as a kernel source). About 3.8 quota hours.
- girishcodes/plantseg-vitl: DINOv2 ViT-L/14 at 224 px with gradient checkpointing, seeds 0 and 1,
  same recipe; tested at 1, 1.15, 1.3x (FixRes) in-kernel. About 3 quota hours.
- All four options and the eval scripts were smoke-tested on CPU with the reg4 ViT-B and ViT-L
  architectures before the push.

### Round 2 result (kaggle/round2-output; COMPLETE by 06:50, 53-57 min per run)

| PC24 ViT-B run | val macro-F1 | test acc | copy-free acc | decision |
|---|---|---|---|---|
| base, seed 0 (round 1) | 79.70 | 86.26 | 84.51 | – |
| base, seed 1 | 78.92 | 86.12 | 84.26 | – |
| base, seed 2 | 82.45 | 86.76 | 85.28 | – |
| base, 3-seed mean / ensemble | 80.36 / – | 86.38 / 87.33 | 84.68 / 85.70 | – |
| + lesion loss (lsc-gap-w1, seed 0) | 78.43 (-1.27) | 85.55 | 84.09 | reject; not a member (> 1 pt below) |
| + label smoothing 0.1 | 79.46 (-0.24) | 85.62 | 84.09 | reject; member |
| + layer-wise LR decay 0.85, backbone x0.3 | 79.44 (-0.26) | 86.33 | 84.60 | reject; member |
| + lesion-centred training crops p 0.5 | 79.43 (-0.27) | 85.98 | 84.34 | reject; member |

- Seed noise on validation is large: the same recipe gives 78.92-82.45 (range 3.5 points), while
  test accuracy stays within 86.12-86.76. One-seed screening with a 1-point bar on validation is
  therefore a weak instrument; none of the four changes comes close anyway.
- **Lesion loss on the strongest backbone: no gain** (val -1.27, test -0.71, copy-free -0.42 vs seed
  0; -0.83 / -0.59 vs the 3-seed mean; one seed). Its lesion head does learn the maps (soft Dice 0.65
  val / 0.67 test). With ViT-S (-0.37, n.s.) this makes the pattern clear: lesion supervision helps
  the ImageNet CNN (B0 +1.36 copy-free, 5/5 seeds) but not DINOv2/PlantCLEF ViTs.
- Test scale, pooled over all 8 PC24 runs: x1.15 val +1.10, test -0.06 (4/8 up, p = 0.69),
  ensemble +0.21. Adopted for PC24 by the validation rule; worth nothing measurable on test.
- Test-time views over the 8 runs: mirror val -0.50 (test +0.44); zoom crops val +0.50 to +0.75,
  test +0.06 to +0.11 vs full + mirror; predicted-lesion, oracle-lesion, centre and random crops are
  all the same within noise. Not adopted (below the 1-point bar); again no lesion-specific effect.

### ViT-L result (kaggle/vitl-output; COMPLETE before 06:26; 125 and 143 min per run)

| DINOv2 ViT-L/14, 224 px | val macro-F1 | test acc | copy-free acc |
|---|---|---|---|
| seed 0 | 81.48 | 85.05 | 83.40 |
| seed 1 | 82.29 | 86.41 | 84.68 |
| mean / 2-run ensemble | **81.89** / – | 85.73 / 86.90 | 84.04 / 85.45 |

- Joins the final ensemble by the declared rule (seed mean 81.89 > plain ViT-B 79.42). Its
  validation lead (+2.5) does not show on test (85.73 vs ViT-B 85.4-86.4): the same
  validation/test gap again.
- Test scale: eval_res.py prints the best NON-x1 option (x1 + x1.3), but that is -0.06 val F1 below
  x1, so by the validation rule ViT-L is tested at x1 (224 px). (eval_res picks the best option
  other than x1 and only reports the change; the adopt/keep decision is read from its delta.)

### Interim ensemble under the declared rule (train-only members, before the refits)

PC24 x6 (base s0-s2, LS, LLRD, lesion crop) at 1.15x; plain ViT-B x2 at 1.15x; ViT-L x2 at 1x;
equal weight per family (scripts/final_ensemble.py):

| | test acc | macro-F1 | top-5 | copy-free acc | copy-free F1 |
|---|---|---|---|---|---|
| PC24 family (6) | 87.05 | 84.12 | 98.65 | 85.36 | 82.05 |
| plain ViT-B family (2) | 86.48 | 83.47 | 98.58 | 84.94 | 82.00 |
| ViT-L family (2) | 86.90 | 84.25 | 98.15 | 85.45 | 82.74 |
| **3 families, equal weight (10 runs)** | **87.76** | **85.34** | 98.79 | **86.38** | **83.98** |
| secondary: equal weight per run | 87.62 | 84.78 | 98.86 | 86.13 | 83.18 |

Up from 87.19 / 85.70 (4x ViT-B). Kaggle quota at 06:26: 21.02 h used, 8.98 h left. The user
asked to stop everything at about 05:40 (laptop queue killed during job 24, no-lesion-loss seed 2;
job 23 had finished; job 24 remains in gpu-queue/), let the two Kaggle runs finish, and approved the final round in the evening.

### Final round (pushed 2026-11-29 20:27, after the user's go-ahead)

Train+val refits (`--trainval`, last epoch kept) without the 80 same-photo/two-label images
(`--drop-stems train_conflicts.csv`), scripts dataset version of 05:16 (verified: train_cls.py
44,290 bytes, train_conflicts.csv present):

- girishcodes/plantseg-final-pc24: PC24 ViT-B base recipe, seeds 0-3; eval_res at 1x and 1.15x;
  started at once. About 2.6 quota hours.
- girishcodes/plantseg-final-mix: plain DINOv2 ViT-B seeds 0-1, then DINOv2 ViT-L/224 seeds 0-1;
  eval_res at 1x and 1.15x; queued at push. About 4 quota hours.

When both are in, the final number is computed once with scripts/final_ensemble.py: the 10
train-only members above plus these 8 refits, equal weight per family, PC24 and plain ViT-B at
1.15x, ViT-L at 1x.

## 2026-11-28: test-time views and lesion zoom (no training; laptop GPU, scripts/eval_tta.py)

Mirror TTA, already measured by analyze_runs.py, does not help: validation macro-F1 -0.13 (DINOv2,
13 runs) and -0.53 (B0, 17 runs); test accuracy +0.19 and +0.18. So generic flips are out.

Lesion zoom as a test-time view, using the existing checkpoints. Per image: crop of area fraction
a (0.5 or 0.25, the image's aspect ratio) centred on the bounding box of the segmenter's predicted
lesion (probability >= 0.5), grown to contain the box, resized with the run's test transform;
plus its mirror. Combined with the full view by probability averaging, weight lam 0.25 or 0.5.
Controls with the same tuning freedom: a centre crop and a fixed random crop of the same area
(does zoom alone explain a gain?), and the true-lesion box (oracle ceiling). For each crop kind,
a and lam are chosen on validation macro-F1 pooled over the runs of a backbone; test is reported
with per-run paired deltas. Check: the evaluator's full view reproduces the saved logits (argmax
agreement 100%, max logit difference 0.008 for DINOv2 and 0.02 for B0, CPU vs Kaggle GPU).
Runs as laptop job gpu-queue/13b-tta-eval.sh, before the remaining mask-budget jobs.

Results (22:47; tta-eval/; single-run means; "ens" = probability average over the runs; test
accuracy change vs full + mirror, paired over runs, for each crop kind's validation-chosen a, lam):

| Crop kind (val-chosen a, lam) | DINOv2 x12: single | DINOv2 ens | B0 x17: single | B0 ens |
|---|---|---|---|---|
| none (full + mirror) | 81.89 | 84.13 | 77.12 | 80.43 |
| predicted lesion (0.25, 0.5) | +0.50 (9/12 up, p=0.003) | 85.12 | +1.88 (17/17, p<1e-9) | 82.42 |
| centre crop, control | +0.47 (10/12, p=0.002) | 84.77 | +1.72 (17/17) | 82.21 |
| random crop, control | +0.23 (9/12, p=0.01) | 84.56 | +1.48 (17/17) | 81.07 |
| true lesion, oracle | +0.94 (12/12, p<1e-5) | 85.05 | +1.70 (17/17) | 81.99 |

Lesion-specific part, predicted-lesion minus centre crop at the SAME (a, lam), paired over runs:
DINOv2 +0.15 (a 0.25, lam 0.5; 8/12 up, p=0.19), B0 -0.26 (5/17 up, p=0.17); other (a, lam) give
-0.5 to +0.16. By true lesion size (test: 281 small < 5%, 592 medium, 532 large) the signs are
mixed (B0 small +0.80, p=0.009; DINOv2 small -0.21, n.s.). An earlier remark that the lesion crop
helps small lesions far more than the centre crop compared configurations with different lam and
does not hold at matched settings.

Reading: zooming in at test time helps (+0.5 DINOv2, +1.9 B0 per model) but WHERE to zoom hardly
matters. PlantSeg photos are mostly centred on the diseased leaf, and the predicted lesion box
covers a median 62% of the image, so a centre crop already shows the lesions. The likely cause is a
train/test scale mismatch: RandomResizedCrop(0.5-1) makes objects bigger in training than in the
squashed whole test image (the FixRes effect). Test-resolution check (scripts/eval_res.py,
laptop job 13c) tests that directly. So lesion localisation at test time is not a lesion-aware
contribution, while multi-crop testing is a cheap, generic gain.
Best validation-chosen pipeline so far: DINOv2 x12 + B0 x17, both with the predicted-lesion crop,
B0 weight 0.10 (val F1 80.25): test 84.98 acc, 81.55 macro-F1, top-5 98.22 (was 84.56 / 81.66
without crops; 84.70 with mirror only).

Test-resolution check (23:06, res-eval/; whole image at 1, 1.15, 1.3, 1.45 x the training size;
ViT position embeddings resampled from the trained grid each time; scale chosen on validation):

| Backbone | chosen scale | single run, test acc | ensemble test acc |
|---|---|---|---|
| DINOv2 ViT-S (12 runs) | 1.15 (322 px) | 81.68 -> 82.18 (+0.50, 11/12 up, p=0.003) | 84.13 -> 84.63 |
| EfficientNet-B0 (17 runs) | 1.3 (416 px) | 76.94 -> 78.55 (+1.62, 17/17 up, p=4e-9) | 80.36 -> 81.71 |

This confirms the train/test scale mismatch (FixRes): the gains match the centre-crop gains. Both
together (scale chosen first, then crop kind, a and lam chosen on validation; scripts in the
session scratchpad, tta_combo.py): DINOv2 single 82.40–82.56 (+0.7 to +0.9, 12/12 up), B0 single
79.09–79.23 (+2.2 to +2.3, 17/17 up). Mixture DINOv2 x12 + B0 x17 with resolution + predicted-lesion
crop, B0 weight 0.20 chosen on val (val F1 80.22): **test 85.20 acc, 81.70 macro-F1, top-5 98.29**
(resolution only: 85.12; resolution + centre crop: 85.05). Gain from test-time fixes over the old
84.56: +0.6. From now on every evaluation uses the higher test resolution; new runs get the same
check before ensembling.

## 2026-11-28: DINOv2 with the true lesion mask as input (Experiment B on DINOv2)

Same DINOv2 recipe; the mask enters through a separate zero-initialised patch-embedding conv
trained at the head LR (--mask-stem split). 3 seeds, Kaggle T4 (46 min session).

| DINOv2 ViT-S | Val macro-F1 | Test acc | Test macro-F1 | Acc small / medium / large |
|---|---|---|---|---|
| whole image | 76.12 | 82.37 ± 0.67 | 78.80 ± 0.68 | 80.5 / 84.7 / 80.7 |
| + true mask as 4th channel | 77.02 | **83.61 ± 0.90** | **79.46 ± 0.86** | **84.5** / 85.7 / 80.8 |
| lesion loss (for reference) | 75.39 | 81.19 ± 0.36 | 77.92 ± 0.81 | 79.4 / 83.7 / 79.4 |

- Paired by seed: test accuracy +1.23 (+1.35, +0.93, +1.42; p = 0.016), image bootstrap
  [−0.09, +2.56], macro-F1 +0.66 (n.s.), validation macro-F1 +0.91 (+0.83, −0.30, +2.19).
- The validation gain is just under the pre-set 1-point bar, so the kernel did not run step 2
  (random-mask control, token-pooling pathway test). Borderline; report it as such.
- The gain sits in small lesions (+3.9; medium +1.0, large +0.1), the same pattern as B0 (+4.7).

Updated reading of the DINOv2 result: an exact mask at test time still helps DINOv2 a little,
mainly by locating small lesions, which the image alone does not give it. Training-only lesion
supervision cannot supply that at test time, and DINOv2's features already hold most of what the
lesion loss teaches (probes: 87% of the lesion-trained level without it). So the lesion loss
helps B0, whose features lack the lesion map, and not DINOv2, whose features already have most
of it. The remaining gap (the small-lesion gain of an oracle mask) needs mask information at
test time, for example from a segmenter (Experiment C on B0 kept about two thirds of the oracle
gain on test).

## 2026-11-28: linear lesion probes on frozen features (tests H1; laptop GPU, scripts/probe_lesion.py)

A fresh 1×1 lesion head is trained on frozen, channel-standardised features of the training
images with the lsc lesion loss (120 epochs, AdamW 3e-3, epoch chosen on validation soft Dice).
Test soft Dice; mean ± std over seeds 0–2 where there are three runs. Over the last 20 epochs every
probe's validation score still rose by at most 0.005, far below the gaps between conditions.

| Features from | EfficientNet-B0 (10×10 grid) | DINOv2 ViT-S (20×20 grid) |
|---|---|---|
| pretrained backbone, no fine-tuning | 0.445 | 0.532 |
| reference lsc-gap-w0 (classification training only) | 0.451 ± 0.002 | 0.557 ± 0.001 |
| lesion loss lsc-gap-w1 | 0.583 ± 0.002 | 0.640 ± 0.001 |
| lesion loss with random masks (seed 0) | 0.458 | 0.564 |
| reference / lesion loss on a common 40×40 grid | 0.428 / 0.549 | 0.547 / 0.628 |

What this shows:

1. Classification training alone adds almost no lesion information (pretrained → reference: B0
   +0.006, DINOv2 +0.025), and supervision with random masks adds none (+0.007 for both).
2. The lesion loss adds lesion information to both backbones: B0 +0.132, DINOv2 +0.083.
3. DINOv2 starts much higher. Its reference features already reach 87% of its lesion-trained
   level (0.557 / 0.640), against 77% for B0 (0.451 / 0.583). On a common grid, the DINOv2
   reference (0.547) matches the lesion-trained B0 (0.549), helped partly by its finer grid.
4. So H1 holds in a weaker form. The lesion loss does change DINOv2's features, but DINOv2 already
   has, without lesion training, about the lesion information that B0 only gets from the loss,
   and adding more gives no classification gain. Lesion supervision pays off when the backbone
   lacks lesion localisation. The DINOv2 true-mask-as-input test will show whether any extra
   lesion information can help DINOv2.

Caveats: a linear probe measures only linearly decodable information, and soft Dice depends on
the grid, so only within-backbone comparisons are clean.

## 2026-11-28: background-reliance test (pilot EfficientNet-B0 checkpoints, 3 seeds)

After Xiao et al. (ICLR 2021). Variants: only the lesion (rest grey), no lesion, the lesion pasted
onto the background of another image of the same class (mixed-same) or of a random other class
(mixed-rand). bg_gap = mixed-same − mixed-rand accuracy.

| Model | Original | Only lesion | No lesion | Mixed-same | Mixed-rand | bg_gap |
|---|---|---|---|---|---|---|
| whole image | 75.5 | 37.3 ± 8.3 | 36.3 | 63.2 | 39.0 | 24.2 |
| reference lsc-gap-w0 | 75.2 | 38.4 ± 12.5 | 34.5 | 63.8 | 39.2 | 24.7 |
| lesion loss lsc-gap-w1 | 76.4 | 42.1 ± 5.1 | 34.9 | 64.2 | 36.3 | 27.9 |
| lesion pooling + loss | 75.9 | 41.7 | 33.6 | 63.8 | 40.0 | 23.8 |

- The lesion loss does not make the classifier rely less on the non-lesion part of the image:
  bg_gap rises slightly (27.9 vs 24.7) and mixed-rand accuracy falls (36.3 vs 39.2). So the B0
  gain is not explained by "looking only at the lesion".
- The non-lesion part holds the host leaf, which identifies the plant, so using it is correct for
  this task; bg_gap here is not a measure of spurious shortcuts.
- Only-lesion accuracy varies a lot between seeds (std 5–12 points), so the +3.7 for the lesion
  loss is not reliable.
- bg_gap is largest for small lesions (42–47 points) and smallest for large ones (10–12).
- Caveat: pilot checkpoints (no label smoothing, old pipeline). Re-run on the final checkpoints
  and on DINOv2 below.

Final checkpoints (laptop GPU, same partners and composites, seed 0):

| Model | Original | Only lesion | No lesion | Mixed-same | Mixed-rand | bg_gap | Background wins |
|---|---|---|---|---|---|---|---|
| B0 whole image (5 seeds) | 76.9 | 42.7 ± 7.5 | 37.2 | 65.0 | 42.3 | 22.7 ± 0.6 | 10.3 |
| B0 reference | 76.5 | 39.1 ± 10.3 | 35.5 | 64.9 | 42.2 | 22.6 ± 0.9 | 9.2 |
| B0 lesion loss | 77.4 | 43.8 ± 3.5 | 36.9 | 65.6 | 40.5 | 25.1 ± 0.8 | 10.3 |
| B0 random-mask control | 76.6 | 46.1 ± 7.1 | 36.6 | 65.3 | 41.6 | 23.7 ± 0.7 | 10.1 |
| DINOv2 whole image (3 seeds) | 82.3 | 52.4 ± 1.3 | 40.9 | 70.7 | 40.6 | 30.1 ± 1.2 | 9.9 |
| DINOv2 reference | 81.8 | 53.0 ± 1.1 | 39.8 | 68.5 | 38.9 | 29.6 ± 1.0 | 9.5 |
| DINOv2 lesion loss | 81.1 | 54.2 ± 1.5 | 39.1 | 68.4 | 42.7 | 25.7 ± 1.1 | 7.0 |
| DINOv2 random-mask control | 81.4 | 52.5 ± 1.7 | 40.5 | 68.8 | 39.8 | 29.0 ± 2.2 | 9.0 |

Paired by seed, lesion loss against the reference:

- B0: bg_gap +2.52 (p = 0.017), mixed-rand accuracy −1.78 (all 5 seeds lower, p = 0.001). The
  random-mask control moves the same way but less (bg_gap +1.11, p = 0.020). On B0 the lesion
  loss makes the classifier slightly MORE sensitive to the non-lesion context, as in the pilot.
- DINOv2: bg_gap −3.87 (all 3 seeds, p = 0.031), mixed-rand accuracy +3.75 (p = 0.039), and the
  background image's class wins less often (7.0% vs 9.5%). The random-mask control changes
  nothing (bg_gap −0.55, p = 0.63). On DINOv2 the lesion loss makes the classifier rely LESS on
  context and more on the lesion, even though its clean accuracy does not rise.
- So the lesion loss acts differently on the two backbones: B0 gains accuracy but leans more on
  context; DINOv2 gains no accuracy but becomes more robust to a swapped background. A
  dataset-shift test (PlantDoc: other photographers, backgrounds and lighting) decides whether
  that robustness matters in practice.
- Only-lesion accuracy is unstable on B0 (std 3.5–10 points across seeds) but stable on DINOv2.

## 2026-11-28: all EfficientNet-B0 experiments on the final recipe (label smoothing 0.1)

The final table for the paper. Experiment C uses the segmenter's out-of-fold maps for training
images and full-model maps for val/test.

| Arm | Seeds | Val macro-F1 | Test acc | Test macro-F1 | Acc small / medium / large |
|---|---|---|---|---|---|
| A whole image | 5 | 67.59 | 76.80 ± 0.78 | 71.86 ± 1.01 | 72.9 / 79.8 / 75.5 |
| B true mask as 4th channel (oracle) | 3 | **69.84** | **78.98 ± 1.03** | 73.54 ± 1.69 | **77.8** / 81.4 / 76.9 |
| C predicted mask, binary | 3 | 66.64 | 78.24 ± 0.22 | **74.01 ± 0.83** | 75.8 / 80.9 / 76.6 |
| C predicted mask, soft | 3 | 67.05 | 77.67 ± 0.30 | 73.50 ± 0.78 | 74.3 / 81.6 / 75.1 |
| D random mask as 4th channel | 3 | 68.17 | 76.94 ± 0.26 | 72.56 ± 0.46 | 72.0 / 80.6 / 75.4 |
| E lesion pixels only | 3 | 60.26 | 69.99 ± 0.55 | 62.37 ± 0.62 | 58.2 / 72.2 / 73.7 |
| E lesion erased | 3 | 58.32 | 68.94 ± 0.23 | 63.57 ± 0.09 | 71.8 / 73.8 / 62.0 |
| lsc reference (no lesion loss) | 5 | 65.78 | 76.53 ± 0.47 | 72.40 ± 0.60 | 72.2 / 79.9 / 75.0 |
| lsc lesion loss | 5 | 67.40 | 77.68 ± 0.45 | 73.79 ± 0.74 | 73.5 / 80.5 / 76.7 |
| lsc lesion loss, random masks | 5 | 65.77 | 76.75 ± 0.41 | 72.53 ± 0.70 | 73.0 / 80.1 / 75.0 |
| lsc lesion pooling + loss | 3 | 66.32 | 76.82 ± 1.81 | 72.58 ± 1.82 | 73.8 / 79.2 / 75.8 |

Paired by seed (seeds 0–2 unless stated; image-level bootstrap 95% interval of accuracy):

- B oracle mask vs whole image: accuracy +1.99 (+3.35, +1.85, +0.78; p = 0.12), bootstrap
  [+0.97, +3.11], validation macro-F1 +2.81 on every seed (p < 0.001), small lesions +4.7.
  Against the random-mask channel: +2.04, bootstrap [+0.97, +3.16], small lesions +5.8.
- C binary predicted mask vs whole image: +1.26 (p = 0.11), bootstrap [+0.31, +2.23], but
  validation −0.38. Against the random-mask channel: +1.30 (all 3 seeds, p = 0.023), small lesions
  +3.8. Predicted masks (Dice 0.72) keep about two thirds of the oracle's test gain; the
  validation split does not confirm it, so report it as a test-set observation. Soft maps are
  weaker (+0.69, n.s.).
- D random mask channel vs whole image: −0.05 (p = 0.95). The mask channel only helps when its
  content is right.
- E: removing either the context (−7.0) or the lesion (−8.0) costs 7–8 points, with the same
  crossover by lesion size as in the pilot (small lesions: lesion only 58.2 vs lesion erased 71.8;
  large lesions: 73.7 vs 62.0).
- lsc lesion loss vs its reference (5 seeds): +1.15 (p = 0.011), bootstrap [+0.33, +1.98]; vs
  whole image +0.88 accuracy (p = 0.071) and +1.93 macro-F1 (p = 0.021). It gets about half of
  the oracle's gain without any mask at test time, but little of its small-lesion gain (+1.3 vs
  +4.7). Lesion-weighted pooling again adds nothing (+0.19, n.s.).

## 2026-11-28: cross-dataset test on PlantDoc (laptop GPU, scripts/eval_plantdoc.py)

PlantDoc (Singh et al., CODS-COMAD 2020; GitHub pratikkayal/PlantDoc-Dataset, CC BY 4.0) has
in-the-wild photos from other sources. 17 of its disease classes match PlantSeg classes
(scripts/plantdoc_map.json; healthy leaves and the spider-mite class are left out). Assumed
mappings: "Corn leaf blight" = northern leaf blight, "Bell_pepper leaf spot" = bacterial spot.
No model saw PlantDoc in training; both PlantDoc splits are used.

- Leakage: 187 of the 1,726 PlantDoc images (10.8%) are near-duplicates of PlantSeg images
  (dHash Hamming ≤ 6 and thumbnail correlation ≥ 0.90, tried over 4 rotations × mirror). They are
  dropped, leaving 1,539 images. Without this check a "cross-dataset" test would partly re-test
  PlantSeg images. Worth reporting.
- "Restricted" = prediction limited to the 17 shared classes; "open" = over all 94 classes.

| Model | B0 restricted acc (5 seeds) | B0 open acc | DINOv2 restricted acc (3 seeds) | DINOv2 open acc |
|---|---|---|---|---|
| whole image | 61.96 ± 1.41 | 51.11 | **68.96 ± 0.33** | 58.31 |
| reference lsc-gap-w0 | 63.77 ± 0.47 | 52.32 | 68.79 ± 0.64 | 58.13 |
| lesion loss lsc-gap-w1 | **64.17 ± 0.72** | 52.93 | 68.79 ± 0.27 | 57.48 |
| random-mask control | 62.44 ± 0.48 | 51.53 | 68.72 ± 0.42 | 57.12 |

Paired by seed against the reference (restricted accuracy):

- B0 lesion loss +0.40 (+0.6, +1.5, +1.0, −0.8, −0.3; p = 0.40; image bootstrap [−0.51, +1.30]).
  The in-distribution gain (+1.15) does not clearly carry over to the new dataset.
- B0 random-mask control −1.33 (p = 0.016; bootstrap [−2.20, −0.44]): supervision with wrong masks
  hurts under dataset shift, so true masks are 1.7 points better than random ones here.
- B0 whole image is 1.8 below the reference (p = 0.048): the dropout head helps under shift.
- DINOv2 lesion loss +0.00 (bootstrap [−0.82, +0.82]). Its lower context reliance in the
  background test does not turn into a PlantDoc gain.
- DINOv2 beats B0 by about 5–7 points on PlantDoc, more than its in-distribution lead.

What this supports: training-only lesion supervision does not improve cross-dataset
generalisation on either backbone. The B0 gain is real in-distribution but small and not robust
to dataset shift; for DINOv2 there is no gain anywhere except lower background reliance on
synthetic composites.

## 2026-11-28: lesion segmenter for Experiment C (DeepLabV3+ ResNet-50, 384 px, binary lesion mask)

Five group-aware out-of-fold runs give a map for every training image from a model that never saw
that image's mask; the full model gives the val and test maps.

| Maps for | Images | Dice, mean per image | IoU, mean per image | Dice, pooled pixels | IoU, pooled pixels |
|---|---|---|---|---|---|
| test (full model) | 1,561 | 0.718 | 0.602 | 0.791 | 0.655 |
| val (full model) | 701 | 0.694 | 0.575 | 0.769 | 0.625 |
| train (out-of-fold, 5 folds) | 5,255 | 0.711 (folds 0.705–0.715) | 0.590–0.602 | 0.779–0.792 | 0.638–0.655 |

- Test Dice by lesion size: small (under 5%) 0.55, medium 0.71, large 0.82. Small lesions are the
  hardest to segment, the same group where the true mask helps the classifier most.
- Train and test maps are of the same quality (0.71 vs 0.72), so a classifier trained on the
  out-of-fold maps should not learn to over-trust them.
- These are binary lesion scores; they are not comparable to PlantSeg's multi-class mIoU.

## 2026-11-29: error analysis of the best ensemble (85.20%; what blocks 90%?)

Rebuilt the 85.20 mixture exactly (DINOv2 x12 at 322 px + predicted-lesion crop a 0.25 / lam 0.5;
B0 x17 at 416 px + crop a 0.5 / lam 0.5; B0 weight 0.20, all chosen on validation). Scratchpad
script error_analysis.py; test errors listed in the session scratchpad (errs/test_errors.csv).

- 208 test errors (14.80%). **64% of errors (133) name the wrong host plant**; 36% (75) the right
  plant but the wrong disease. Plant-level accuracy is only 90.96% (33 plants).
- 59 of the 133 wrong-plant errors keep the disease name (same pathogen, wrong host). The largest
  block is cucurbits: squash <-> zucchini powdery mildew 15 errors, cucumber -> squash powdery
  mildew 4, cucumber -> zucchini bacterial wilt 5. Others: ginger -> rice sheath blight 4, bean ->
  soybean mosaic 3, potato -> tomato early blight, cabbage -> broccoli. Zucchini is a summer squash
  (Cucurbita pepo), so some of these hosts are not separable from a leaf photo at all.
- Within-plant confusions: wheat black chaff -> septoria 5, corn gray leaf spot -> northern leaf
  blight 4, tomato septoria -> bacterial spot 4, soybean bacterial blight -> brown spot 3.
- Confidence: 53.6% of test images get ensemble confidence >= 0.9 and are 97.6% correct; 88.4% get
  >= 0.5 and are 90.4% correct. Top-2 93.95%, top-3 96.44%, top-5 98.29%.
- Per class: 26 classes with < 30 training images average 74.3% accuracy, 39 classes with 30-59
  average 81.6%, 29 classes with >= 60 average 88.3% (correlation with log train size 0.26). More
  training data per class helps; this argues for a final train+val refit.
- Crop-conditioned diagnosis (the user names the crop, as in Plantix-style apps; argmax within
  that crop's diseases, same models, no retraining): 92.88% on all test images, 92.49% on the
  1,331 images whose crop has >= 2 disease classes (74 images belong to 6 single-disease crops and
  are trivially right under this protocol). This is a different, easier task and must be reported
  as a separate protocol, never as the 94-class accuracy.
- Visual check of the 24 most confident errors (my judgement, not an expert's): clear label or
  data errors in 3: broccoli_downy_mildew_40 (a lobed vine-like leaf, predicted grape),
  ginger_sheath_blight_11 (a grass/rice clump, predicted rice), and tomato_bacterial_leaf_spot_google_0319,
  which is the SAME photo as soybean_bacterial_blight_Bing_0121 (a soybean leaflet held in a hand)
  under two labels; dHash missed this pair. Possibly wrong (not sure): 6 more (tomato leaf mold that
  looks like late blight, potato early blight on tomato-like leaves, apple rust fruit with scab-like
  spots, wheat leaf rust with striped pustules, wheat leaf rust on garlic-like leaves, apple black
  rot on a fruit that may be a tomato). The rest are genuinely ambiguous hosts or diseases.

What this means for 90% (full test numbers): we need 140 errors or fewer instead of 208. Wrong-host
errors are the biggest lever (133). Plant-identity pretraining (PlantCLEF2024 ViT-B, running)
targets exactly these; halving them alone would give about 90%. A plain DINOv2 ViT-B is expected to
help both error types somewhat. Part of the remaining errors are not fixable (label errors, squash
vs zucchini), so the practical ceiling for the 94-class task is below 100% by a few points.
(See the next section: on the copy-free subset the starting point is 83.32%, not 85.20%.)

## 2026-11-29: second near-duplicate audit (embedding retrieval + SIFT/RANSAC); copy-free test subset

Trigger: two of the most confident test errors were the same photo under two labels, which the
dHash audit (make_splits.py: dHash Hamming <= 6 and thumbnail correlation >= 0.90) had missed.
dHash cannot see crops, changed aspect ratios, text overlays, slides/collages or mirrored copies.

Method (scratchpad scripts embed_dups.py, verify_copies.py / verify_copies2.py):

1. Retrieval: generic (not fine-tuned) DINOv2 ViT-S/14 CLS embedding of every image (short side 224,
   centre crop). For each of the 1,405 test images of the 94-class set: its 8 nearest train/val
   images (the 94-class training pool after the dHash exclusions) with cosine >= 0.70 (8,308 pairs).
2. Verification: SIFT keypoints (images at <= 640 px), Lowe ratio 0.75, RANSAC homography (6 px);
   the count of geometrically consistent matches ("inliers"); the mirrored image is tried too.
3. Calibration by eye on 80 pairs: at cosine >= 0.95 every sampled pair was the same photo; all
   visually confirmed copies had >= 67 inliers, different photos <= 13. Pairs with 14-49 inliers
   and cosine >= 0.85 were mostly the same plant photographed in the same session (sequential
   Bugwood IDs) or crops; at cosine < 0.85, 15-30 inliers were mostly false matches on shared
   watermarks/ID boxes, while >= 40 were real copies (slides, collages, text overlays).
   Rule: near-duplicate = inliers >= 40, or inliers >= 15 with cosine >= 0.85.

Result: **230 of 1,405 test images (16.4%) have a near-duplicate in train (319 pairs) or val
(36 pairs)**; 22 of them under a DIFFERENT label (the same photo labelled e.g. potato vs tomato early
blight, banana cigar end rot vs anthracnose). Saved in the project: splits/test_near_duplicates.csv
(pairs) and splits/test_copyfree.csv (per test image: has_near_dup). 1,175 test images are
copy-free. Limitation: copies outside the 8 nearest neighbours or below cosine 0.70 are not found,
so 16.4% is a lower bound.

Effect on accuracy (the near-duplicate images are much easier: 94.8% for the ensemble):

| Model | full test (1,405) | copy-free (1,175) |
|---|---|---|
| best ensemble (85.20 pipeline) | 85.20 | **83.32** |
| DINOv2 ViT-S whole image, single (3 seeds) | 82.37 | 80.31 |
| B0 reference lsc-gap-w0 (5 seeds) | 76.53 | 73.57 |
| B0 lesion loss lsc-gap-w1 (5 seeds) | 77.68 | 74.93 |

The main claim holds on the copy-free subset and is slightly larger: B0 lesion loss minus reference
+1.36 accuracy (5/5 seeds, paired p = 0.014; full test +1.15), macro-F1 +1.28 (5/5, p = 0.083);
random-mask control +0.48 (p = 0.12). DINOv2: lesion loss -0.37 (0/3 up, n.s.), as before.

Policy from now on (decided before any new result): every model is reported on the full test set
(continuity with earlier numbers) AND on the copy-free subset; claims and the 90% target are judged
on the copy-free subset. The training split stays as it is, so all earlier runs remain comparable
(their copy-free numbers come from the saved logits). The subset is defined against train AND val,
so it also stays clean for a final train+val refit. Retraining everything on a re-deduplicated
split would cost ~10+ GPU hours for a near-identical copy-free result; not worth it now.

The 90% target on the copy-free subset: 83.32% means 196 errors on 1,175 images; 90% allows 117,
so about 40% of the remaining errors would have to go. On the full test set the near-duplicates
give a free ~2 points; reporting only the full-test number would overstate the model.

## 2026-11-29: label conflicts inside the training pool (same photo, two labels)

Same method as the test audit, run within the 94-class training pool (train + val, 5,504 images;
scratchpad train_conflicts.py): for every image its 8 nearest pool images (generic DINOv2 ViT-S CLS,
cosine >= 0.70), keeping only pairs with DIFFERENT labels (11,141 pairs), then SIFT/RANSAC inliers.

- 65 pairs pass the test-audit rule, but checking every weak pair by eye (sheet of 26 pairs) shows
  that inside the pool the 15-52 inlier band with different labels is mostly FALSE matches (shared
  watermarks, text boxes, photo credits, similar leaf textures): different-label pairs from the same
  photo session are rarer than same-label ones, so false matches dominate this band. For cleaning,
  only pairs with >= 67 inliers count (the calibration bound for confirmed copies).
- 47 pairs have >= 67 inliers; the 24 weakest of them (79-493 inliers) were checked by eye: 23 are
  the same photo (crops, collages, mirrored copies, text overlays); 1 is a shared-watermark match
  (garlic_leaf_blight_43 vs wheat_septoria_blotch_Baidu_0049, 89 inliers) and is removed.
- Result: **46 pairs, 80 images (66 train, 14 val) are the same photo under two disease labels.** They
  repeat the test-set confusions: squash/zucchini/cucumber powdery mildew 12 pairs, bean/soybean
  rust 4, and 2 each for ginger/rice sheath blight, potato/tomato early blight, soybean/tomato mosaic,
  bean/soybean mosaic, soybean bacterial blight/tomato bacterial leaf spot, tomato bacterial/septoria
  leaf spot; the rest are single pairs (banana diseases, wheat leaf diseases, crucifer diseases).
  Lists: splits/train_conflict_pairs.csv (the 46 pairs) and splits/train_conflicts.csv (the 80
  images, each with its strongest partner).
- Action (decided without any test result): new train_cls option `--drop-stems` leaves these
  images out of TRAINING only (class set, validation and test unchanged; no class falls below 15
  training images). It is used for the final train+val refits only; all earlier runs keep the
  original split, so their comparisons stand. Tested on CPU (5 listed images left out of 48).

### Final round: first PC24 push failed; 392-px screen (2026-11-29 20:48-21:00)

- girishcodes/plantseg-final-pc24 ended in ERROR at 20:48 before any training: run_jobs.py names each
  job's log file after its arguments, and the long --init-ckpt and --drop-stems paths made the name
  longer than Linux's 255-character limit (OSError 36). About 0.2 quota hours lost. Fix: the kernel
  now copies the checkpoint to /tmp/ck.pth and the conflict list to /tmp/tc.csv (names <= 203 chars).
  The queued final-mix kernel was checked: its names are 244 (ViT-B) and 255 (ViT-L) characters,
  within the limit, so it stays in the queue. The fixed final-pc24 is NOT re-pushed yet (quota).
- Quota 20:55: 21.24 h used, 8.76 h left (TPU 20 h unused: would need a PyTorch-XLA port).
- User: push for 90%. Strongest remaining lever judged to be training resolution for the PlantCLEF
  ViT-B (pretrained at 518 px; fine-tuned at 280 so far; ViT-S 392 px gave +1.28 test but only +0.61
  validation in round 1). Screen girishcodes/plantseg-r392 pushed 20:59 (QUEUED): PC24 base recipe at
  392 px with gradient checkpointing, seeds 0-1, train-only. Rule, fixed now: adopt if the 2-seed
  validation macro-F1 mean beats the 3-seed 280-px mean (80.36) by >= 1 point. About 2.6 quota hours;
  CPU smoke test passed (392 px, grad-ckpt, one epoch on 8 images).
- 23:10 check: final-mix (pushed 20:27) and r392 (pushed 20:59) both still QUEUED. Quota unchanged at
  8.76 h left, so nothing of ours is running and no interactive session is using GPU; this is Kaggle
  T4 capacity, as on 2026-11-28 evening (3.5 h queue). Kernel metadata is the same as final-pc24,
  which started at once at 20:28. The old final-pc24 watcher was still downloading the failed run's
  output (8,463 preprocessed cache images, no logs, about 1 file/s); it was stopped and the folder
  renamed to kaggle/final-pc24-output-failed1 (nothing deleted), so a re-push downloads into a clean
  kaggle/final-pc24-output. The laptop RTX 3050 (4 GB) cannot stand in for ViT-B/L training.

### Final round results (downloaded 2026-12-02; the laptop watchers had died with the old session)

- r392 (PC24 ViT-B at 392 px, train only, seeds 0-1): val macro-F1 81.08 / 81.17, mean 81.12. Rule
  (>= 81.36, declared 2026-11-29 21:00): NOT adopted (short by 0.24). Test acc 86.41 / 86.69 at 392
  px (mean 86.55, copy-free 84.94); 2-seed ensemble 87.26 / 85.79. Higher resolution helps a little
  on test but does not pass the validation bar, so the final ensemble stays at 280-px training.
- final-mix refits (train+val minus the 80 conflict images, last epoch), test at the declared scales:
  plain ViT-B s0 86.05 / s1 86.83 (copy-free 84.43 / 85.45) at 322 px; ViT-L s0 87.54 / s1 86.98
  (copy-free 86.13 / 85.62) at 224 px. The ViT-L refits are the best single models of the project.
- FINAL ENSEMBLE (declared rule; 14 runs: PC24 ViT-B x6 train-only, plain ViT-B x2 + 2 refits,
  ViT-L x2 + 2 refits; equal per family, then per run): test acc 88.75, macro-F1 86.29, top-5 98.79;
  copy-free acc 87.40, macro-F1 84.98. Secondary (equal per run): 88.61 / 87.23. Was 87.76 / 86.38
  without the refits. 90% is not reached.
- Command: final_ensemble.py with --family "PC24 ViT-B" 1.15 round2-output/res-eval/logits,
  "DINOv2 ViT-B" 1.15 res-eval-vitb/logits + final-mix-output/res-eval/logits/*b280*, "DINOv2 ViT-L"
  1.0 vitl-output/res-eval/logits + final-mix-output/res-eval/logits/*l224*, --exclude "pc24_lr1e-4|lsc-gap".
- Weights of the refits were not downloaded (best.pt left on Kaggle; 2 x 343 MB + 2 x 1.2 GB).
- The PC24 280-px refits (final-pc24, fixed) were never re-pushed.

## 2026-11-29 evening: private GitHub repo for the paper team

github.com/G1r1shCodes/Major-Project-College- (private, created by the user; first push 2026-11-29,
commit b99ade3). Local clone: github-repo/, rebuilt from this project by build_github_repo.py
(code, splits, kernels, this notebook without the Kaggle-account note, per-run results, compact test
predictions, ensemble-member probabilities). Paper tables T1-T7 and figures F1-F3 are regenerated by
github-repo/tools/make_paper_tables.py from those files and match the numbers in this notebook
(e.g. B0 lesion loss +1.15 / copy-free +1.36, p = 0.011 / 0.014; ViT-S oracle mask +1.23, p = 0.016).
PAPER_GUIDE.md there lists every claim with its table. No data, weights or credentials are in the repo.
To do when the final refits land: rebuild, regenerate, update README + PAPER_GUIDE numbers, push.

## Process notes

- Data loading was CPU-bound: two parallel jobs took 42–43 min each, one job alone took 24 min.
  Profiling showed hue jitter used 71% of loader CPU time. FastHue plus RAM preload cut the
  per-image cost from 12.9 ms to 4.4 ms, with identical inputs.
- On the final pipeline a B0 job takes about 20 min with one job per GPU (two at a time). 384 px
  takes 27 min; strong augmentation takes 38 min because rotation and blur are CPU-heavy.
- GPU quota (2026-11-28 12:10): Kaggle counts each session, and two sessions ran side by side
  most of the night, so 15.5 clock hours (20:36 → 12:08) used about 25.5 quota hours of the
  weekly 30. From now on Kaggle is for DINOv2 only; EfficientNet-B0 jobs and all inference
  (probes, background test) run on the laptop GPU (RTX 3050 Laptop, 4 GB: B0 training at batch 32
  peaks at 2.85 GB, about 15 min of GPU time per 30-epoch run).
- Experiment C sat QUEUED on Kaggle from 10:45 to about 12:20 (a CPU kernel attaching the same
  segmenter output started within a minute, so the input was not the cause), then started. It
  stays on Kaggle so that it runs on the same T4 hardware as Experiments A and B. The segmenter maps
  were also repacked into one probs.zip by a CPU kernel (girishcodes/plantseg-segmaps-zip,
  downloaded to kaggle/segmaps-output) for later local use.
- DINOv2 on the laptop GPU fits (2.7 GB) but is about 5× slower than a T4 (~100 min per run), so
  DINOv2 stays on Kaggle. The DINOv2 follow-up kernel runs only the true-mask-as-input step
  (3 seeds, ~0.8 quota hours) and reports whether step 2 (random-mask control, token-pooling test)
  is warranted; step 2 would be a separate kernel, so a quota stop cannot lose step 1.
- The mask-budget experiment (lesion loss with masks on 10%, 25%, 50% of training images, 3 seeds,
  plus one 100% run to check laptop vs T4) runs on the laptop GPU after the background test.
  Real speed there: about 75 s per epoch, 40 min per run. The GPU is the bottleneck (100% busy,
  3.8 of 4 GB used, 87 °C, clock throttled to 1.26 GHz); the CPU (Ryzen 7 7435HS, 8 cores) is only
  35% busy. The 10 runs take about 6.5 h. The laptop GPU queue is gpu-queue/runner.sh: it runs
  the lowest-numbered job file next, so urgent jobs get a lower number.
- Windows memory: the first mask-budget run crashed at 13:36 with "the paging file is too small".
  On Windows every DataLoader worker is a full process that loads torch's CUDA libraries and
  commits about 2 GB, and train_cls.py kept 4 persistent workers for EACH of the train, val and
  test loaders (up to 12 processes). Fix: --eval-workers 0 (new option; the default keeps old
  behaviour, so Kaggle runs are unchanged) and 2–3 train workers for laptop runs. Evaluation is
  deterministic, so its worker count cannot change results. The run restarted at 17:54.
- Why laptop training is slow: the 4 GB GPU is full (Windows itself holds about 0.9 GB), and
  the NVIDIA driver (595.97) silently moves the overflow into system RAM ("sysmem fallback")
  instead of raising out-of-memory, helped by cudnn.benchmark trying large workspaces. The
  training process then commits about 9 GB of RAM and the GPU waits on PCIe. It is stable, just
  slow (about 35 min per B0 run). For future laptop runs consider a GPU memory cap or
  cudnn.benchmark off, tested first on a short run.
- 18:40 measurement: the B0 run held 3.1 GB of dedicated GPU memory plus 2.0 GB of shared GPU
  memory (system RAM over PCIe), and the GPU was thermally throttled (86 °C, 1,537 of 2,100 MHz).
  Epochs slowed from 67 s to about 115 s. New train_cls.py options, recorded in results.json and
  with defaults unchanged: --gpu-mem-frac (caps PyTorch's GPU memory, so nothing spills) and
  --cudnn-benchmark 0. A 2-epoch speed test (cap 0.78, benchmark off) runs before the remaining
  budget jobs are released.
- Speed test (18:55): 68 s per epoch with the cap and benchmark off, against about 126 s for the
  last epochs of budget run 1 under the old settings; no out-of-memory. Budget runs 2–10 use
  --workers 2 --eval-workers 0 --gpu-mem-frac 0.78 --cudnn-benchmark 0. These change memory
  placement and cuDNN's choice among equivalent algorithms, not the training computation, so the
  runs stay comparable. Run 1 (f0.25, seed 0, old settings): test 77.51 acc, 73.01 macro-F1.
- Mask budget, seed 0, laptop (val macro-F1 | test acc / macro-F1): masks on 10% of training images
  67.06 | 76.23 / 71.73; 25% 67.21 | 77.51 / 73.01; 50% 66.50 | 76.65 / 72.53; 100% 68.96 |
  78.58 / 74.73. The same 100% config and seed on a Kaggle T4 gave 66.20 | 77.51 / 73.87, so the
  hardware/nondeterminism difference alone is about 1 point: compare budget runs with the laptop
  100% run only, and wait for seeds 1–2 before reading a curve. The 100% run took 90 min (thermal
  throttling: "SW thermal slowdown", 86 °C, 1.58 of 2.1 GHz, 25 W).
