# Related work and published accuracies

Collected by web search on 2026-11-27/28 (not a systematic Scopus review). Check every reference
against the publisher's page before citing it; identifiers below are as found.

## Closest work

- **CPG-Net and NPF-Net** (github.com/ruqingzhang): joint lesion segmentation + classification with
  masks used in training only. CPG-Net uses PlantSeg v7 (115 classes, official 5,442/777/1,555 split,
  no deduplication). The repositories report no accuracy, no controls and no venue.
- Other joint segmentation + classification plant models: RT-DETR + Mask2Former (PMC13716792),
  CuFormer U-Net, HMSMT, EMSAM.
- PlantSeg papers so far are segmentation-only, e.g. Natij et al. 2026, Frontiers in AI,
  doi:10.3389/frai.2026.1835997 (11,458-image version, single seed). Best PlantSeg mIoU in the
  official repository: 44.52 (SegNeXt MSCAN-L).

## Accuracy landscape (why 90% is not the right bar)

| Benchmark | Classes | Best reported | Source |
|---|---|---|---|
| PlantSeg (classification) | – | none published | segmentation benchmark only |
| PlantWild v1 | 89 | 76.18% (MVPDR) | arXiv 2408.03120 |
| PlantWild v1 | 89 | 77.56% frozen DINOv2 ViT-L; 80.23 ± 0.41% 3-backbone fusion | El Karch et al. 2026, Front. Plant Sci., doi:10.3389/fpls.2026.1860665 |
| PlantWild v1 | 89 | 81.4-81.7% frozen foundation-model fusion | MDPI Applied Sciences 16(20):10427, 2026 |
| PlantDoc | 27 | single CNNs about 65-75% (EfficientNet-B3 73.3%); MVPDR 77.23% | various; arXiv 2408.03120 |
| PlantVillage (lab photos) | 38 | about 99% | many papers; not comparable (uniform backgrounds) |

90%+ claims come from easier settings (PlantVillage, single-crop datasets such as a strawberry
CALP-CNN at 92.6%) or non-standard splits (a federated-learning paper claims 93.8% on PlantWild with
its own split). Our 94-class deduplicated PlantSeg numbers are first-of-kind and should be compared
with the in-the-wild benchmarks above, not with PlantVillage.

## Method precedents

- Masks as privileged information: VisualBackProp with LUPI (2018, +2.4% on ImageNet); privileged
  distillation for skin lesions (arXiv 2607.18773).
- Attention / explanation supervision: GAIN (CVPR 2018), ClickMe (ICLR 2019); survey by Gao et al.,
  ACM Computing Surveys 2024. Limited localisation supervision: Li et al., CVPR 2018.
- Background reliance: Xiao et al., "Noise or signal", ICLR 2021 (BG-Gap; our background test follows it).
- Negative result for segmentation-assisted classification: Mahbod et al. 2020 (skin lesions).
- Variance across seeds and the need for repeated runs: Bouthillier et al., MLSys 2021.
- Leakage through duplicates in plant datasets: CropCop (arXiv 2608.25539).
- Foundation models: DINOv2 (Oquab et al., 2023); PlantCLEF 2024 pretrained ViT-B/14 (Pl@ntNet,
  Zenodo 10848263, CC BY 4.0; fine-tuned on about 1.4M images of 7,806 species).
- Cross-dataset test set: PlantDoc (Singh et al., CODS-COMAD 2020).

## Gaps this work addresses

- A controlled test of training-only lesion supervision with a random-mask control and seeds.
- Whether it improves cross-dataset robustness (PlantDoc) and how it changes background reliance.
- Quantified lesion information in frozen features (linear probes) to explain backbone dependence.
- A mask annotation-budget curve.
- A leakage-audited (copy-free) test set for PlantSeg classification.
