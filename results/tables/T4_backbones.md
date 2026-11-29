# Backbones (whole image, single models)

Mean ± SD over runs (seeds). Training size = the test size listed (x1 scale). Validation-chosen test scales and ensembles are in T6.

| Arm | Runs | Val macro-F1 | Test acc | Test macro-F1 | Copy-free acc | Copy-free macro-F1 | Top-5 | Train min (T4) | Test px |
|---|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 (ImageNet) | 5 | 67.59 | 76.80 ± 0.78 | 71.86 ± 1.01 | 74.03 ± 0.94 | 69.05 ± 1.26 | 93.79 ± 0.27 | 20.4 | 320 |
| DINOv2 ViT-S/14 | 3 | 76.12 | 82.37 ± 0.67 | 78.80 ± 0.68 | 80.31 ± 0.69 | 77.08 ± 0.98 | 97.56 ± 0.32 | 18.8 | 280 |
| DINOv2 ViT-B/14 | 1 | 79.42 | 85.41 | 83.06 | 83.66 | 81.37 | 98.43 | 49.8 | 280 |
| PlantCLEF2024 DINOv2 ViT-B/14 (plant pretraining) | 3 | 80.36 | 86.38 ± 0.34 | 83.74 ± 0.41 | 84.68 ± 0.53 | 81.84 ± 0.63 | 98.24 ± 0.08 | 53.0 | 280 |
| DINOv2 ViT-L/14 | 2 | 81.89 | 85.73 ± 0.96 | 82.85 ± 0.56 | 84.04 ± 0.90 | 81.28 ± 0.25 | 98.15 ± 0.20 | 134.0 | 224 |
