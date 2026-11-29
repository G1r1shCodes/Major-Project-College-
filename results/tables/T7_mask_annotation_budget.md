# Lesion-mask annotation budget (EfficientNet-B0, laptop GPU)

Fraction of training images whose lesion mask is used by the lesion loss; all runs on the same laptop (RTX 3050), so compare only within this table. The 0% point has fewer seeds (the queue was stopped).

| Arm | Runs | Val macro-F1 | Test acc | Test macro-F1 | Copy-free acc | Copy-free macro-F1 | Top-5 | Mask fraction |
|---|---|---|---|---|---|---|---|---|
| 0% (no lesion loss) | 2 | 65.92 | 77.26 ± 0.25 | 73.09 ± 0.06 | 74.60 ± 0.18 | 70.43 ± 0.18 | 94.02 ± 0.10 | 0.0 |
| 10% | 3 | 66.03 | 75.59 ± 0.56 | 70.67 ± 0.93 | 72.65 ± 0.65 | 67.79 ± 0.73 | 92.93 ± 0.15 | 0.1 |
| 25% | 3 | 67.44 | 77.70 ± 0.22 | 73.32 ± 0.31 | 74.89 ± 0.26 | 70.58 ± 0.65 | 93.52 ± 0.19 | 0.25 |
| 50% | 3 | 65.88 | 76.84 ± 0.18 | 72.84 ± 0.48 | 73.90 ± 0.44 | 69.96 ± 0.91 | 94.12 ± 0.34 | 0.5 |
| 100% | 3 | 66.97 | 77.96 ± 0.54 | 73.90 ± 1.02 | 75.21 ± 0.65 | 71.21 ± 0.81 | 94.02 ± 0.25 | 1.0 |
