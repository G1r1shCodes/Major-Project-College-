# DINOv2 ViT-S/14: lesion supervision

280 px, head LR 2e-4, backbone x0.1, drop-path 0.1, batch 32, 30 epochs. Mean ± SD over 3 seeds.

## Arms

| Arm | Runs | Val macro-F1 | Test acc | Test macro-F1 | Copy-free acc | Copy-free macro-F1 | Top-5 |
|---|---|---|---|---|---|---|---|
| Whole image | 3 | 76.12 | 82.37 ± 0.67 | 78.80 ± 0.68 | 80.31 ± 0.69 | 77.08 ± 0.98 | 97.56 ± 0.32 |
| LSC reference (lesion head, loss weight 0) | 3 | 75.77 | 81.73 ± 0.11 | 78.26 ± 0.20 | 79.40 ± 0.09 | 76.05 ± 0.21 | 97.53 ± 0.08 |
| LSC lesion loss | 3 | 75.39 | 81.19 ± 0.36 | 77.92 ± 0.81 | 79.04 ± 0.34 | 75.95 ± 0.67 | 97.65 ± 0.28 |
| LSC lesion loss on random masks (control) | 3 | 75.55 | 81.42 ± 0.07 | 78.17 ± 0.34 | 79.18 ± 0.05 | 76.16 ± 0.33 | 97.67 ± 0.16 |
| True lesion mask as 4th channel (oracle, test needs the mask) | 3 | 77.02 | 83.61 ± 0.90 | 79.46 ± 0.86 | 81.50 ± 1.02 | 77.72 ± 1.19 | 97.51 ± 0.21 |

## Paired comparisons

| Comparison | Seeds | Δ acc | Δ copy-free acc | Δ macro-F1 | Δ copy-free F1 |
|---|---|---|---|---|---|
| LSC lesion loss vs LSC reference | 3 | -0.55 (0/3, p=0.178) | -0.37 (0/3, p=0.238) | -0.35 (1/3, p=0.593) | -0.10 (1/3, p=0.866) |
| LSC random-mask control vs LSC reference | 3 | -0.31 (0/3, p=0.023) | -0.23 (0/3, p=0.015) | -0.10 (1/3, p=0.390) | +0.11 (2/3, p=0.325) |
| LSC lesion loss vs whole image | 3 | -1.19 (0/3, p=0.042) | -1.28 (0/3, p=0.035) | -0.88 (0/3, p=0.013) | -1.13 (0/3, p=0.027) |
| Oracle mask channel vs whole image | 3 | +1.23 (3/3, p=0.016) | +1.19 (3/3, p=0.043) | +0.66 (2/3, p=0.283) | +0.64 (2/3, p=0.400) |
