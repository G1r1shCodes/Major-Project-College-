# EfficientNet-B0: lesion supervision, mask inputs and context

Final recipe (320 px, label smoothing 0.1, 30 epochs, Kaggle T4). Mean ± SD over seeds; paired comparisons match seeds (seeds up / seeds, paired t-test p).

## Arms

| Arm | Runs | Val macro-F1 | Test acc | Test macro-F1 | Copy-free acc | Copy-free macro-F1 | Top-5 |
|---|---|---|---|---|---|---|---|
| A whole image | 5 | 67.59 | 76.80 ± 0.78 | 71.86 ± 1.01 | 74.03 ± 0.94 | 69.05 ± 1.26 | 93.79 ± 0.27 |
| B true lesion mask as 4th channel (oracle, test needs the mask) | 3 | 69.84 | 78.98 ± 1.03 | 73.54 ± 1.69 | 76.37 ± 1.28 | 70.81 ± 1.94 | 94.52 ± 0.33 |
| C predicted mask as 4th channel, binary | 3 | 66.64 | 78.24 ± 0.22 | 74.01 ± 0.83 | 75.63 ± 0.49 | 71.24 ± 1.07 | 94.40 ± 0.40 |
| C predicted mask as 4th channel, soft | 3 | 67.05 | 77.67 ± 0.30 | 73.50 ± 0.78 | 74.89 ± 0.31 | 70.52 ± 1.12 | 94.07 ± 0.47 |
| D random mask as 4th channel (control) | 3 | 68.17 | 76.94 ± 0.26 | 72.56 ± 0.46 | 74.10 ± 0.18 | 69.74 ± 0.68 | 93.76 ± 0.27 |
| E lesion pixels only | 3 | 60.26 | 69.99 ± 0.55 | 62.37 ± 0.62 | 66.47 ± 0.61 | 58.90 ± 0.80 | 89.28 ± 0.45 |
| E lesion erased (context only) | 3 | 58.32 | 68.94 ± 0.23 | 63.57 ± 0.09 | 65.50 ± 0.20 | 60.70 ± 0.32 | 89.47 ± 0.47 |
| LSC reference (lesion head, loss weight 0) | 5 | 65.78 | 76.53 ± 0.47 | 72.40 ± 0.60 | 73.57 ± 0.61 | 69.69 ± 0.97 | 94.16 ± 0.45 |
| LSC lesion loss (masks in training only) | 5 | 67.40 | 77.68 ± 0.45 | 73.79 ± 0.74 | 74.93 ± 0.53 | 70.97 ± 0.85 | 94.36 ± 0.29 |
| LSC lesion loss on random masks (control) | 5 | 65.77 | 76.75 ± 0.41 | 72.53 ± 0.70 | 74.04 ± 0.51 | 69.91 ± 0.84 | 94.05 ± 0.67 |
| LSC lesion-weighted pooling + loss | 3 | 66.32 | 76.82 ± 1.81 | 72.58 ± 1.82 | 74.13 ± 1.99 | 69.86 ± 2.09 | 93.10 ± 0.40 |

## Paired comparisons

| Comparison | Seeds | Δ acc | Δ copy-free acc | Δ macro-F1 | Δ copy-free F1 |
|---|---|---|---|---|---|
| LSC lesion loss vs LSC reference | 5 | +1.15 (5/5, p=0.011) | +1.36 (5/5, p=0.014) | +1.39 (5/5, p=0.030) | +1.28 (5/5, p=0.083) |
| LSC random-mask control vs LSC reference | 5 | +0.23 (3/5, p=0.231) | +0.48 (4/5, p=0.120) | +0.13 (3/5, p=0.683) | +0.22 (3/5, p=0.627) |
| LSC lesion loss vs random-mask control | 5 | +0.93 (5/5, p=0.010) | +0.89 (5/5, p=0.038) | +1.26 (5/5, p=0.015) | +1.06 (5/5, p=0.066) |
| LSC lesion loss vs whole image | 5 | +0.88 (4/5, p=0.071) | +0.90 (4/5, p=0.101) | +1.93 (5/5, p=0.021) | +1.92 (5/5, p=0.031) |
| Lesion pooling + loss vs LSC reference | 3 | +0.19 (2/3, p=0.818) | +0.40 (2/3, p=0.643) | +0.07 (2/3, p=0.915) | -0.05 (1/3, p=0.937) |
| Lesion pooling + loss vs LSC lesion loss | 3 | -1.07 (1/3, p=0.456) | -1.05 (1/3, p=0.502) | -1.56 (0/3, p=0.341) | -1.51 (1/3, p=0.382) |
| B oracle mask channel vs whole image | 3 | +1.99 (3/3, p=0.115) | +2.13 (3/3, p=0.146) | +1.38 (2/3, p=0.361) | +1.41 (2/3, p=0.454) |
| C predicted mask (binary) vs whole image | 3 | +1.26 (3/3, p=0.108) | +1.39 (3/3, p=0.174) | +1.86 (3/3, p=0.058) | +1.84 (3/3, p=0.140) |
| C predicted mask (binary) vs random mask channel | 3 | +1.30 (3/3, p=0.023) | +1.53 (3/3, p=0.021) | +1.46 (3/3, p=0.156) | +1.49 (2/3, p=0.228) |
| D random mask channel vs whole image | 3 | -0.05 (1/3, p=0.946) | -0.14 (1/3, p=0.856) | +0.40 (2/3, p=0.555) | +0.35 (2/3, p=0.685) |
| E lesion only vs whole image | 3 | -7.00 (0/3, p=0.002) | -7.77 (0/3, p=0.003) | -9.78 (0/3, p=0.007) | -10.50 (0/3, p=0.015) |
| E lesion erased vs whole image | 3 | -8.04 (0/3, p=0.003) | -8.74 (0/3, p=0.005) | -8.58 (0/3, p=0.005) | -8.70 (0/3, p=0.010) |
