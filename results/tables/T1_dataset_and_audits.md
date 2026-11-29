# Dataset, splits and duplicate audits

PlantSeg as used here; the classification task has 94 classes (never 115).

| Quantity | Value |
|---|---|
| PlantSeg images (image/mask pairs) | 7774 |
| Official split train / val / test | 5367 / 846 / 1561 |
| Audit 1 (dHash <= 6 + thumbnail corr >= 0.90): confirmed near-duplicate pairs | 845 |
|   pairs crossing official splits / with different labels | 409 / 246 |
|   train/val images excluded as near-duplicates of test images | 257 |
|   val images moved to train (near-duplicate of a train image) | 103 |
|   images dropped for label conflicts (all splits) | 406 |
| Classes kept (>= 15 training images) / dropped | 94 / 21 |
| Classification split train / val / test | 4838 / 666 / 1405 |
| Training images per class min / median / max | 15 / 39 / 226 |
| Test images per class min / median / max | 2 / 13 / 65 |
| Audit 2 (DINOv2 retrieval + SIFT/RANSAC): test images with a train/val near-duplicate | 230 (16.4%, lower bound) |
|   of which the near-duplicate has a different label | 22 |
| Copy-free test subset | 1175 |
| Audit 3: same photo under two labels inside train+val (images / pairs) | 80 / 46 |
