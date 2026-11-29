# PlantCLEF2024 ViT-B/14: one change at a time (round 2)

Each change was screened on validation macro-F1 against the base recipe (adopt only if >= +1 point; none was). Note the seed range of the base recipe on validation (see the SD).

| Arm | Runs | Val macro-F1 | Test acc | Test macro-F1 | Copy-free acc | Copy-free macro-F1 | Top-5 |
|---|---|---|---|---|---|---|---|
| Base recipe (3 seeds) | 3 | 80.36 | 86.38 ± 0.34 | 83.74 ± 0.41 | 84.68 ± 0.53 | 81.84 ± 0.63 | 98.24 ± 0.08 |
| Base recipe, seed 0 | 1 | 79.70 | 86.26 | 83.53 | 84.51 | 81.54 | 98.15 |
| + lesion loss (LSC, seed 0) | 1 | 78.43 | 85.55 | 82.78 | 84.09 | 81.42 | 98.15 |
| + label smoothing 0.1 (seed 0) | 1 | 79.46 | 85.62 | 82.82 | 84.09 | 80.91 | 97.44 |
| + layer-wise LR decay 0.85, backbone x0.3 (seed 0) | 1 | 79.44 | 86.33 | 82.86 | 84.60 | 81.00 | 98.22 |
| + lesion-centred training crops p 0.5 (seed 0) | 1 | 79.43 | 85.98 | 82.74 | 84.34 | 80.81 | 98.51 |
| head LR 1e-4 instead of 2e-4 (seed 0) | 1 | 78.24 | 85.77 | 82.44 | 84.00 | 80.33 | 98.65 |
