# Ensembles (rule declared before the results; scripts/final_ensemble.py)

Probability averaging; equal weight per family, equal weight per model inside a family. PC24 and plain ViT-B tested at 1.15x their training size, ViT-L at 1x (validation choices).

## Results

| Ensemble | Models | Test acc | Test macro-F1 | Top-5 | Copy-free acc | Copy-free macro-F1 |
|---|---|---|---|---|---|---|
| PC24 ViT-B family | 6 | 87.05 | 84.12 | 98.65 | 85.36 | 82.05 |
| DINOv2 ViT-B family | 2 | 86.48 | 83.47 | 98.58 | 84.94 | 82.00 |
| DINOv2 ViT-L family | 2 | 86.90 | 84.25 | 98.15 | 85.45 | 82.74 |
| FINAL: equal weight per family | 10 | 87.76 | 85.34 | 98.79 | 86.38 | 83.98 |
| secondary: equal weight per model | 10 | 87.62 | 84.78 | 98.86 | 86.13 | 83.18 |

## Members

| Family | Run |
|---|---|
| PC24 ViT-B | image_vit_base_patch14_reg4_dinov2.lvd142m_s0_pc24_lcrop |
| PC24 ViT-B | image_vit_base_patch14_reg4_dinov2.lvd142m_s0_pc24_llrd |
| PC24 ViT-B | image_vit_base_patch14_reg4_dinov2.lvd142m_s0_pc24_lr2e-4 |
| PC24 ViT-B | image_vit_base_patch14_reg4_dinov2.lvd142m_s0_pc24_ls01 |
| PC24 ViT-B | image_vit_base_patch14_reg4_dinov2.lvd142m_s1_pc24_lr2e-4 |
| PC24 ViT-B | image_vit_base_patch14_reg4_dinov2.lvd142m_s2_pc24_lr2e-4 |
| DINOv2 ViT-B | image_vit_base_patch14_dinov2.lvd142m_s0_b280_lr1e-4 |
| DINOv2 ViT-B | image_vit_base_patch14_dinov2.lvd142m_s0_b280_lr2e-4 |
| DINOv2 ViT-L | image_vit_large_patch14_dinov2.lvd142m_s0_l224 |
| DINOv2 ViT-L | image_vit_large_patch14_dinov2.lvd142m_s1_l224 |
