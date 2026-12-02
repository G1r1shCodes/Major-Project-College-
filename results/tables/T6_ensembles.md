# Ensembles (rule declared before the results; scripts/final_ensemble.py)

Probability averaging; equal weight per family, equal weight per model inside a family. PC24 and plain ViT-B tested at 1.15x their training size, ViT-L at 1x (validation choices).

## Results

| Ensemble | Models | Test acc | Test macro-F1 | Top-5 | Copy-free acc | Copy-free macro-F1 |
|---|---|---|---|---|---|---|
| PC24 ViT-B family | 6 | 87.05 | 84.12 | 98.65 | 85.36 | 82.05 |
| DINOv2 ViT-B family | 4 | 87.12 | 84.55 | 98.86 | 85.79 | 83.42 |
| DINOv2 ViT-L family | 4 | 88.11 | 85.72 | 98.58 | 86.64 | 84.27 |
| FINAL: equal weight per family | 14 | 88.75 | 86.29 | 98.79 | 87.40 | 84.98 |
| secondary: equal weight per model | 14 | 88.61 | 86.03 | 98.72 | 87.23 | 84.56 |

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
| DINOv2 ViT-B | image_vit_base_patch14_dinov2.lvd142m_s0_b280_final_trainval |
| DINOv2 ViT-B | image_vit_base_patch14_dinov2.lvd142m_s1_b280_final_trainval |
| DINOv2 ViT-L | image_vit_large_patch14_dinov2.lvd142m_s0_l224_final_trainval |
| DINOv2 ViT-L | image_vit_large_patch14_dinov2.lvd142m_s1_l224_final_trainval |
