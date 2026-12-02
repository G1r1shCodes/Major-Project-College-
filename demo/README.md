# Plant Disease Detector (Streamlit demo)

Pick a sample leaf photo or upload one. The app names the disease (94 diseases, 34 plants) and
highlights the diseased spots.

- **Disease name:** the project's best model, an ensemble of 10 vision transformers (PlantCLEF 2024
  ViT-B x6, DINOv2 ViT-B x2, DINOv2 ViT-L x2; equal weight per family). Test accuracy 87.8%
  (1,405 images), 86.4% on the copy-free subset (1,175), top-5 98.8%. The demo reproduces the
  stored evaluation (checked on 33 test images: 33/33 predictions identical).
- **Highlight:** lesion map from the lesion-supervised EfficientNet-B0 (5 seeds). Lesion masks were
  used in training only; a new photo needs no mask.

## Run

From the project root, in PowerShell:

    demo\.venv\Scripts\streamlit run demo\app.py

Then open http://localhost:8501. The first load takes about 30 s (10 models, about 2.6 GB of GPU
memory in fp16); after that a photo takes about 0.6 s on the laptop RTX 3050.

To rebuild the environment (it reuses the system PyTorch):

    python -m venv --system-site-packages demo\.venv
    demo\.venv\Scripts\python -m pip install streamlit timm

## Files

- `app.py` - the page. `engine.py` - model loading and prediction (self-contained: torch, timm, Pillow).
- `models/cloud.json` + `models/cloud/` - the single cloud model (fp16, two parts).
- `models/ensemble.json` - the 10 ViT runs. Their weights stay in the downloaded Kaggle outputs
  (`kaggle/*-output/runs/<run>/best.pt`, about 5.2 GB), so they are not copied here.
- `models/b0_lesion_s*.pt` - lesion model weights; `models/model_info.json` - class list and plant names.
- `samples/` - 60 copy-free test photos (33 plants, up to two diseases each) with their true labels
  in `samples.csv`. Chosen as sharp photos (Laplacian variance), at least 300 px, aspect <= 1.6, that
  the ensemble gets right with >= 70% confidence: they are showcase examples, not an accuracy sample.

Limits: the model knows diseased leaves only. A healthy leaf or another object still gets one of
the 94 disease names.

## Deploy on Streamlit Community Cloud

1. On share.streamlit.io choose **Create app**, repository `G1r1shCodes/Major-Project-College-`,
   branch `main`, main file path `demo/app.py` (connect GitHub and allow private repositories).
2. Streamlit installs `demo/requirements.txt` (CPU PyTorch). The 10-ViT ensemble weights are not in
   the repository (about 5 GB), so the cloud app uses `models/cloud.json`: one PlantCLEF 2024 ViT-B
   (the PC24 run with the best validation score; 86.3% test, 84.7% copy-free, top-5 98.4%), stored
   in fp16 as two files under GitHub's 100 MB limit. The page states which model is running.
3. First start takes a few minutes (installing PyTorch); a photo then takes about 0.5 s on CPU.

`DEMO_MODELS=cloud` forces the cloud model locally, for testing.
