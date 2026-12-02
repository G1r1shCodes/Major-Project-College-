"""Model code for the demo (no Streamlit here, so it can be tested on its own). Self-contained:
only torch, timm, numpy and Pillow are needed, so the demo folder also runs on Streamlit Cloud.

Disease prediction uses the first model set whose weights are all present:
  1. models/ensemble.json - the project's 10-ViT ensemble (weights in the local Kaggle outputs;
     87.8% test accuracy). Laptop only: about 5 GB of weights.
  2. models/cloud.json    - one PlantCLEF2024 ViT-B (the PC24 run with the best validation score),
     fp16, stored in this folder (86.3% test accuracy). Used on Streamlit Cloud.
Every model is evaluated like scripts/eval_res.py: image cached at <= 512 px, square resize to the
set's test size, ImageNet normalisation, softmax, mean per family, then mean over families.

Lesion highlight: the lesion-supervised EfficientNet-B0 (5 seeds, models/b0_lesion_s*.pt, fp16),
whose 1x1 lesion head predicts where the disease is. The ViTs have no lesion head.
"""
import json
import os
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.transforms import v2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INFO = json.loads((HERE / "models" / "model_info.json").read_text())
CLASSES, PLANT_OF = INFO["classes"], INFO["plant_of"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _weight_files(entry):
    """A run is a training folder (results.json + best.pt) or a list of fp16 state-dict parts."""
    if "parts" in entry:
        return [HERE / p for p in entry["parts"]]
    return [ROOT / entry["run"] / "best.pt"]


def _pick_config():
    forced = os.environ.get("DEMO_MODELS")             # "cloud" or "ensemble", for testing
    for name in ([f"{forced}.json"] if forced else ["ensemble.json", "cloud.json"]):
        cfg = json.loads((HERE / "models" / name).read_text())
        if all(f.exists() for fam in cfg["families"] for e in fam["runs"] for f in _weight_files(e)):
            return cfg
    raise FileNotFoundError("no complete model set found in demo/models")


CFG = _pick_config()


def load_image(src) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(src)).convert("RGB")


def to_tensor(img: Image.Image, size: int) -> torch.Tensor:
    img = img.copy()
    img.thumbnail((512, 512), Image.BILINEAR)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1)
    x = v2.Resize((size, size), antialias=True)(x)
    return ((x.float() / 255 - MEAN) / STD)[None]


def _state_dict(entry):
    sd = {}
    for f in _weight_files(entry):
        sd.update(torch.load(f, map_location="cpu", weights_only=True))
    return {k: v.float() for k, v in sd.items()}


def _load_vit(entry, size):
    m = timm.create_model(entry["arch"], pretrained=False, num_classes=len(CLASSES),
                          img_size=entry["train_size"])
    m.load_state_dict(_state_dict(entry))
    if size != entry["train_size"]:
        m.set_input_size(img_size=(size, size))       # resample position embeddings, as eval_res.py
    # on the GPU keep fp16 weights (10 ViTs: about 2.6 GB instead of 5.2 GB)
    return m.half().to(DEVICE).eval() if DEVICE == "cuda" else m.eval()


def load_best():
    return [(f["name"], f["size"], [_load_vit(e, f["size"]) for e in f["runs"]]) for f in CFG["families"]]


class LesionNet(nn.Module):
    """LesionSupervisedNet of scripts/train_cls.py with pool='gap' (same parameter names)."""

    def __init__(self):
        super().__init__()
        self.trunk = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        c = self.trunk.num_features
        self.seg = nn.Conv2d(c, 1, 1)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(c, len(CLASSES))

    def forward(self, x):
        f = self.trunk.forward_features(x)
        return self.fc(self.drop(self.trunk.forward_head(f, pre_logits=True))), self.seg(f)


def load_lesion():
    nets = []
    for p in sorted((HERE / "models").glob("b0_lesion_s*.pt")):
        n = LesionNet()
        n.load_state_dict({k: v.float() for k, v in torch.load(p, map_location="cpu", weights_only=True).items()})
        nets.append(n.to(DEVICE).eval())
    return nets


@torch.no_grad()
def predict(img: Image.Image, fams) -> np.ndarray:
    fam_probs = []
    for _, size, models in fams:
        x = to_tensor(img, size).to(DEVICE)
        if DEVICE == "cuda":
            x = x.half()
        fam_probs.append(torch.stack([torch.softmax(m(x).float(), 1)[0].cpu() for m in models]).mean(0))
    return torch.stack(fam_probs).mean(0).numpy()


@torch.no_grad()
def lesion_map(img: Image.Image, nets) -> np.ndarray:
    x = to_tensor(img, 320).to(DEVICE)
    return torch.stack([torch.sigmoid(n(x)[1].float())[0, 0].cpu() for n in nets]).mean(0).numpy()


def highlight(img: Image.Image, m: np.ndarray, strength: float = 0.6) -> Image.Image:
    """Red tint where the lesion head sees disease (its 10 x 10 map, smoothed to image size)."""
    t = F.interpolate(torch.from_numpy(m)[None, None], size=(img.height, img.width),
                      mode="bilinear", align_corners=False)[0, 0].numpy()
    a = (np.clip(t, 0, 1) * strength)[..., None]
    out = np.asarray(img).astype(np.float32) * (1 - a) + np.array([230, 30, 30], np.float32) * a
    return Image.fromarray(out.astype(np.uint8))
