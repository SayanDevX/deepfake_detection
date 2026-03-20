"""
deepfake_detector.py
--------------------
Deepfake detector using XceptionNet trained on FaceForensics++ 
(huzaifanasirrr/faceforge-detector — 99.33% accuracy, 0.9995 AUC-ROC)

The faceforge checkpoint uses a custom Sequential classifier head,
so we rebuild the model to match its exact architecture.
"""

import torch
import torch.nn as nn
import timm
import numpy as np
from PIL import Image
from torchvision import transforms
from huggingface_hub import hf_hub_download

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[DeepfakeDetector] Loading XceptionNet on {DEVICE}...")

# ---- Preprocessing: 299x299, [-1,1] normalisation ----
_transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


class XceptionDetector(nn.Module):
    """XceptionNet backbone + 4-layer Sequential head to match faceforge checkpoint."""
    def __init__(self):
        super().__init__()
        base = timm.create_model('xception', pretrained=False, num_classes=0)  # drop head
        self.backbone = base
        feat_dim = base.num_features   # 2048 for Xception

        # Matches the faceforge custom classifier head:
        #   classifier.0 = Dropout
        #   classifier.1 = Linear(2048 -> 512)
        #   classifier.2 = ReLU
        #   classifier.3 = Dropout
        #   classifier.4 = Linear(512 -> 2)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2),
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


# ---- Load model + weights ----
try:
    model = XceptionDetector()

    ckpt_path = hf_hub_download(
        repo_id="huzaifanasirrr/faceforge-detector",
        filename="detector_best.pth"
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)

    # Checkpoint saves backbone as 'xception.*'; our class wraps it as 'backbone.*'
    remapped = {}
    for k, v in state.items():
        if k.startswith("xception."):
            remapped["backbone." + k[len("xception."):]] = v
        else:
            remapped[k] = v

    missing, unexpected = model.load_state_dict(remapped, strict=False)
    if missing:
        print(f"[DeepfakeDetector] Missing keys: {missing[:4]}")
    if unexpected:
        print(f"[DeepfakeDetector] Unexpected keys: {unexpected[:4]}")

    model.eval().to(DEVICE)
    if DEVICE.type == "cuda":
        model = model.half()

    print("[DeepfakeDetector] XceptionNet (FaceForensics++) ready.")
    MODEL_OK = True
except Exception as e:
    print(f"[DeepfakeDetector] Load failed: {e}")
    model = None
    MODEL_OK = False

if not MODEL_OK:
    raise RuntimeError("Deepfake model failed to load.")


@torch.inference_mode()
def _score_batch(images: list) -> list:
    """Return list of FAKE probabilities. Class 0=REAL, class 1=FAKE."""
    t = torch.stack([_transform(img) for img in images]).to(DEVICE)
    if DEVICE.type == "cuda":
        t = t.half()
    logits = model(t)
    probs = torch.softmax(logits, dim=1)
    return probs[:, 1].cpu().float().tolist()  # FAKE probability


def predict_batch(image_paths: list, batch_size: int = 32) -> list:
    """
    Run deepfake detection on a list of image file paths.
    Returns list of {"path", "real", "fake"}.
    """
    all_images = [Image.open(p).convert("RGB") for p in image_paths]
    all_scores = []

    for i in range(0, len(all_images), batch_size):
        chunk = all_images[i : i + batch_size]
        all_scores.extend(_score_batch(chunk))

    return [
        {
            "path": path,
            "real": round(1.0 - s, 4),
            "fake": round(s, 4),
        }
        for path, s in zip(image_paths, all_scores)
    ]


def predict(image_path: str) -> dict:
    """Single image convenience wrapper."""
    return predict_batch([image_path])[0]
