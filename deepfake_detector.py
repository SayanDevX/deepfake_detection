"""
deepfake_detector.py
--------------------
XceptionNet-based deepfake classifier.
- Supports CUDA (NVIDIA), MPS (Apple Silicon M-series), and CPU automatically.
- .half() (float16) is only applied on CUDA — MPS does not support float16 inference reliably.
- Downloads weights from HuggingFace on first run (~200MB, cached afterward).

Exposes:
    load_model()      -> XceptionDetector (eval mode, on best available device)
    predict_batch()   -> list of {"path", "real", "fake"} dicts
"""

import torch
import torch.nn as nn
import timm
import cv2
import numpy as np
from huggingface_hub import hf_hub_download


def get_device() -> torch.device:
    """
    Returns the best available device.
    Priority: cuda (NVIDIA) > mps (Apple Silicon) > cpu
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()
print(f"[deepfake_detector] Using device: {DEVICE}")


class XceptionDetector(nn.Module):
    def __init__(self):
        super().__init__()
        base = timm.create_model('xception', pretrained=False, num_classes=0)
        self.backbone   = base
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(base.num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def load_model() -> XceptionDetector:
    """
    Downloads weights from HuggingFace (cached after first run) and returns
    the model in eval mode on the best available device.

    NOTE: float16 (.half()) is only used on CUDA.
          MPS (Apple Silicon) does not reliably support float16 inference,
          so we keep float32 there.
    """
    model = XceptionDetector()

    ckpt_path = hf_hub_download(
        "huzaifanasirrr/faceforge-detector",
        "detector_best.pth"
    )
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)

    remapped = {
        ("backbone." + k[len("xception."):]) if k.startswith("xception.") else k: v
        for k, v in state.items()
    }
    model.load_state_dict(remapped, strict=False)
    model.eval().to(DEVICE)

    # float16 only on CUDA — not supported well on MPS or CPU
    if DEVICE.type == "cuda":
        model = model.half()

    return model


@torch.inference_mode()
def predict_batch(image_paths: list, batch_size: int = 32) -> list:
    """
    Runs inference on a list of image file paths.

    Returns a list of dicts: [{"path": str, "real": float, "fake": float}, ...]
    """
    model = load_model()
    results = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        imgs = []
        valid_paths = []

        for p in batch_paths:
            img = cv2.imread(p)
            if img is None:
                continue
            img = cv2.resize(img, (299, 299))
            imgs.append(img)
            valid_paths.append(p)

        if not imgs:
            continue

        # BGR -> RGB, normalise to [-1, 1]
        batch = np.stack(imgs)[:, :, :, ::-1].copy()
        t = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
        t = (t - 0.5) / 0.5
        t = t.to(DEVICE)

        # Only cast to half on CUDA
        if DEVICE.type == "cuda":
            t = t.half()

        probs = torch.softmax(model(t), dim=1).cpu().numpy()

        for path, p in zip(valid_paths, probs):
            results.append({"path": path, "real": float(p[0]), "fake": float(p[1])})

    return results