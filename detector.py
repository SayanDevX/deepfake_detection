"""
detector.py  (YOLOv8-face edition — Apple Silicon / MPS compatible)
-----------
Supports CUDA (NVIDIA), MPS (Apple Silicon M-series), and CPU automatically.
Same init_detector / detect_faces interface — no changes needed in extractor.py.
"""

import torch
from ultralytics import YOLO

_model  = None
_device = None


def _get_device(use_gpu: bool) -> str:
    """
    Returns the best available device string for PyTorch / Ultralytics.
    Priority: cuda > mps (Apple Silicon) > cpu
    """
    if not use_gpu:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    # MPS is Apple's Metal Performance Shaders backend (M1/M2/M3/M4/M5)
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def init_detector(use_gpu=True, det_size=(299, 299)):
    global _model, _device
    _device = _get_device(use_gpu)
    print(f"[Detector] Loading YOLOv8-face on {_device}...")
    _model = YOLO("yolov8n-face.pt")
    _model.to(_device)
    print(f"[Detector] YOLOv8-face ready on {_device}.")


def detect_faces(image, conf=0.4):
    """
    image   : BGR numpy array
    returns : list of bbox arrays [x1, y1, x2, y2, conf, cls]
              sorted by confidence descending (best face first)
    """
    global _model
    if _model is None:
        init_detector()

    results = _model(image, verbose=False, conf=conf)[0]
    if results.boxes is None or len(results.boxes) == 0:
        return []

    boxes = results.boxes.data.cpu().numpy()   # (N,6): x1,y1,x2,y2,conf,cls
    boxes = boxes[boxes[:, 4].argsort()[::-1]] # sort by confidence descending
    return boxes