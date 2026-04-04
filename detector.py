"""
detector.py  (YOLOv8-face edition)
-----------
Replaces InsightFace (CPU ONNX) with YOLOv8-face (GPU).
Kept the same init_detector / detect_faces interface so extractor.py
still works without changes.

For pipeline.py, batched inference is handled directly via yolo_model()
in _detect_worker_batch — this file is used by extractor.py only.
"""

import torch
import numpy as np
from ultralytics import YOLO

_model  = None
_device = None


def init_detector(use_gpu=True, det_size=(299, 299)):
    global _model, _device
    _device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
    print(f"[Detector] Loading YOLOv8-face on {_device}...")
    _model = YOLO("yolov8n-face.pt")
    _model.to(_device)
    print(f"[Detector] YOLOv8-face ready.")


def detect_faces(image, conf=0.4):
    """
    image : BGR numpy array (same interface as old InsightFace version)
    returns: list of bbox arrays [x1, y1, x2, y2, conf, cls]
             sorted by confidence descending (best face first)
    """
    global _model
    if _model is None:
        init_detector()

    results = _model(image, verbose=False, conf=conf)[0]

    if results.boxes is None or len(results.boxes) == 0:
        return []

    boxes = results.boxes.data.cpu().numpy()    # (N,6): x1,y1,x2,y2,conf,cls
    boxes = boxes[boxes[:, 4].argsort()[::-1]]  # sort by confidence descending
    return boxes