import torch
import cv2
from insightface.app import FaceAnalysis

app = None
current_ctx = None
current_det_size = None

def init_detector(use_gpu=True, det_size=(640, 640)):
    global app, current_ctx, current_det_size
    
    ctx_id = 0 if (use_gpu and torch.cuda.is_available()) else -1
    
    # Only reinitialize if settings changed or app is None
    if app is None or ctx_id != current_ctx or det_size != current_det_size:
        print(f"[Detector] Initializing InsightFace: ctx_id={ctx_id}, det_size={det_size}")
        app = FaceAnalysis(
            name="buffalo_sc",
            allowed_modules=["detection"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        )
        app.prepare(ctx_id=ctx_id, det_size=det_size)
        current_ctx = ctx_id
        current_det_size = det_size

def detect_faces(image):
    """
    image: BGR image (OpenCV)
    returns: list of Face objects
    """
    if app is None:
        init_detector() # fallback default
    faces = app.get(image)
    return faces