"""
pipeline.py
-----------
All-in-one: reads video, detects faces, classifies deepfake per frame.
Run: python pipeline.py

Architecture (3-stage):
  Stage 1: PyAV background thread decodes frames into queue
  Stage 2: ThreadPoolExecutor runs InsightFace (ONNX) concurrently — avoids CUDA context
            conflict with PyTorch. Crops are collected into a batch queue.
  Stage 3: Main thread runs XceptionNet (PyTorch) on batches of crops.
"""

import av
import cv2
import os
import sys
import time
import queue
import threading
import torch
import torch.nn as nn
import timm
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from torchvision import transforms
from huggingface_hub import hf_hub_download

# ---- SETTINGS ----
VIDEO_PATH      = "sa.mp4"
SAVE_FACES      = True     # Save cropped faces to disk
OUTPUT_PATH     = "aligned faces"
SAVE_PER        = 3           # Process every Nth frame
DETECT_HEIGHT   = 480         # Downscale for InsightFace
OUTPUT_SIZE     = 4096        # Crop size (also fed to XceptionNet)
DETECT_WORKERS  = 8           # InsightFace threads (keeps ONNX in workers = stable)
CLASSIFY_BATCH  = 16          # XceptionNet batch size
FAKE_THRESHOLD  = 0.5
PREFETCH_SIZE   = 256         # Frame buffer
# ------------------

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

if SAVE_FACES:
    import shutil
    if os.path.exists(OUTPUT_PATH): shutil.rmtree(OUTPUT_PATH)
    os.makedirs(OUTPUT_PATH)

# ---- Load InsightFace (ONNX - will run in thread workers) ----
from detector import detect_faces
from aligner import PADDING_RATIO

# ---- Load XceptionNet (PyTorch — runs in main thread) ----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Loading XceptionNet deepfake detector on {DEVICE}...")

class XceptionDetector(nn.Module):
    def __init__(self):
        super().__init__()
        base = timm.create_model('xception', pretrained=False, num_classes=0)
        self.backbone = base
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(base.num_features, 512),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 2),
        )
    def forward(self, x): return self.classifier(self.backbone(x))

df_model = XceptionDetector()
ckpt_path = hf_hub_download(repo_id="huzaifanasirrr/faceforge-detector", filename="detector_best.pth")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
state = ckpt.get("model_state_dict", ckpt)
remapped = {"backbone." + k[len("xception."):] if k.startswith("xception.") else k: v for k, v in state.items()}
df_model.load_state_dict(remapped, strict=False)
df_model.eval().to(DEVICE)
if DEVICE.type == "cuda": df_model = df_model.half()
print("XceptionNet ready.")

df_transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

@torch.inference_mode()
def classify_batch(crop_list_bgr):
    """List of BGR numpy arrays -> list of (real, fake) floats."""
    imgs = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crop_list_bgr]
    t = torch.stack([df_transform(i) for i in imgs]).to(DEVICE)
    if DEVICE.type == "cuda": t = t.half()
    probs = torch.softmax(df_model(t), dim=1).cpu().float()
    return [(float(p[0]), float(p[1])) for p in probs]

# ---- Probe video (use PyAV for raw unrotated dims; cv2 for rotation tag) ----
_pav = av.open(VIDEO_PATH)
_pvs = _pav.streams.video[0]
W = _pvs.width   # raw unrotated width (e.g. 3840 for landscape-stored portrait)
H = _pvs.height  # raw unrotated height (e.g. 2160)
_pav.close()

_probe = cv2.VideoCapture(VIDEO_PATH)
rotate_deg = int(_probe.get(cv2.CAP_PROP_ORIENTATION_META))
_probe.release()

# Swap AFTER getting raw dims — gives us true portrait W×H after rotation
ROTATE_CODE = {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}.get(rotate_deg)
if rotate_deg in (90, 270): W, H = H, W
dscale = DETECT_HEIGHT / H
dw = int(W * dscale)

print(f"\nVideo: {W}x{H} | rotation={rotate_deg}deg | detect at {dw}x{DETECT_HEIGHT}")
print(f"{'Frame':>6}  {'Real':>7}  {'Fake':>7}  Verdict")
print("-" * 38)

# ---- Stage 1: PyAV async reader ----
frame_queue  = queue.Queue(maxsize=PREFETCH_SIZE)
crop_queue   = queue.Queue()   # (frame_id, crop_bgr)

def _reader():
    container = av.open(VIDEO_PATH)
    vs = container.streams.video[0]
    vs.codec_context.thread_type = "AUTO"
    vs.codec_context.thread_count = 0
    for i, frame in enumerate(container.decode(vs)):
        if i % SAVE_PER == 0:
            bgr = frame.to_ndarray(format='bgr24')
            if ROTATE_CODE is not None: bgr = cv2.rotate(bgr, ROTATE_CODE)
            det = cv2.resize(bgr, (dw, DETECT_HEIGHT), interpolation=cv2.INTER_LINEAR)
            frame_queue.put((i, bgr, det))
    frame_queue.put(None)
    container.close()

threading.Thread(target=_reader, daemon=True).start()

# ---- Stage 2: InsightFace workers produce crops ----
def _detect_worker(item):
    """Run in thread pool — ONNX stays in worker threads, not main thread."""
    frame_id, bgr, det_img = item
    faces = detect_faces(det_img)
    if not faces: return None
    face_obj = faces[0]
    bx1 = int(face_obj.bbox[0] / dscale); by1 = int(face_obj.bbox[1] / dscale)
    bx2 = int(face_obj.bbox[2] / dscale); by2 = int(face_obj.bbox[3] / dscale)
    fw = bx2 - bx1; fh = by2 - by1
    px = int(fw * PADDING_RATIO); py = int(fh * PADDING_RATIO)
    x1 = max(bx1-px,0); x2 = min(bx2+px,W)
    y1 = max(by1-py,0); y2 = min(by2+py,H)
    crop = bgr[y1:y2, x1:x2]
    if crop.shape[0] == 0 or crop.shape[1] == 0: return None
    return (frame_id, cv2.resize(crop, (OUTPUT_SIZE, OUTPUT_SIZE)))

# ---- Producer: feed frames to detect pool, collect crops for classifier ----
save_pool  = ThreadPoolExecutor(max_workers=4)
results    = []
saved      = 0
total_frames = 0
start      = time.time()

pending_crops = []   # [(frame_id, crop_bgr)]

def _flush_batch(batch):
    """Classify a batch with XceptionNet and print results."""
    global saved
    crops = [c for _, c in batch]
    preds = classify_batch(crops)
    for (fid, crop), (real_p, fake_p) in zip(batch, preds):
        verdict = "[FAKE]" if fake_p >= FAKE_THRESHOLD else "[REAL]"
        print(f"{fid:>6}  {real_p*100:>6.1f}%  {fake_p*100:>6.1f}%  {verdict}")
        results.append((fid, real_p, fake_p))
        if SAVE_FACES:
            out_path = os.path.join(OUTPUT_PATH, f"face_{fid:05d}.png")
            save_pool.submit(cv2.imwrite, out_path, crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        saved += 1

with ThreadPoolExecutor(max_workers=DETECT_WORKERS) as det_pool:
    futures = {}
    done    = False

    while True:
        # Drain the frame queue into the detect pool
        try:
            item = frame_queue.get(timeout=0.05)
            if item is None:
                done = True
            else:
                total_frames += 1
                fut = det_pool.submit(_detect_worker, item)
                futures[fut] = item[0]  # store frame_id
        except queue.Empty:
            pass

        # Collect finished detections
        finished = [f for f in list(futures) if f.done()]
        for f in finished:
            del futures[f]
            result = f.result()
            if result is not None:
                pending_crops.append(result)

        # Flush full batches to XceptionNet
        while len(pending_crops) >= CLASSIFY_BATCH:
            _flush_batch(pending_crops[:CLASSIFY_BATCH])
            pending_crops = pending_crops[CLASSIFY_BATCH:]

        if done and not futures:
            break

    # Flush remaining crops
    if pending_crops:
        _flush_batch(pending_crops)

save_pool.shutdown(wait=True)

# ---- Aggregate verdict ----
elapsed = time.time() - start
if results:
    avg_real = np.mean([r[1] for r in results]) * 100
    avg_fake = np.mean([r[2] for r in results]) * 100
    fake_n   = sum(1 for _,_,f in results if f >= FAKE_THRESHOLD)
    real_n   = len(results) - fake_n

    if avg_fake >= 70:   verdict = f"!!! LIKELY DEEPFAKE !!!  ({avg_fake:.1f}% confidence)"
    elif avg_fake >= 50: verdict = f"!  PROBABLY DEEPFAKE  !  ({avg_fake:.1f}% confidence)"
    elif avg_fake >= 30: verdict = f"?  INCONCLUSIVE  ?  (FAKE {avg_fake:.1f}% / REAL {avg_real:.1f}%)"
    else:                verdict = f"*** LIKELY REAL ***  ({avg_real:.1f}% confidence)"

    print()
    print("=" * 52)
    print(f"  Frames processed  : {total_frames}")
    print(f"  Faces detected    : {len(results)}  ({len(results)/total_frames*100:.0f}% hit rate)")
    print(f"  Flagged REAL      : {real_n}  ({real_n/len(results)*100:.1f}%)")
    print(f"  Flagged FAKE      : {fake_n}  ({fake_n/len(results)*100:.1f}%)")
    print(f"  Avg REAL          : {avg_real:.1f}%")
    print(f"  Avg FAKE          : {avg_fake:.1f}%")
    print()
    print(f"  FINAL VERDICT: {verdict}")
    print("=" * 52)
    print(f"\n  Time: {elapsed:.1f}s  |  {len(results)/elapsed:.1f} faces/s")
else:
    print("\nNo faces detected.")
