"""
pipeline.py  (Apple Silicon / MPS compatible)
-----------
All-in-one deepfake detection pipeline:
  Video decode → YOLO face detection (ONNX) → XceptionNet classification

Architecture:
  Thread 1  [reader]       →  frame_q  →
  Thread 2  [yolo_worker]  →  crop_q   →
  Main      [classifier]   →  prints results + final verdict
"""

import av
import cv2
import time
import queue
import platform
import threading
import torch
import numpy as np
import onnxruntime as ort
from deepfake_detector import load_model, get_device


# ═══════════════════════════════════════════════════════════════════════
#  SETTINGS — Tune these for speed vs accuracy
# ═══════════════════════════════════════════════════════════════════════

# ── INPUT ──────────────────────────────────────────────────────────────

VIDEO_PATH = "sa.mp4"
# Path to the input video file.

YOLO_PATH = "yolo_face.onnx"
# Path to the YOLO face-detection ONNX model.

# ── FRAME SAMPLING ────────────────────────────────────────────────────

FRAME_SKIP = 3
# Process every Nth frame. The single biggest speed knob.
#   1  = every frame      (slowest, most thorough — best for short clips)
#   2  = every other frame (2× faster, barely any accuracy loss)
#   3  = every 3rd frame   (3× faster, good default for long videos)
#   5  = every 5th frame   (5× faster, fine for 30fps+ videos)
#   10 = every 10th frame  (10× faster, may miss brief fake segments)
# TIP: For a 30fps video, FRAME_SKIP=3 gives you ~10 samples/sec which
#      is more than enough to catch deepfakes that last >0.3 seconds.

MAX_FRAMES = 0
# Stop after processing this many frames. 0 = process entire video.
# Useful for quick testing: set to 100 to analyze just the first ~3 sec.
#   0   = full video (production)
#   100 = quick test
#   300 = first ~10 seconds at 30fps

# ── YOLO FACE DETECTION ───────────────────────────────────────────────

YOLO_SIZE = 640
# Input resolution for YOLO (square). Directly trades speed ↔ detection.
#   320 = 4× faster than 640, may miss small/distant faces
#   416 = good balance for videos where face fills >15% of frame
#   480 = decent middle ground
#   640 = default, reliable up to ~15 faces per frame  (recommended)
#   960 = slower, needed only if faces are very small in frame
# RULE OF THUMB: if the face is >80px in the video, 320 is enough.

YOLO_CONF = 0.4
# Minimum confidence to accept a YOLO face detection.
#   0.2 = catches more faces but more false positives (chairs, hands, etc.)
#   0.4 = good default — catches most real faces   (recommended)
#   0.6 = strict — only very clear faces
#   0.8 = very strict — may miss angled/occluded faces
# LOWER = more detections (slower, more robust)
# HIGHER = fewer detections (faster, may miss faces)

MIN_FACE_PX = 40
# Minimum face width in pixels (in original video resolution).
# Faces smaller than this are too low-res for XceptionNet to classify
# accurately — skipping them avoids false positives and saves time.
#   20  = accept very small faces (noisy predictions)
#   40  = good default — 40px face → 299px is ~7.5× upscale, still ok
#   80  = strict — only classify faces that are reasonably clear
#   120 = very strict — only large/close-up faces

# ── FACE CROPPING ─────────────────────────────────────────────────────

FACE_PADDING = 0.3
# How much extra context to include around the detected face box.
# Expressed as a fraction of face width/height added on each side.
#   0.0 = tight crop, just the face (misses forehead/chin artifacts)
#   0.2 = slight padding
#   0.3 = recommended — includes hairline, ears, some neck (best accuracy)
#   0.5 = generous padding — includes shoulders (more context but noisier)
#   0.7 = very wide — may include background/other faces
# WHY IT MATTERS: Deepfake artifacts often appear at face boundaries.
#   Too tight → miss boundary artifacts → false negatives.
#   Too loose → background noise confuses the classifier.

# ── XCEPTION CLASSIFICATION ───────────────────────────────────────────

CLASSIFY_SIZE = 299
# XceptionNet input resolution. This is fixed by the model architecture.
# DO NOT CHANGE unless you retrained with a different input size.

CLASSIFY_BATCH = 16
# Number of face crops to classify in one GPU forward pass.
# Larger = better GPU utilization = faster throughput.
# But also = more memory usage and higher latency per batch.
#   1   = frame-by-frame, lowest latency, worst throughput
#   8   = good for real-time display
#   16  = good default for batch processing   (recommended for MPS)
#   32  = great throughput on GPUs with >4GB VRAM
#   64  = maximum throughput on CUDA with >8GB VRAM
# NOTE: On Apple MPS, batches >32 sometimes cause OOM. Start at 16.

# ── PIPELINE BUFFERS ──────────────────────────────────────────────────

FRAME_QUEUE_SIZE = 64
# Max decoded frames waiting for YOLO detection.
# If YOLO is slower than decoding, frames queue up here.
#   16  = low memory, but decoder may stall waiting for YOLO
#   64  = good default — ~2 seconds of buffer at 30fps
#   128 = use if video decoding is bursty

CROP_QUEUE_SIZE = 256
# Max detected face crops waiting for classification.
# If classifier is slower than YOLO, crops queue up here.
#   64  = tight buffer, may stall YOLO
#   256 = good default — holds ~4 classification batches
#   512 = use for very fast YOLO + slow classifier

# ── OUTPUT ─────────────────────────────────────────────────────────────

PRINT_EVERY = 5
# Print result for every Nth classified frame.
#   1 = print every frame (verbose, good for debugging)
#   5 = print every 5th (cleaner output for long videos)
#   0 = suppress per-frame output, only show final verdict

FAKE_THRESHOLD = 0.5
# Threshold for per-frame fake/real decision.
#   0.3 = aggressive — flags more frames as fake (fewer false negatives)
#   0.5 = balanced default
#   0.7 = conservative — only flag high-confidence fakes (fewer false positives)
# This only affects the printed label, not the underlying probabilities.

# ═══════════════════════════════════════════════════════════════════════
#  MODEL INITIALIZATION — No need to edit below this line
# ═══════════════════════════════════════════════════════════════════════

DEVICE = get_device()
print(f"[Pipeline] Using device: {DEVICE}")

# ONNX Runtime provider selection:
#   macOS → CoreMLExecutionProvider (Apple Neural Engine + GPU via Metal)
#   Linux/Windows → CUDAExecutionProvider
print("[YOLO] Loading...")
if platform.system() == "Darwin":
    providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
else:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

sess = ort.InferenceSession(YOLO_PATH, providers=providers)
input_name = sess.get_inputs()[0].name
print(f"[YOLO] Ready. Provider: {sess.get_providers()[0]}")

print("[XCEPTION] Loading...")
model = load_model()
print("[XCEPTION] Ready.")


# ═══════════════════════════════════════════════════════════════════════
#  YOLO PREPROCESSING & POSTPROCESSING
# ═══════════════════════════════════════════════════════════════════════

def letterbox(img, size=YOLO_SIZE):
    """Resize image to square with padding (preserves aspect ratio)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, scale, img.shape[:2]


def preprocess(img):
    """Letterbox + normalize + CHW layout for ONNX input."""
    padded, scale, shape = letterbox(img)
    rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
    rgb = np.transpose(rgb, (2, 0, 1))
    return rgb[np.newaxis], (scale, shape)


def decode(output, meta):
    """
    Parse YOLO ONNX output → best face bounding box.
    YOLOv8 ONNX output: (1, 5, 8400) → squeeze → (5, 8400) → transpose → (8400, 5)
    Columns: [x_center, y_center, width, height, confidence]
    Returns (x1, y1, x2, y2) in original image coords, or None.
    """
    raw = np.squeeze(output[0])           # (5, 8400)
    pred = raw.T                          # (8400, 5)
    boxes = pred[pred[:, 4] > YOLO_CONF]
    if len(boxes) == 0:
        return None

    best = boxes[np.argmax(boxes[:, 4])]
    x, y, w, h = best[:4]
    scale, (H, W) = meta

    # Convert from center-wh to corner coords, unscale from letterbox
    x1 = int((x - w / 2) / scale)
    y1 = int((y - h / 2) / scale)
    x2 = int((x + w / 2) / scale)
    y2 = int((y + h / 2) / scale)

    # Clamp to image bounds
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)

    # Skip faces smaller than MIN_FACE_PX
    if (x2 - x1) < MIN_FACE_PX or (y2 - y1) < MIN_FACE_PX:
        return None

    # Apply padding around the face for better classification context
    face_w, face_h = x2 - x1, y2 - y1
    pad_x = int(face_w * FACE_PADDING)
    pad_y = int(face_h * FACE_PADDING)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(W, x2 + pad_x)
    y2 = min(H, y2 + pad_y)

    return x1, y1, x2, y2


# ═══════════════════════════════════════════════════════════════════════
#  XCEPTION CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def classify_batch(crops):
    """
    Classify a list of BGR face crops as real/fake.
    Pads the batch to CLASSIFY_BATCH size for consistent GPU throughput,
    then returns only the real results (discarding padding).
    """
    real_count = len(crops)

    # Pad batch to fixed size for consistent GPU kernel performance
    if real_count < CLASSIFY_BATCH:
        crops = crops + [crops[-1]] * (CLASSIFY_BATCH - real_count)

    # Resize all crops to 299×299, BGR→RGB
    resized = [cv2.resize(c, (CLASSIFY_SIZE, CLASSIFY_SIZE)) for c in crops]
    batch = np.stack(resized)[:, :, :, ::-1].copy()

    # Normalize to [-1, 1] (XceptionNet training range)
    t = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
    t = (t - 0.5) / 0.5
    t = t.to(DEVICE)

    # float16 only on CUDA — MPS does not support fp16 reliably
    if DEVICE.type == "cuda":
        t = t.half()

    probs = torch.softmax(model(t), dim=1).cpu().numpy()
    return probs[:real_count]


# ═══════════════════════════════════════════════════════════════════════
#  PIPELINE THREADS
# ═══════════════════════════════════════════════════════════════════════

frame_q = queue.Queue(FRAME_QUEUE_SIZE)
crop_q  = queue.Queue(CROP_QUEUE_SIZE)


def reader():
    """
    Thread 1: Decode video frames with PyAV.
    Applies FRAME_SKIP and MAX_FRAMES limits.
    """
    processed = 0
    for i, f in enumerate(av.open(VIDEO_PATH).decode(video=0)):
        # Skip frames based on FRAME_SKIP setting
        if i % FRAME_SKIP != 0:
            continue
        frame_q.put((i, f.to_ndarray(format="bgr24")))
        processed += 1
        if MAX_FRAMES > 0 and processed >= MAX_FRAMES:
            break
    frame_q.put(None)  # Sentinel: signals end of stream


def yolo_worker():
    """
    Thread 2: Run YOLO face detection on each frame.
    Produces cropped face images for classification.
    """
    while True:
        item = frame_q.get()
        if item is None:
            crop_q.put(None)  # Forward sentinel to classifier
            break
        fid, img = item
        inp, meta = preprocess(img)
        outputs = sess.run(None, {input_name: inp})
        box = decode(outputs, meta)
        if box:
            x1, y1, x2, y2 = box
            crop = img[y1:y2, x1:x2]
            if crop.size > 0:
                crop_q.put((fid, crop))


# ═══════════════════════════════════════════════════════════════════════
#  MAIN — CLASSIFIER + AGGREGATION
# ═══════════════════════════════════════════════════════════════════════

def main():
    threading.Thread(target=reader,      daemon=True).start()
    threading.Thread(target=yolo_worker, daemon=True).start()

    pending = []
    results = []       # (frame_id, real_prob, fake_prob)
    start = time.time()
    frame_count = 0

    print(f"\n{'frame':>8}  {'REAL':>8}  {'FAKE':>8}  {'verdict':>8}")
    print("-" * 38)

    while True:
        item = crop_q.get()
        if item is None:
            break
        pending.append(item)

        if len(pending) >= CLASSIFY_BATCH:
            batch = pending[:CLASSIFY_BATCH]
            pending = pending[CLASSIFY_BATCH:]
            crops = [c for _, c in batch]
            preds = classify_batch(crops)
            for (fid, _), p in zip(batch, preds):
                frame_count += 1
                results.append((fid, float(p[0]), float(p[1])))
                verdict = "FAKE" if p[1] >= FAKE_THRESHOLD else "REAL"
                if PRINT_EVERY > 0 and frame_count % PRINT_EVERY == 0:
                    print(f"{fid:>8}  {p[0]:>8.4f}  {p[1]:>8.4f}  {verdict:>8}")

    # Flush remaining frames (< CLASSIFY_BATCH)
    if pending:
        crops = [c for _, c in pending]
        preds = classify_batch(crops)
        for (fid, _), p in zip(pending, preds):
            frame_count += 1
            results.append((fid, float(p[0]), float(p[1])))
            verdict = "FAKE" if p[1] >= FAKE_THRESHOLD else "REAL"
            if PRINT_EVERY > 0 and frame_count % PRINT_EVERY == 0:
                print(f"{fid:>8}  {p[0]:>8.4f}  {p[1]:>8.4f}  {verdict:>8}")

    elapsed = time.time() - start

    # ── FINAL VERDICT ──────────────────────────────────────────────────
    print("\n" + "=" * 50)
    if not results:
        print("  No faces detected in video!")
        print("  Try: lower YOLO_CONF, lower MIN_FACE_PX, or use YOLO_SIZE=640")
    else:
        fake_probs = [r[2] for r in results]
        real_probs = [r[1] for r in results]
        avg_fake = np.mean(fake_probs) * 100
        avg_real = np.mean(real_probs) * 100
        max_fake = np.max(fake_probs) * 100
        fake_frames = sum(1 for p in fake_probs if p >= FAKE_THRESHOLD)
        fake_pct = fake_frames / len(results) * 100

        print(f"  Frames analyzed    : {len(results)}")
        print(f"  Processing time    : {elapsed:.2f}s ({len(results)/elapsed:.1f} faces/sec)")
        print(f"  Avg REAL confidence: {avg_real:.1f}%")
        print(f"  Avg FAKE confidence: {avg_fake:.1f}%")
        print(f"  Peak FAKE score    : {max_fake:.1f}%")
        print(f"  Frames flagged FAKE: {fake_frames}/{len(results)} ({fake_pct:.1f}%)")
        print()

        if avg_fake >= 70:
            print(f"  ██  VERDICT: DEEPFAKE  ({avg_fake:.1f}% avg fake confidence)")
        elif avg_fake >= 50:
            print(f"  ▓▓  VERDICT: LIKELY DEEPFAKE  ({avg_fake:.1f}% avg fake)")
        elif avg_fake >= 30:
            print(f"  ░░  VERDICT: INCONCLUSIVE  (fake={avg_fake:.1f}% / real={avg_real:.1f}%)")
        else:
            print(f"  ✓✓  VERDICT: AUTHENTIC  ({avg_real:.1f}% avg real confidence)")

    print("=" * 50)


if __name__ == "__main__":
    main()