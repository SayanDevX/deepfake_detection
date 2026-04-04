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

import os
import av
import cv2
import time
import queue
import shutil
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

VIDEO_PATH = "sw.mp4"
# Path to the input video file.

YOLO_PATH = "yolo_face.onnx"
# Path to the YOLO face-detection ONNX model.

# ── FRAME SAMPLING ────────────────────────────────────────────────────

FRAME_SKIP = 5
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

YOLO_SIZE = 320
# Input resolution for YOLO (square). Directly trades speed ↔ detection.
#   320 = fastest — 4× fewer pixels than 640. works great when face is
#         prominent in frame (>10% of frame area). USE THIS FOR SPEED.
#   416 = good balance for videos where face fills >15% of frame
#   480 = decent middle ground
#   640 = most reliable, catches small/distant faces  (recommended for accuracy)
# RULE OF THUMB: if the face is >80px in the video, 320 is enough.

YOLO_CONF = 0.55
# Minimum confidence to accept a YOLO face detection.
#   0.2 = catches more faces but more false positives (chairs, hands, etc.)
#   0.4 = good default — catches most real faces   (recommended)
#   0.6 = strict — only very clear faces
#   0.8 = very strict — may miss angled/occluded faces
# LOWER = more detections (slower, more robust)
# HIGHER = fewer detections (faster, may miss faces)

MIN_FACE_PX = 30
# Minimum face size in pixels (after YOLO detection, in YOLO_SIZE coords).
# Faces smaller than this are too low-res for XceptionNet to classify well.
#   20  = accept small faces (noisy predictions)
#   30  = good default
#   50  = strict — only classify reasonably clear faces

MIN_CROP_PX = 100
# Minimum face crop size in ORIGINAL image pixels (after unscale).
# Crops smaller than this are too blurry when upscaled to 299×299,
# causing noisy 50/50 predictions that drag down overall accuracy.
#   40  = lenient — accepts small faces (noisier results)
#   60  = good default — rejects very small faces
#   100 = strict — only large, clear faces

# ── FACE CROPPING ─────────────────────────────────────────────────────

FACE_PADDING = 0.15
# Extra padding around the YOLO-detected face box (fraction of face size).
# Adds context around face boundary where deepfake artifacts appear.
#   0.0 = use YOLO bbox as-is (tight crop)
#   0.15 = slight padding — includes hairline/chin boundary (recommended)
#   0.3 = generous padding (may include too much background)
#   0.3 = add 30% padding (may include too much background)
# CHECK: Set SAVE_FACES=True to see exactly what XceptionNet receives.

# ── XCEPTION CLASSIFICATION ───────────────────────────────────────────

CLASSIFY_SIZE = 299
# XceptionNet input resolution. Fixed by model architecture. DO NOT CHANGE.

CLASSIFY_BATCH = 32
# Number of face crops to classify in one GPU forward pass.
# Larger = better GPU utilization, but more memory + latency per batch.
#   4   = low memory, good if you have few faces per batch
#   8   = good for real-time display
#   16  = good default for MPS (Apple Silicon)
#   32  = great throughput on CUDA with >4GB VRAM
#   64  = max throughput on CUDA with >8GB VRAM

# ── PIPELINE BUFFERS ──────────────────────────────────────────────────

FRAME_QUEUE_SIZE = 128
# Max decoded frames buffered before YOLO. Higher = smoother throughput.

CROP_QUEUE_SIZE = 256
# Max face crops buffered before classification.

# ── DEBUG & OUTPUT ────────────────────────────────────────────────────

SAVE_FACES = False
# Save every face crop that goes to XceptionNet for inspection.
# Crops are saved to SAVE_FACES_DIR as face_XXXXX.jpg
# SET TO False IN PRODUCTION — disk I/O slows the pipeline slightly.

SAVE_FACES_DIR = "debug_faces"
# Directory where face crops are saved when SAVE_FACES=True.
# Will be CLEARED at the start of each run.

PRINT_EVERY = 50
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
#  MODEL INITIALIZATION
# ═══════════════════════════════════════════════════════════════════════

DEVICE = get_device()
print(f"[Pipeline] Using device: {DEVICE}")

# ONNX Runtime provider selection
print("[YOLO] Loading...")
if platform.system() == "Darwin":
    providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
else:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

sess = ort.InferenceSession(YOLO_PATH, providers=providers)
input_name = sess.get_inputs()[0].name
print(f"[YOLO] Ready  |  Provider: {sess.get_providers()[0]}  |  Input: {YOLO_SIZE}×{YOLO_SIZE}")

print("[XCEPTION] Loading...")
model = load_model()
print("[XCEPTION] Ready.")

# Prepare debug output dir
if SAVE_FACES:
    if os.path.exists(SAVE_FACES_DIR):
        shutil.rmtree(SAVE_FACES_DIR)
    os.makedirs(SAVE_FACES_DIR)
    print(f"[DEBUG] Saving face crops to '{SAVE_FACES_DIR}/'")


# ═══════════════════════════════════════════════════════════════════════
#  YOLO PREPROCESSING & POSTPROCESSING
# ═══════════════════════════════════════════════════════════════════════

def letterbox(img, size=YOLO_SIZE):
    """Resize image to square with letterbox padding (preserves aspect ratio)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, scale, img.shape[:2]


def preprocess(img):
    """Letterbox + normalize + CHW layout for ONNX input."""
    padded, scale, shape = letterbox(img)
    rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
    rgb = np.transpose(rgb, (2, 0, 1))
    return rgb[np.newaxis], (scale, shape)


def _iou(b1, b2):
    """Compute Intersection over Union between two (x1,y1,x2,y2) boxes."""
    ix1 = max(b1[0], b2[0]);  iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]);  iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)


NMS_IOU = 0.5
# NMS IoU threshold — boxes overlapping more than this are considered
# duplicates and the lower-confidence one is removed.
#   0.3 = strict — aggressively removes nearby boxes (may drop real faces)
#   0.5 = good default — keeps distinct faces, removes clear duplicates
#   0.7 = loose — keeps more overlapping boxes


def decode_all(output, meta):
    """
    Parse YOLO ONNX output → ALL face bounding boxes above YOLO_CONF.
    Applies NMS to remove duplicate detections of the same face.
    YOLOv8 output: (1, 5, N) → squeeze → (5, N) → transpose → (N, 5)
    Columns: [x_center, y_center, width, height, confidence]
    Returns list of (x1, y1, x2, y2) in original image coords.
    """
    raw = np.squeeze(output[0])           # (5, N)
    pred = raw.T                          # (N, 5)
    boxes = pred[pred[:, 4] > YOLO_CONF]
    if len(boxes) == 0:
        return []

    # Sort by confidence descending (best face first)
    boxes = boxes[boxes[:, 4].argsort()[::-1]]

    scale, (H, W) = meta
    candidates = []

    for box in boxes:
        x, y, w, h = box[:4]

        # Skip tiny faces (in YOLO-resolution pixels)
        if w < MIN_FACE_PX or h < MIN_FACE_PX:
            continue

        # Convert center-wh → corner coords, unscale from letterbox to original
        x1 = int((x - w / 2) / scale)
        y1 = int((y - h / 2) / scale)
        x2 = int((x + w / 2) / scale)
        y2 = int((y + h / 2) / scale)

        # Clamp to image bounds (before NMS, so IoU is computed on real coords)
        b = (max(0, x1), max(0, y1), min(W, x2), min(H, y2))
        candidates.append(b)

    # ── NMS: remove overlapping duplicate detections ──
    kept = []
    for b in candidates:
        is_dup = False
        for k in kept:
            if _iou(b, k) > NMS_IOU:
                is_dup = True
                break
        if not is_dup:
            kept.append(b)

    # Apply optional padding AFTER NMS (so padding doesn't inflate IoU)
    results = []
    for (x1, y1, x2, y2) in kept:
        if FACE_PADDING > 0:
            fw, fh = x2 - x1, y2 - y1
            px, py = int(fw * FACE_PADDING), int(fh * FACE_PADDING)
            x1 = max(0, x1 - px);  y1 = max(0, y1 - py)
            x2 = min(W, x2 + px);  y2 = min(H, y2 + py)
        results.append((x1, y1, x2, y2))

    return results


# ═══════════════════════════════════════════════════════════════════════
#  XCEPTION CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def classify_batch(crops):
    """
    Classify a list of BGR face crops as real/fake.
    Runs exactly len(crops) images — no wasteful padding.
    """
    # Resize all crops to 299×299 using CUBIC interpolation (better quality)
    resized = [cv2.resize(c, (CLASSIFY_SIZE, CLASSIFY_SIZE),
                          interpolation=cv2.INTER_CUBIC) for c in crops]
    batch = np.stack(resized)[:, :, :, ::-1].copy()

    # Normalize to [-1, 1] (XceptionNet training range)
    t = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
    t = (t - 0.5) / 0.5
    t = t.to(DEVICE)

    # float16 only on CUDA — MPS does not support fp16 reliably
    if DEVICE.type == "cuda":
        t = t.half()

    probs = torch.softmax(model(t), dim=1).cpu().numpy()
    return probs


# ═══════════════════════════════════════════════════════════════════════
#  PIPELINE THREADS
# ═══════════════════════════════════════════════════════════════════════

frame_q = queue.Queue(FRAME_QUEUE_SIZE)
crop_q  = queue.Queue(CROP_QUEUE_SIZE)


def reader():
    """Thread 1: Decode video frames with PyAV. Applies FRAME_SKIP + rotation."""
    # Detect rotation metadata (PyAV decodes raw — doesn't auto-rotate)
    probe = cv2.VideoCapture(VIDEO_PATH)
    rotate_deg = int(probe.get(cv2.CAP_PROP_ORIENTATION_META))
    probe.release()
    ROTATE_CODE = {
        90:  cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }.get(rotate_deg)
    if rotate_deg:
        print(f"[Video] Rotation metadata: {rotate_deg}° — applying correction")

    processed = 0
    container = av.open(VIDEO_PATH)
    stream = container.streams.video[0]
    stream.codec_context.thread_type = "AUTO"
    stream.codec_context.thread_count = 0       # use all CPU cores for decode
    for i, f in enumerate(container.decode(stream)):
        if i % FRAME_SKIP != 0:
            continue
        bgr = f.to_ndarray(format="bgr24")
        if ROTATE_CODE is not None:
            bgr = cv2.rotate(bgr, ROTATE_CODE)
        frame_q.put((i, bgr))
        processed += 1
        if MAX_FRAMES > 0 and processed >= MAX_FRAMES:
            break
    frame_q.put(None)
    container.close()


def make_square_crop(img, x1, y1, x2, y2):
    """
    Crop a face region from img and make it SQUARE by padding the shorter
    dimension with edge pixels. This prevents distortion when the crop is
    later resized to 299×299 for XceptionNet.
    """
    H, W = img.shape[:2]
    crop_w, crop_h = x2 - x1, y2 - y1

    # Make the bbox square by expanding the shorter side
    if crop_w > crop_h:
        diff = crop_w - crop_h
        y1 = max(0, y1 - diff // 2)
        y2 = min(H, y1 + crop_w)
        # Re-adjust if we hit the boundary
        if y2 - y1 < crop_w:
            y1 = max(0, y2 - crop_w)
    elif crop_h > crop_w:
        diff = crop_h - crop_w
        x1 = max(0, x1 - diff // 2)
        x2 = min(W, x1 + crop_h)
        if x2 - x1 < crop_h:
            x1 = max(0, x2 - crop_h)

    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def yolo_worker():
    """
    Thread 2: YOLO face detection → square-crop ALL faces → push to queue.
    Detects every face in each frame (not just the best one).
    Skips crops smaller than MIN_CROP_PX (too blurry when upscaled to 299).
    """
    while True:
        item = frame_q.get()
        if item is None:
            crop_q.put(None)
            break
        fid, img = item
        inp, meta = preprocess(img)
        outputs = sess.run(None, {input_name: inp})
        faces = decode_all(outputs, meta)
        for face_idx, (x1, y1, x2, y2) in enumerate(faces):
            # Skip faces too small in original resolution
            if (x2 - x1) < MIN_CROP_PX or (y2 - y1) < MIN_CROP_PX:
                continue
            crop = make_square_crop(img, x1, y1, x2, y2)
            if crop is not None:
                crop_q.put((fid, face_idx, crop))


# ═══════════════════════════════════════════════════════════════════════
#  MAIN — CLASSIFIER + AGGREGATION
# ═══════════════════════════════════════════════════════════════════════

def process_batch(batch, results, frame_count):
    """Classify a batch of (fid, face_idx, crop) tuples and accumulate results."""
    crops = [c for _, _, c in batch]
    preds = classify_batch(crops)
    for (fid, face_idx, crop), p in zip(batch, preds):
        frame_count += 1
        results.append((fid, face_idx, float(p[0]), float(p[1])))
        verdict = "FAKE" if p[1] >= FAKE_THRESHOLD else "REAL"

        # Save face crop for inspection
        if SAVE_FACES:
            tag = "FAKE" if p[1] >= FAKE_THRESHOLD else "REAL"
            path = os.path.join(SAVE_FACES_DIR,
                                f"f{fid:05d}_face{face_idx}_{tag}_{p[1]:.2f}.jpg")
            cv2.imwrite(path, cv2.resize(crop, (CLASSIFY_SIZE, CLASSIFY_SIZE)))

        if PRINT_EVERY > 0 and frame_count % PRINT_EVERY == 0:
            print(f"{fid:>8}.{face_idx}  {p[0]:>7.4f}  {p[1]:>7.4f}  {verdict:>8}")
    return frame_count


def main():
    threading.Thread(target=reader,      daemon=True).start()
    threading.Thread(target=yolo_worker, daemon=True).start()

    pending = []
    results = []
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
            frame_count = process_batch(batch, results, frame_count)

    # Flush remaining (run actual size, no padding waste)
    if pending:
        frame_count = process_batch(pending, results, frame_count)

    elapsed = time.time() - start

    # ── FINAL VERDICT ──────────────────────────────────────────────────
    print("\n" + "=" * 50)
    if not results:
        print("  No faces detected in video!")
        print("  Try: lower YOLO_CONF, lower MIN_FACE_PX, or increase YOLO_SIZE")
    else:
        fake_probs = np.array([r[3] for r in results])
        real_probs = np.array([r[2] for r in results])

        # Confidence-weighted average: frames the model is CERTAIN about
        # (close to 0% or 100%) count more than uncertain 50/50 frames.
        # Weight = distance from 0.5 → certain frames dominate the average.
        certainty = np.abs(real_probs - 0.5) + 0.1   # +0.1 floor so nothing is zero
        w_avg_real = np.average(real_probs, weights=certainty) * 100
        w_avg_fake = np.average(fake_probs, weights=certainty) * 100

        # Also keep simple average for reference
        avg_real = np.mean(real_probs) * 100
        avg_fake = np.mean(fake_probs) * 100
        max_fake = np.max(fake_probs) * 100
        fake_frames = int(np.sum(fake_probs >= FAKE_THRESHOLD))
        fake_pct = fake_frames / len(results) * 100

        print(f"  Frames analyzed     : {len(results)}")
        print(f"  Processing time     : {elapsed:.2f}s ({len(results)/elapsed:.1f} faces/sec)")
        print(f"  Avg REAL confidence : {avg_real:.1f}%  (weighted: {w_avg_real:.1f}%)")
        print(f"  Avg FAKE confidence : {avg_fake:.1f}%  (weighted: {w_avg_fake:.1f}%)")
        print(f"  Peak FAKE score     : {max_fake:.1f}%")
        print(f"  Frames flagged FAKE : {fake_frames}/{len(results)} ({fake_pct:.1f}%)")
        print()

        # Use weighted average for verdict (more reliable than simple avg)
        if w_avg_fake >= 70:
            print(f"  ██  VERDICT: DEEPFAKE  ({w_avg_fake:.1f}% weighted fake confidence)")
        elif w_avg_fake >= 50:
            print(f"  ▓▓  VERDICT: LIKELY DEEPFAKE  ({w_avg_fake:.1f}% weighted fake)")
        elif w_avg_fake >= 25:
            print(f"  ░░  VERDICT: SUSPICIOUS  (fake={w_avg_fake:.1f}% / real={w_avg_real:.1f}%)")
        else:
            print(f"  ✓✓  VERDICT: AUTHENTIC  ({w_avg_real:.1f}% weighted real confidence)")

        if SAVE_FACES:
            print(f"\n  Face crops saved to: {SAVE_FACES_DIR}/")

    print("=" * 50)


if __name__ == "__main__":
    main()