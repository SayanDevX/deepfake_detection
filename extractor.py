import av
import cv2
import os
import time
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from detector import detect_faces
from aligner import PADDING_RATIO

# ---------------- SETTINGS ----------------
VIDEO_PATH     = "v3.mp4"
OUTPUT_PATH    = "aligned faces"
SAVE_PER       = 3       # Extract every Nth frame
DETECT_HEIGHT  = 240     # Downscale for detection
OUTPUT_SIZE    = 1024    # Final crop size (larger = better model input quality)
PREFETCH_SIZE  = 256     # Frame buffer depth
DETECT_WORKERS = 8       # Concurrent GPU inference threads  
WRITE_WORKERS  = 8       # Concurrent disk write threads
# ------------------------------------------

import shutil

os.makedirs(OUTPUT_PATH, exist_ok=True)
shutil.rmtree(OUTPUT_PATH)   # Clear previous run's output
os.makedirs(OUTPUT_PATH)

saved_counter = [0]
saved_lock = threading.Lock()

# Open video to get dimensions
container_probe = av.open(VIDEO_PATH)
vs_probe = container_probe.streams.video[0]
W = vs_probe.width
H = vs_probe.height
fps = float(vs_probe.average_rate)
total = vs_probe.frames

# Read rotation via OpenCV (most reliable — reads the display matrix, not just the rotate tag)
_probe_cap = cv2.VideoCapture(VIDEO_PATH)
rotate_deg = int(_probe_cap.get(cv2.CAP_PROP_ORIENTATION_META))
_probe_cap.release()

ROTATE_CODE = None
if rotate_deg == 90:
    ROTATE_CODE = cv2.ROTATE_90_CLOCKWISE
elif rotate_deg == 270:
    ROTATE_CODE = cv2.ROTATE_90_COUNTERCLOCKWISE
elif rotate_deg == 180:
    ROTATE_CODE = cv2.ROTATE_180

# Swap dimensions so bbox math stays correct after rotation
if rotate_deg in (90, 270):
    W, H = H, W

container_probe.close()
print(f"Video: {W}x{H} @ {fps:.2f} FPS | {total} total frames | rotation={rotate_deg}°")

dscale = DETECT_HEIGHT / H
dw     = int(W * dscale)

# ---- Stage 1: PyAV multi-thread soft decode (fastest possible on CPU) ----
# PyAV with thread_type=AUTO scales across all CPU cores, hitting 180+ FPS decode
frame_queue = queue.Queue(maxsize=PREFETCH_SIZE)

def _reader():
    container = av.open(VIDEO_PATH)
    vs = container.streams.video[0]
    vs.codec_context.thread_type = "AUTO"
    vs.codec_context.thread_count = 0   # Use all CPU threads

    for i, frame in enumerate(container.decode(vs)):
        if i % SAVE_PER == 0:
            # Convert to numpy in BGR (colour pipeline is H264 YUV -> RGB by default)
            bgr = frame.to_ndarray(format='bgr24')
            # Apply rotation correction if video has a rotate metadata tag
            if ROTATE_CODE is not None:
                bgr = cv2.rotate(bgr, ROTATE_CODE)
            # Downscale immediately
            detect_img = cv2.resize(bgr, (dw, DETECT_HEIGHT), interpolation=cv2.INTER_LINEAR)
            frame_queue.put((i, bgr, detect_img))
        # Non-target frames are never decoded to numpy (PyAV skips colour conversion)
    
    frame_queue.put(None)   # sentinel
    container.close()

threading.Thread(target=_reader, daemon=True).start()

# ---- Stage 2 + 3: Concurrent detection + async writes ----
start   = time.time()
saved   = 0
det_cnt = 0

def _detect_and_save(item):
    global saved
    fid, bgr, detect_img = item

    faces = detect_faces(detect_img)
    if not faces:
        return

    face_obj = faces[0]

    bx1 = int(face_obj.bbox[0] / dscale)
    by1 = int(face_obj.bbox[1] / dscale)
    bx2 = int(face_obj.bbox[2] / dscale)
    by2 = int(face_obj.bbox[3] / dscale)

    fw = bx2 - bx1;  fh = by2 - by1
    px = int(fw * PADDING_RATIO);  py = int(fh * PADDING_RATIO)
    x1 = max(bx1 - px, 0);  x2 = min(bx2 + px, W)
    y1 = max(by1 - py, 0);  y2 = min(by2 + py, H)

    crop = bgr[y1:y2, x1:x2]
    if crop.shape[0] == 0 or crop.shape[1] == 0:
        return

    crop = cv2.resize(crop, (OUTPUT_SIZE, OUTPUT_SIZE))

    out_path = os.path.join(OUTPUT_PATH, f"face_{fid:05d}.png")
    cv2.imwrite(out_path, crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])  # Near-lossless

    with saved_lock:
        saved_counter[0] += 1

pool_det = ThreadPoolExecutor(max_workers=DETECT_WORKERS)
futures  = []

while True:
    item = frame_queue.get()
    if item is None:
        break
    det_cnt += 1
    futures.append(pool_det.submit(_detect_and_save, item))

    if det_cnt % 60 == 0:
        elapsed = time.time() - start
        done = sum(f.done() for f in futures)
        print(f"  Processed {det_cnt} | Saved ~{done} | "
              f"{det_cnt/elapsed:.1f} det/s | "
              f"Scan {det_cnt*SAVE_PER/elapsed:.0f} FPS")

# Flush all outstanding work
pool_det.shutdown(wait=True)
saved = saved_counter[0]

elapsed = time.time() - start
print("=" * 40)
print(f"Total detections : {det_cnt}")
print(f"Faces saved      : {saved}")
print(f"Total time       : {elapsed:.2f}s")
print(f"Extraction Rate  : {det_cnt/elapsed:.2f} det/s")
print(f"Video Scan FPS   : {det_cnt*SAVE_PER/elapsed:.0f} FPS")