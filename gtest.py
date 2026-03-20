import cv2
import time
import threading
from detector import detect_faces

# ---------------- SETTINGS ----------------
VIDEO_PATH = "v2.mp4"
DETECT_EVERY = 30         # Detect every 30 frames; KCF fills the gaps
PROCESS_HEIGHT = 360      # Low-res for tracking (44% fewer pixels than 480p)
DISPLAY_HEIGHT = 900
# ------------------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("Cannot open video")

orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

pscale = PROCESS_HEIGHT / orig_h
pw = int(orig_w * pscale)

disp_scale = DISPLAY_HEIGHT / orig_h
dw = int(orig_w * disp_scale)

print(f"Video: {orig_w}x{orig_h} @ {fps} FPS  |  Tracking at {pw}x{PROCESS_HEIGHT}")

cv2.namedWindow("Optimized Face Tracking", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Optimized Face Tracking", dw, DISPLAY_HEIGHT)

frame_id = 0
trackers = []

# ------------ Async detection state ------------
_detect_lock = threading.Lock()
_pending_frame = None      # frame queued for detection
_latest_bboxes = []        # latest detected bboxes (in proc_frame coords)
_detecting = False

def _detection_worker():
    """Background thread: runs InsightFace on demand, writes results atomically."""
    global _pending_frame, _latest_bboxes, _detecting
    while True:
        with _detect_lock:
            if _pending_frame is None:
                _detecting = False
                return
            img = _pending_frame
            _pending_frame = None

        faces = detect_faces(img)
        bboxes = []
        for face in faces:
            x1, y1, x2, y2 = map(int, face.bbox)
            bboxes.append((x1, y1, x2 - x1, y2 - y1))

        with _detect_lock:
            _latest_bboxes = bboxes

def _queue_detection(proc_frame):
    """Queue a frame for async detection, starting worker thread if idle."""
    global _pending_frame, _detecting
    with _detect_lock:
        _pending_frame = proc_frame.copy()
        if not _detecting:
            _detecting = True
            threading.Thread(target=_detection_worker, daemon=True).start()

# ---------------------------------------------------

start_time = time.time()
applied_bboxes = []   # last set of bboxes used to init trackers

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # Single resize per frame (360p)
    proc_frame = cv2.resize(frame, (pw, PROCESS_HEIGHT), interpolation=cv2.INTER_LINEAR)

    # -------- Kick off background detection every N frames --------
    if frame_id % DETECT_EVERY == 0 or not trackers:
        _queue_detection(proc_frame)

    # -------- Adopt new detections when ready (non-blocking) --------
    with _detect_lock:
        new_bboxes = list(_latest_bboxes)
        _latest_bboxes = []   # consume them

    if new_bboxes:
        applied_bboxes = new_bboxes
        trackers.clear()
        for bbox in applied_bboxes:
            t = cv2.TrackerKCF_create()
            t.init(proc_frame, bbox)
            trackers.append(t)

    # -------- KCF Tracking (CPU, fast) --------
    for tracker in trackers:
        ok, bbox = tracker.update(proc_frame)
        if not ok:
            continue
        x, y, w, h = map(int, bbox)
        cv2.rectangle(proc_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # -------- Display (window OS-upscales, zero CPU cost) --------
    cv2.imshow("Optimized Face Tracking", proc_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

end_time = time.time()
total_time = end_time - start_time

print("=" * 30)
print(f"Tracking Finished")
print(f"Total Frames Processed : {frame_id}")
print(f"Total Time Taken       : {total_time:.2f} seconds")
print(f"Average Tracking FPS   : {frame_id / total_time:.2f}")

cap.release()
cv2.destroyAllWindows()