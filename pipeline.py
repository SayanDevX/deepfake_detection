
import av
import cv2
import time
import queue
import threading
import torch
import numpy as np
import onnxruntime as ort
from deepfake_detector import load_model

# ---- SETTINGS ----
VIDEO_PATH = "sa.mp4"
YOLO_PATH  = "yolo_fixed.onnx"
YOLO_SIZE  = 640
CLASSIFY_BATCH = 64
YOLO_CONF = 0.4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- LOAD MODELS ----
print("[YOLO] Loading...")
sess = ort.InferenceSession(
    YOLO_PATH,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
input_name = sess.get_inputs()[0].name
print("[YOLO] Ready.")

print("[XCEPTION] Loading...")
model = load_model()
print("[XCEPTION] Ready.")

# ---- LETTERBOX ----
def letterbox(img, size=640):
    h, w = img.shape[:2]
    scale = min(size / h, size / w)

    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh))

    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized

    return canvas, scale, img.shape[:2]

def preprocess(img):
    padded, scale, shape = letterbox(img)
    rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
    rgb = np.transpose(rgb, (2, 0, 1))
    return rgb[np.newaxis], (scale, shape)

# ---- DECODE ----
def decode(output, meta):
    pred = output[0][0]
    boxes = pred[pred[:,4] > YOLO_CONF]

    if len(boxes) == 0:
        return None

    best = boxes[np.argmax(boxes[:,4])]
    x,y,w,h = best[:4]

    scale, (H,W) = meta

    x1 = int((x - w/2) / scale)
    y1 = int((y - h/2) / scale)
    x2 = int((x + w/2) / scale)
    y2 = int((y + h/2) / scale)

    return max(0,x1), max(0,y1), min(W,x2), min(H,y2)

# ---- CLASSIFY ----
@torch.inference_mode()
def classify_batch(crops):
    if len(crops) < CLASSIFY_BATCH:
        crops += [crops[-1]] * (CLASSIFY_BATCH - len(crops))

    resized = [cv2.resize(c, (299,299)) for c in crops]
    batch = np.stack(resized)[:, :, :, ::-1]

    t = torch.from_numpy(batch).permute(0,3,1,2).float()/255
    t = (t - 0.5) / 0.5
    t = t.half().to(DEVICE)

    probs = torch.softmax(model(t), dim=1).cpu().numpy()
    return probs[:len(crops)]

# ---- PIPELINE ----
frame_q = queue.Queue(64)
crop_q  = queue.Queue(256)

def reader():
    for i, f in enumerate(av.open(VIDEO_PATH).decode(video=0)):
        frame_q.put((i, f.to_ndarray(format="bgr24")))
    frame_q.put(None)

def yolo_worker():
    while True:
        item = frame_q.get()
        if item is None:
            crop_q.put(None)
            break

        fid, img = item

        inp, meta = preprocess(img)
        outputs = sess.run(None, {input_name: inp})
        box = decode(outputs, meta)

        if box:
            x1,y1,x2,y2 = box
            crop = img[y1:y2, x1:x2]
            if crop.size > 0:
                crop_q.put((fid, crop))

def main():
    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=yolo_worker, daemon=True).start()

    pending = []
    start = time.time()

    while True:
        item = crop_q.get()
        if item is None:
            break

        pending.append(item)

        if len(pending) >= CLASSIFY_BATCH:
            batch = pending[:CLASSIFY_BATCH]
            pending = pending[CLASSIFY_BATCH:]

            crops = [c for _,c in batch]
            preds = classify_batch(crops)

            for (fid,_), p in zip(batch, preds):
                print(fid, float(p[0]), float(p[1]))

    print("\nDone in", time.time() - start)

if __name__ == "__main__":
    main()

