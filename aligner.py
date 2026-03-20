import cv2
from detector import detect_faces

output_size = 256
PADDING_RATIO = 0.4
DETECT_HEIGHT = 480  # Downscale to this height for fast detection

def align_face(image, detect_img=None, dscale=None):
    h, w = image.shape[:2]

    # Downscale for detection — much faster than running on full 4K
    if detect_img is None or dscale is None:
        dscale = DETECT_HEIGHT / h
        dw = int(w * dscale)
        detect_img = cv2.resize(image, (dw, DETECT_HEIGHT), interpolation=cv2.INTER_LINEAR)

    faces = detect_faces(detect_img)
    if not faces:
        return None

    face = faces[0]

    # Scale bbox back to original full-res coordinates
    bx1 = int(face.bbox[0] / dscale)
    by1 = int(face.bbox[1] / dscale)
    bx2 = int(face.bbox[2] / dscale)
    by2 = int(face.bbox[3] / dscale)

    face_w = bx2 - bx1
    face_h = by2 - by1
    pad_x = int(face_w * PADDING_RATIO)
    pad_y = int(face_h * PADDING_RATIO)

    x1 = max(bx1 - pad_x, 0)
    x2 = min(bx2 + pad_x, w)
    y1 = max(by1 - pad_y, 0)
    y2 = min(by2 + pad_y, h)

    face_crop = image[y1:y2, x1:x2]

    if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
        return None

    face_crop = cv2.resize(face_crop, (output_size, output_size))
    return face_crop
