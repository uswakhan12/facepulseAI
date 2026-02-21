"""Implement face detection logic."""

import cv2
import numpy as np

from app.services.face_quality import compute_face_quality, quality_summary

# Max dimension for detection; larger images are downscaled (Haar works better at moderate sizes)
MAX_DETECTION_DIM = 1200


def detect_faces_from_bytes(image_bytes: bytes) -> dict:
    """
    Detect faces in image bytes (e.g., from webcam frame).
    Same return format as detect_faces(image_path).
    """
    arr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return {"face_count": 0, "face_coordinates": [], "quality_summary": "0 faces"}
    return _detect_faces_image(image)


def _resize_for_detection(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize image if too large; return (resized_image, scale_factor)."""
    h, w = image.shape[:2]
    max_dim = max(h, w)
    if max_dim <= MAX_DETECTION_DIM:
        return image, 1.0
    scale = MAX_DETECTION_DIM / max_dim
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return resized, scale


def _apply_clahe(gray: np.ndarray) -> np.ndarray:
    """Apply CLAHE for better detection in varying lighting."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _filter_by_aspect_ratio(
    boxes: list[tuple[int, int, int, int]],
    min_ratio: float = 0.5,
    max_ratio: float = 2.0,
) -> list[tuple[int, int, int, int]]:
    """Filter out detections with unlikely face aspect ratios (w/h)."""
    return [
        (x, y, w, h)
        for (x, y, w, h) in boxes
        if min_ratio <= (w / h) <= max_ratio
    ]


def _merge_overlapping_boxes(boxes: list[tuple[int, int, int, int]], overlap_thresh: float = 0.3) -> list[tuple[int, int, int, int]]:
    """Merge overlapping detections (simple NMS)."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)  # Larger first
    keep = []
    for box in boxes:
        x, y, w, h = box
        box_area = w * h
        overlap = False
        for kx, ky, kw, kh in keep:
            # IoU-style overlap check
            x2 = min(x + w, kx + kw)
            y2 = min(y + h, ky + kh)
            xi1 = max(x, kx)
            yi1 = max(y, ky)
            if x2 > xi1 and y2 > yi1:
                inter = (x2 - xi1) * (y2 - yi1)
                if inter / box_area > overlap_thresh:
                    overlap = True
                    break
        if not overlap:
            keep.append(box)
    return keep


def _get_face_cascade(name: str):
    """Load face cascade by name (default, alt, alt2)."""
    path = cv2.data.haarcascades + f"haarcascade_frontalface_{name}.xml"
    cascade = cv2.CascadeClassifier(path)
    return cascade


def _iou(box1: tuple[int, int, int, int], box2: tuple[int, int, int, int]) -> float:
    """Compute IoU (intersection over union) of two boxes."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    inter_w = max(0, xi2 - xi1)
    inter_h = max(0, yi2 - yi1)
    inter = inter_w * inter_h
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0


def _dual_cascade_agreement(
    gray: np.ndarray, h_img: int, w_img: int
) -> list[tuple[int, int, int, int]]:
    """
    Run two different Haar cascades and only keep detections that BOTH agree on.
    Dramatically reduces false positives (e.g., walls, clothing, patterns).
    """
    max_face = (int(w_img * 0.5), int(h_img * 0.5))
    params = dict(
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(36, 36),
        maxSize=max_face,
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    cascade_default = _get_face_cascade("default")
    boxes_a = cascade_default.detectMultiScale(gray, **params)
    boxes_a = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes_a]

    cascade_alt2 = _get_face_cascade("alt2")
    if cascade_alt2.empty():
        # Fallback: use only default with stricter minNeighbors
        cascade_default = _get_face_cascade("default")
        boxes_b = cascade_default.detectMultiScale(
            gray, **{**params, "minNeighbors": 8}
        )
    else:
        boxes_b = cascade_alt2.detectMultiScale(gray, **params)

    boxes_b = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes_b]

    # Keep only boxes from A that overlap significantly with at least one box from B
    agreed = []
    for box in boxes_a:
        for other in boxes_b:
            if _iou(box, other) >= 0.25:
                agreed.append(box)
                break
    return agreed


def _detect_faces_image(image: np.ndarray) -> dict:
    """Internal: detect faces in a cv2 image (BGR)."""
    work_image, scale = _resize_for_detection(image)
    h_img, w_img = work_image.shape[:2]

    gray = cv2.cvtColor(work_image, cv2.COLOR_BGR2GRAY)
    gray = _apply_clahe(gray)

    boxes = _dual_cascade_agreement(gray, h_img, w_img)
    boxes = _filter_by_aspect_ratio(boxes, min_ratio=0.55, max_ratio=1.8)
    boxes = _merge_overlapping_boxes(boxes, overlap_thresh=0.5)

    # Scale coordinates back to original image size and compute quality
    inv_scale = 1.0 / scale
    face_coordinates = []
    qualities = []
    for (x, y, w, h) in boxes:
        ox, oy = int(x * inv_scale), int(y * inv_scale)
        ow, oh = int(w * inv_scale), int(h * inv_scale)
        q = compute_face_quality(
            image,
            (ox, oy, ow, oh),
            box_format="xywh",
            rgb=False,
        )
        face_coordinates.append({
            "x": ox,
            "y": oy,
            "width": ow,
            "height": oh,
            "blur_score": q["blur_score"],
            "brightness": q["brightness"],
            "confidence": q["confidence"],
            "quality": q["quality"],
        })
        qualities.append(q["quality"])

    return {
        "face_count": len(face_coordinates),
        "face_coordinates": face_coordinates,
        "quality_summary": quality_summary(qualities),
    }


def detect_faces(image_path: str) -> dict:
    """
    Detect all faces in an image file using OpenCV Haar cascades.

    Returns:
        dict: {
            "face_count": int,
            "face_coordinates": [{"x": int, "y": int, "width": int, "height": int}, ...]
        }
    """
    image = cv2.imread(image_path)
    if image is None:
        return {"face_count": 0, "face_coordinates": [], "quality_summary": "0 faces"}
    return _detect_faces_image(image)
