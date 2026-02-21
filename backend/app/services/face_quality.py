"""Analyze face quality: blur, brightness, confidence. Used for professional output."""

import cv2
import numpy as np

# Blur: Laplacian variance. Higher = sharper. Below this = low quality (image clarity only).
BLUR_LOW_THRESHOLD = 100
BLUR_HIGH_THRESHOLD = 200
# Brightness: mean luminance 0-255. Outside this range = low quality.
BRIGHTNESS_MIN = 50
BRIGHTNESS_MAX = 220


def compute_face_quality(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    box_format: str = "xywh",
    face_distance: float | None = None,
    rgb: bool = True,
) -> dict:
    """
    Compute quality metrics for a detected face.

    Args:
        image: Full image (RGB or BGR).
        box: Face bounding box. Format: (x,y,w,h) if box_format="xywh", else (top,right,bottom,left).
        box_format: "xywh" or "trbl".
        face_distance: Optional. From face_recognition.face_distance; lower = better match.
        rgb: True if image is RGB, False if BGR.

    Returns:
        {
            "blur_score": float 0-100 (100=sharpest),
            "brightness": float 0-100 (50=ideal),
            "confidence": float 0-1,
            "quality": "high" | "low",
        }
    """
    h_img, w_img = image.shape[:2]
    if box_format == "xywh":
        x, y, w, h = box
        y1, y2 = max(0, y), min(h_img, y + h)
        x1, x2 = max(0, x), min(w_img, x + w)
    else:
        top, right, bottom, left = box
        y1, y2 = max(0, top), min(h_img, bottom)
        x1, x2 = max(0, left), min(w_img, right)

    face_crop = image[y1:y2, x1:x2]
    if face_crop.size == 0 or face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
        return {
            "blur_score": 0,
            "brightness": 0,
            "confidence": 0,
            "quality": "low",
        }

    color_mode = cv2.COLOR_RGB2GRAY if rgb else cv2.COLOR_BGR2GRAY
    gray = cv2.cvtColor(face_crop, color_mode)

    # Blur: Laplacian variance. Higher = sharper. Clip and normalize to 0-100.
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_score = min(100.0, max(0.0, (laplacian_var - BLUR_LOW_THRESHOLD) / (BLUR_HIGH_THRESHOLD - BLUR_LOW_THRESHOLD) * 100))

    # Brightness: mean luminance. Ideal ~128. Score 100 at 128, lower at extremes.
    brightness_mean = float(np.mean(gray))
    brightness_dev = abs(brightness_mean - 128)
    brightness_score = max(0, 100 - brightness_dev * 0.8)  # 0-100, 100 at 128

    # Confidence: recognition match strength (1 - face_distance) when available; else blur-based
    if face_distance is not None:
        confidence = max(0, 1 - face_distance)
    else:
        confidence = blur_score / 100.0

    # Quality: based ONLY on image clarity (blur) and lighting (brightness), NOT recognition
    blur_ok = laplacian_var >= BLUR_LOW_THRESHOLD
    brightness_ok = BRIGHTNESS_MIN <= brightness_mean <= BRIGHTNESS_MAX
    quality = "high" if (blur_ok and brightness_ok) else "low"

    return {
        "blur_score": round(blur_score, 1),
        "brightness": round(brightness_score, 1),
        "confidence": round(confidence, 3),
        "quality": quality,
    }


def quality_summary(qualities: list[str]) -> str:
    """Produce summary string like '3 high-quality, 2 low-quality'."""
    if not qualities:
        return ""
    high = sum(1 for q in qualities if q == "high")
    low = len(qualities) - high
    if low == 0:
        return f"{high} high-quality"
    if high == 0:
        return f"{low} low-quality"
    return f"{high} high-quality, {low} low-quality"
