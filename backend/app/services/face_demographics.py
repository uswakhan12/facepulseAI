"""Estimate gender of detected faces using DeepFace or OpenCV DNN fallback."""

import logging
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import face_recognition

logger = logging.getLogger(__name__)

DEMOGRAPHICS_AVAILABLE = False
DEMOGRAPHICS_ERROR: str | None = None
_DEEPFACE_AVAILABLE = False

try:
    from deepface import DeepFace

    _DEEPFACE_AVAILABLE = True
    DEMOGRAPHICS_AVAILABLE = True
    DEMOGRAPHICS_ERROR = None
except Exception as e:
    DEMOGRAPHICS_ERROR = str(e)
    # OpenCV DNN fallback will set DEMOGRAPHICS_AVAILABLE on first use

# OpenCV DNN: Gil Levi & Tal Hassner gender Caffe model
_MODELS_DIR = Path(__file__).parent.parent / "models"
_GENDER_PROTO = _MODELS_DIR / "gender_deploy.prototxt"
_GENDER_MODEL = _MODELS_DIR / "gender_net.caffemodel"
_MODEL_MEAN = (78.4263377603, 87.7689143744, 114.895847746)
_DOWNLOAD_URLS = {
    "gender_net.caffemodel": "https://www.dropbox.com/s/iyv483wz7ztr9gh/gender_net.caffemodel?dl=1",
}

_gender_net: cv2.dnn.Net | None = None
# Only return gender when model confidence exceeds this (avoids Male/Female flip-flop on uncertain frames)
GENDER_CONFIDENCE_THRESHOLD = 0.7
# Nose offset from face center above this = profile/side face; suppress gender (model is unreliable)
FRONTAL_NOSE_OFFSET_THRESHOLD = 0.25


def _is_face_frontal(
    image: np.ndarray,
    face_location: tuple[int, int, int, int],
) -> bool:
    """
    Return True if the face is frontal enough for reliable gender prediction.
    Side/profile faces often get wrong gender; suppress prediction for them.
    """
    try:
        landmarks_list = face_recognition.face_landmarks(image, [face_location])
        if not landmarks_list:
            return True  # Can't determine; allow
        lm = landmarks_list[0]
        nose_tip = lm.get("nose_tip", [])
        if len(nose_tip) < 2:
            return True
        top, right, bottom, left = face_location
        face_width = right - left
        if face_width < 20:
            return True
        face_center_x = (left + right) / 2
        nose_x = sum(p[0] for p in nose_tip) / len(nose_tip)
        offset_ratio = abs(nose_x - face_center_x) / face_width
        return offset_ratio <= FRONTAL_NOSE_OFFSET_THRESHOLD
    except Exception:
        return True


def _ensure_caffemodels() -> bool:
    """Download Caffe model weights if missing."""
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in _DOWNLOAD_URLS.items():
        path = _MODELS_DIR / name
        if path.exists():
            continue
        try:
            logger.info("Downloading %s for gender detection...", name)
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            logger.warning("Failed to download %s: %s", name, e)
            return False
    return True


def _load_opencv_nets() -> bool:
    """Load OpenCV DNN gender network. Returns True if ready."""
    global _gender_net
    if _gender_net is not None:
        return True
    if not _GENDER_PROTO.exists():
        return False
    if not _ensure_caffemodels():
        return False
    try:
        _gender_net = cv2.dnn.readNetFromCaffe(str(_GENDER_PROTO), str(_GENDER_MODEL))
        return True
    except Exception as e:
        logger.debug("OpenCV DNN gender load failed: %s", e)
        return False


def _get_demographics_opencv(
    image: np.ndarray,
    face_location: tuple[int, int, int, int],
) -> dict[str, Any] | None:
    """Use OpenCV DNN for gender (no TensorFlow)."""
    if not _load_opencv_nets():
        return None

    top, right, bottom, left = face_location
    h, w = image.shape[:2]
    pad = 8
    y1, y2 = max(0, top - pad), min(h, bottom + pad)
    x1, x2 = max(0, left - pad), min(w, right + pad)
    face_crop = image[y1:y2, x1:x2]

    if face_crop.size == 0 or face_crop.shape[0] < 20 or face_crop.shape[1] < 20:
        return None

    # face_recognition uses RGB; Caffe expects BGR
    face_bgr = cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR)
    blob = cv2.dnn.blobFromImage(
        face_bgr, 1.0, (227, 227), _MODEL_MEAN, swapRB=False
    )

    try:
        _gender_net.setInput(blob)
        gender_preds = _gender_net.forward()
        probs = np.array(gender_preds[0]).ravel()
        gender_idx = int(np.argmax(probs))
        confidence = float(probs[gender_idx])
        if confidence < GENDER_CONFIDENCE_THRESHOLD:
            return None  # Too uncertain; avoid wrong label
        # Model output: index 0 = Male, 1 = Female (Gil Levi / learnopencv convention)
        gender = "Male" if gender_idx == 0 else "Female"
        return {"gender": gender}
    except Exception as e:
        logger.debug("OpenCV demographics inference failed: %s", e)
        return None


def _get_demographics_deepface(
    image: np.ndarray,
    face_location: tuple[int, int, int, int],
) -> dict[str, Any] | None:
    """Use DeepFace for gender (requires TensorFlow)."""
    if not _DEEPFACE_AVAILABLE:
        return None

    top, right, bottom, left = face_location
    h, w = image.shape[:2]
    pad = 8
    y1, y2 = max(0, top - pad), min(h, bottom + pad)
    x1, x2 = max(0, left - pad), min(w, right + pad)
    face_crop = image[y1:y2, x1:x2]

    if face_crop.size == 0 or face_crop.shape[0] < 20 or face_crop.shape[1] < 20:
        return None

    try:
        results = DeepFace.analyze(
            face_crop,
            actions=["gender"],
            enforce_detection=False,
            silent=True,
        )
        if isinstance(results, list):
            r = results[0] if results else {}
        else:
            r = results
        gender = r.get("dominant_gender", r.get("gender", "Unknown"))
        if gender:
            return {"gender": str(gender)}
    except Exception as e:
        logger.debug("DeepFace demographics failed: %s", e)
    return None


def get_demographics(
    image: np.ndarray,
    face_location: tuple[int, int, int, int],
) -> dict[str, Any] | None:
    """
    Estimate gender for a face crop.
    Returns {"gender": str} or None if unavailable.
    Only predicts for frontal faces; side/profile views are suppressed (unreliable).
    Tries DeepFace first; falls back to OpenCV DNN.
    """
    if not _is_face_frontal(image, face_location):
        return None  # Side/profile face; gender model is unreliable
    # Try DeepFace first (better accuracy)
    if _DEEPFACE_AVAILABLE:
        result = _get_demographics_deepface(image, face_location)
        if result is not None:
            return result

    # Fallback to OpenCV DNN (lightweight, no TensorFlow)
    global DEMOGRAPHICS_AVAILABLE
    if _load_opencv_nets():
        DEMOGRAPHICS_AVAILABLE = True
        return _get_demographics_opencv(image, face_location)
    return None
