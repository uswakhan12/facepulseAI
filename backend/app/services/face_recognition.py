"""Optional: recognize known faces."""

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import face_recognition

logger = logging.getLogger(__name__)

KNOWN_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Stricter = fewer false positives. 0.5 requires a strong match; 0.6 is face_recognition default.
MATCH_TOLERANCE = 0.5
# Laplacian variance below this = blurry; don't attempt recognition (avoids misclassification)
# Higher = more lenient (fewer frames rejected). 120 for webcam; 150 was too strict.
BLUR_THRESHOLD = 120
# num_jitters=1 for deterministic encoding (same image = same result); higher = more robust but slower
NUM_JITTERS = 1
# Upsample for better detection of smaller/distant faces
FACE_DETECT_UPSAMPLE = 2


def validate_face_detectable(image_path: str | Path) -> bool:
    """
    Return True if the image contains at least one detectable face.
    Use before registering to ensure the image will work for recognition.
    """
    try:
        image = face_recognition.load_image_file(str(image_path))
        locs = face_recognition.face_locations(
            image, number_of_times_to_upsample=FACE_DETECT_UPSAMPLE, model="hog"
        )
        return len(locs) > 0
    except Exception:
        return False


def _load_known_faces(known_faces_dir: Path) -> list[tuple[str, Any]]:
    """
    Load known faces from static/known_faces/.
    Each image filename (without extension) is used as the person's name.
    Returns list of (name, encoding) tuples.
    """
    known: list[tuple[str, Any]] = []

    if not known_faces_dir.exists():
        return known

    for path in sorted(known_faces_dir.iterdir()):
        if path.suffix.lower() not in KNOWN_IMAGE_EXTENSIONS:
            continue

        name = path.stem
        try:
            image = face_recognition.load_image_file(str(path))
            locs = face_recognition.face_locations(
                image, number_of_times_to_upsample=FACE_DETECT_UPSAMPLE, model="hog"
            )
            if not locs:
                logger.warning("No face found in registered image: %s", path.name)
                continue
            encodings = face_recognition.face_encodings(
                image, known_face_locations=locs, model="large", num_jitters=NUM_JITTERS
            )
            for encoding in encodings:
                known.append((name, encoding))
        except Exception as e:
            logger.warning("Failed to load %s: %s", path.name, e)
            continue

    return known


def _is_face_blurry(image: np.ndarray, location: tuple[int, int, int, int]) -> bool:
    """
    Return True if the face region is too blurry for reliable recognition.
    Blurry faces are not matched (name=None) to avoid misclassification.
    """
    top, right, bottom, left = location
    # Ensure valid crop with padding
    h, w = image.shape[:2]
    pad = 2
    y1, y2 = max(0, top - pad), min(h, bottom + pad)
    x1, x2 = max(0, left - pad), min(w, right + pad)
    face_crop = image[y1:y2, x1:x2]
    if face_crop.size == 0 or face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
        return True
    gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var < BLUR_THRESHOLD


def _face_location_to_coords(location: tuple[int, int, int, int]) -> dict:
    """Convert (top, right, bottom, left) to {x, y, width, height}."""
    top, right, bottom, left = location
    return {
        "x": int(left),
        "y": int(top),
        "width": int(right - left),
        "height": int(bottom - top),
    }


def recognize_faces(
    image_path: str,
    known_faces_dir: str | Path | None = None,
    include_demographics: bool = False,
) -> list[dict]:
    """
    Detect faces in the image, compare with known faces, and return
    recognized names alongside coordinates.

    Returns:
        list[dict]: [{"x", "y", "width", "height", "name": str | None, "gender"?: str}, ...]
        name is None if the face was not matched to a known person.
        gender is included when include_demographics=True.
    """
    if known_faces_dir is None:
        known_faces_dir = Path(__file__).parent.parent / "static" / "known_faces"
    known_faces_dir = Path(known_faces_dir)

    known = _load_known_faces(known_faces_dir)
    if not known:
        known_names = []
        known_encodings = []
    else:
        known_names, known_encodings = zip(*known)
        known_encodings = list(known_encodings)

    image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(
        image, number_of_times_to_upsample=FACE_DETECT_UPSAMPLE, model="hog"
    )
    face_encodings = face_recognition.face_encodings(
        image, face_locations, model="large", num_jitters=NUM_JITTERS
    )

    results = []
    for location, encoding in zip(face_locations, face_encodings):
        coords = _face_location_to_coords(location)

        # Skip recognition for blurry faces to avoid misclassification
        if _is_face_blurry(image, location):
            face_result = {**coords, "name": None}
            if include_demographics:
                try:
                    from app.services.face_demographics import get_demographics

                    demo = get_demographics(image, location)
                    if demo:
                        face_result["gender"] = demo.get("gender")
                except Exception:
                    pass
            results.append(face_result)
            continue

        if not known_encodings:
            results.append({**coords, "name": None})
            continue

        matches = face_recognition.compare_faces(
            known_encodings, encoding, tolerance=MATCH_TOLERANCE
        )
        face_distances = face_recognition.face_distance(known_encodings, encoding)
        best_idx = int(face_distances.argmin())

        # Only show name when confident it's the same person (strict match)
        name = known_names[best_idx] if matches[best_idx] else None

        face_result: dict = {**coords, "name": name}

        if include_demographics:
            try:
                from app.services.face_demographics import get_demographics

                demo = get_demographics(image, location)
                if demo:
                    face_result["gender"] = demo.get("gender")
            except Exception:
                pass

        results.append(face_result)

    return results
