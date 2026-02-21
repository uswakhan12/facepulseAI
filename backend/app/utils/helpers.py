"""Helper functions for image preprocessing, validation, and temp file handling."""

import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

import numpy as np
from PIL import Image


# -----------------------------------------------------------------------------
# Image preprocessing
# -----------------------------------------------------------------------------

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_MAX_DIMENSION = 1024
DEFAULT_MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


def resize_image(
    image_path: str | Path,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
    output_path: str | Path | None = None,
) -> Image.Image:
    """
    Resize an image so its longest side does not exceed max_dimension.
    Preserves aspect ratio. Returns PIL Image; optionally saves to output_path.
    """
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    if max(w, h) <= max_dimension:
        return img

    if w > h:
        new_w = max_dimension
        new_h = int(h * (max_dimension / w))
    else:
        new_h = max_dimension
        new_w = int(w * (max_dimension / h))

    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    if output_path:
        img.save(output_path, quality=95)
    return img


def normalize_image(image: Image.Image | np.ndarray) -> np.ndarray:
    """
    Normalize pixel values to [0, 1].
    Accepts PIL Image or numpy array; returns numpy array.
    """
    if isinstance(image, Image.Image):
        arr = np.array(image)
    else:
        arr = np.asarray(image)

    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr_min, arr_max = arr.min(), arr.max()
        if arr_max > arr_min:
            arr = (arr.astype(np.float32) - arr_min) / (arr_max - arr_min)
        else:
            arr = arr.astype(np.float32) * 0

    return arr


# -----------------------------------------------------------------------------
# File validation
# -----------------------------------------------------------------------------


def validate_file_extension(
    filename: str,
    allowed: set[str] | None = None,
) -> None:
    """
    Validate that the file has an allowed extension.
    Raises ValueError if not allowed.
    """
    allowed = allowed or ALLOWED_IMAGE_EXTENSIONS
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise ValueError(f"Invalid file type. Allowed: {', '.join(allowed)}")


def validate_file_size(
    file_size_bytes: int,
    max_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> None:
    """
    Validate that the file size does not exceed max_bytes.
    Raises ValueError if too large.
    """
    if file_size_bytes > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ValueError(f"File too large. Maximum size: {max_mb:.1f} MB")


def validate_upload_file(
    filename: str,
    file_size_bytes: int,
    allowed_extensions: set[str] | None = None,
    max_file_size: int | None = None,
) -> None:
    """
    Validate both extension and size of an uploaded file.
    Raises ValueError if validation fails.
    """
    validate_file_extension(filename, allowed_extensions)
    validate_file_size(file_size_bytes, max_file_size or DEFAULT_MAX_FILE_SIZE_BYTES)


# -----------------------------------------------------------------------------
# Temporary file handling
# -----------------------------------------------------------------------------


def delete_temp_file(path: str | Path) -> None:
    """
    Delete a temporary file if it exists.
    Silently ignores if file does not exist.
    """
    p = Path(path)
    if p.exists() and p.is_file():
        p.unlink()


@contextmanager
def temporary_file_path(
    base_dir: str | Path,
    suffix: str = ".tmp",
) -> Generator[Path, None, None]:
    """
    Context manager that yields a temporary file path and deletes it on exit.
    The file is not created; caller is responsible for writing content.
    """
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    temp_path = base / f"{uuid.uuid4()}{suffix}"
    try:
        yield temp_path
    finally:
        delete_temp_file(temp_path)
