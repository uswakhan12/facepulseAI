"""Logging face counts for analytics."""

import logging
from datetime import datetime

logger = logging.getLogger(__name__)


def log_face_detection(
    face_count: int,
    filename: str | None = None,
    source: str = "upload",
) -> None:
    """
    Log face detection event for analytics.
    source: "upload" | "webcam"
    """
    logger.info(
        "face_detection | count=%d | filename=%s | source=%s | ts=%s",
        face_count,
        filename or "-",
        source,
        datetime.utcnow().isoformat() + "Z",
    )
