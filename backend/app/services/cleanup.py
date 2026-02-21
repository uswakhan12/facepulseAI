"""Auto-delete old images from static/uploads."""

import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

# Delete uploads older than this
UPLOAD_MAX_AGE_HOURS = 1
CLEANUP_INTERVAL_SECONDS = 300  # Run every 5 minutes


async def cleanup_old_uploads(uploads_dir: Path) -> int:
    """Delete files in uploads_dir older than UPLOAD_MAX_AGE_HOURS. Returns count deleted."""
    if not uploads_dir.exists():
        return 0

    cutoff = datetime.now() - timedelta(hours=UPLOAD_MAX_AGE_HOURS)
    deleted = 0

    for path in uploads_dir.iterdir():
        if not path.is_file():
            continue
        try:
            mtime = datetime.fromtimestamp(path.stat().st_mtime)
            if mtime < cutoff:
                path.unlink()
                deleted += 1
                logger.info("Cleanup: deleted old upload %s", path.name)
        except OSError as e:
            logger.warning("Cleanup: could not delete %s: %s", path, e)

    if deleted:
        logger.info("Cleanup: removed %d old file(s) from uploads", deleted)
    return deleted


async def run_cleanup_loop(uploads_dir: Path) -> None:
    """Background task: periodically clean old uploads."""
    while True:
        await cleanup_old_uploads(uploads_dir)
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
