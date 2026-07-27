import os
import shutil
import tempfile
import time
from pathlib import Path

from app.config.settings import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

MAX_TEMP_AGE_SECONDS = 3600  # 1 hour


def get_temp_dir() -> Path:
    path = Path(settings.temp_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_temp_file(suffix: str = "") -> str:
    temp_dir = get_temp_dir()
    fd, path = tempfile.mkstemp(suffix=suffix, dir=str(temp_dir))
    os.close(fd)
    return path


def cleanup_temp(path: str) -> None:
    try:
        if os.path.isfile(path):
            os.remove(path)
            logger.debug("Cleaned up temp file: %s", path)
    except OSError as e:
        logger.warning("Failed to clean up %s: %s", path, e)


def cleanup_old_temp_files(max_age_seconds: int = MAX_TEMP_AGE_SECONDS) -> int:
    """Remove temp files older than max_age_seconds. Returns count of removed files."""
    temp_dir = get_temp_dir()
    cutoff = time.time() - max_age_seconds
    removed = 0
    for f in temp_dir.iterdir():
        if f.is_file():
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
                    removed += 1
            except OSError as e:
                logger.warning("Failed to clean up old temp file %s: %s", f, e)
    if removed:
        logger.info("Cleaned up %d old temp files", removed)
    return removed


def cleanup_temp_dir() -> None:
    temp_dir = get_temp_dir()
    try:
        shutil.rmtree(str(temp_dir))
        temp_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("Cleaned up temp directory")
    except OSError as e:
        logger.warning("Failed to clean up temp dir: %s", e)
