import fcntl
import json
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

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


@contextmanager
def _lock_path(path: str, shared: bool = False) -> Generator[None, None, None]:
    """Advisory file lock via fcntl. `shared=True` = LOCK_SH (readers),
    `shared=False` = LOCK_EX (writers). Lock file is `path + .lock`."""
    lock_path = path + ".lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def read_json_with_lock(path: str) -> dict[str, Any]:
    """Read JSON file with shared lock. Returns {} if file missing."""
    if not os.path.exists(path):
        return {}
    with _lock_path(path, shared=True):
        with open(path, encoding="utf-8") as f:
            return dict(json.load(f))


def write_json_with_lock(path: str, data: Any) -> None:
    """Write JSON file with exclusive lock."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _lock_path(path, shared=False):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)


def read_jsonl_with_lock(path: str) -> list[dict[str, Any]]:
    """Read JSONL file with shared lock. Returns [] if file missing."""
    if not os.path.exists(path):
        return []
    with _lock_path(path, shared=True):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


def append_jsonl_with_lock(path: str, record: dict[str, Any]) -> None:
    """Append one JSON line to a JSONL file with exclusive lock."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _lock_path(path, shared=False):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
