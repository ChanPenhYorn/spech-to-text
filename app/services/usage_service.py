import json
import os
from typing import Optional

from app.utils.logger import setup_logger

logger = setup_logger(__name__)

USAGE_PATH = os.path.join(os.path.dirname(__file__), "..", "training", "data", "usage.json")

_usage: dict[int, int] = {}
_loaded = False


def _load() -> None:
    global _usage, _loaded
    if _loaded:
        return
    if os.path.exists(USAGE_PATH):
        with open(USAGE_PATH, encoding="utf-8") as f:
            raw = json.load(f)
            _usage = {int(k): v for k, v in raw.items()}
    else:
        _usage = {}
    _loaded = True


def _save() -> None:
    os.makedirs(os.path.dirname(USAGE_PATH), exist_ok=True)
    with open(USAGE_PATH, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in _usage.items()}, f, indent=2)


def is_admin(user_id: int) -> bool:
    from app.config.settings import settings
    return str(user_id) in settings.admin_users


def get_usage(user_id: int) -> int:
    _load()
    return _usage.get(user_id, 0)


def increment_usage(user_id: int) -> int:
    if is_admin(user_id):
        return 0
    _load()
    _usage[user_id] = _usage.get(user_id, 0) + 1
    _save()
    count = _usage[user_id]
    logger.info("User %d usage incremented to %d", user_id, count)
    return count


def get_remaining(user_id: int) -> int:
    from app.config.settings import settings
    if is_admin(user_id):
        return -1  # unlimited
    _load()
    used = _usage.get(user_id, 0)
    return max(0, settings.max_usage_per_user - used)


def can_transcribe(user_id: int) -> bool:
    if is_admin(user_id):
        return True
    from app.config.settings import settings
    _load()
    used = _usage.get(user_id, 0)
    return used < settings.max_usage_per_user


def reset_usage(user_id: int) -> None:
    _load()
    _usage[user_id] = 0
    _save()
    logger.info("User %d usage reset to 0", user_id)


def reset_all() -> None:
    _usage.clear()
    _save()
    logger.info("All usage counters reset")
