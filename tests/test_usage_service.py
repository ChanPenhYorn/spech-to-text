from app.services import usage_service
from app.services.usage_service import get_usage, increment_usage, get_remaining, can_transcribe, is_admin


def test_initial_usage_is_zero():
    usage_service._usage.clear()
    usage_service._loaded = True
    assert get_usage(999) == 0


def test_increment_and_get():
    usage_service._usage.clear()
    usage_service._loaded = True
    # Use a non-admin user ID (not in ADMIN_USERS)
    count = increment_usage(100)
    assert count == 1
    assert get_usage(100) == 1
    count = increment_usage(100)
    assert count == 2
    assert get_usage(100) == 2


def test_remaining_calculation():
    usage_service._usage.clear()
    usage_service._loaded = True
    # Non-admin user should have positive remaining
    remaining = get_remaining(200)
    assert remaining > 0


def test_can_transcribe():
    usage_service._usage.clear()
    usage_service._loaded = True
    # Non-admin user
    assert can_transcribe(300) is True
    increment_usage(300)


def test_reset_usage():
    usage_service._usage.clear()
    usage_service._loaded = True
    increment_usage(400)
    increment_usage(400)
    assert get_usage(400) == 2
    usage_service.reset_usage(400)
    assert get_usage(400) == 0


def test_admin_user_has_unlimited_access():
    usage_service._usage.clear()
    usage_service._loaded = True
    # 6203285494 is the default admin user
    assert is_admin(6203285494) is True
    assert can_transcribe(6203285494) is True
    assert get_remaining(6203285494) == -1
    # Incrementing admin usage should return 0 (not tracked)
    count = increment_usage(6203285494)
    assert count == 0
    assert get_usage(6203285494) == 0
