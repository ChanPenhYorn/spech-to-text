"""Tests for LLM correction fallback behavior."""

from app.services.llm_correction import correct_text, set_corrector


def test_correct_text_fallback_returns_original():
    """When all backends fail (no API keys set), correct_text returns original."""
    text = "សួស្តី នេះជាការសាកល្បង"
    result = correct_text(text)
    assert result == text


def test_set_corrector_unknown():
    """set_corrector with unknown name logs a warning but doesn't crash."""
    # Should not raise
    set_corrector("nonexistent_corrector")


def test_set_corrector_ollama():
    """set_corrector with 'ollama' should be accepted."""
    set_corrector("ollama")
