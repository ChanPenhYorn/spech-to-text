"""Tests for LLM correction fallback behavior."""

from app.services.llm_correction import correct_text, set_corrector


def test_correct_text_fallback_returns_original(monkeypatch):
    """When no API keys are set, correct_text returns the original text
    (must not call any real API — settings.py loads .env at import, so
    delete the keys from the environment explicitly)."""
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_ZEN_API_KEY", raising=False)
    text = "សួស្តី នេះជាការសាកល្បង"
    result = correct_text(text)
    assert result == text


def test_set_corrector_unknown():
    """set_corrector with unknown name logs a warning but doesn't crash."""
    # Should not raise
    set_corrector("nonexistent_corrector")


def test_set_corrector_qwen():
    """set_corrector with 'qwen' should lock to Alibaba Qwen."""
    set_corrector("qwen")


def test_set_corrector_zen():
    """set_corrector with 'zen' should lock to OpenCode Zen."""
    set_corrector("zen")


def test_split_segment_chunks_hard_size_cap_without_separators():
    """Long transcripts chunk even when STT omits all sentence separators."""
    from app.services.llm_correction import _split_segment_chunks, CHUNK_MAX_CHARS
    from app.models.schemas import Segment

    segs = [
        Segment(float(i), float(i + 1), "ពាក្យ" * 20) for i in range(30)
    ]
    chunks = _split_segment_chunks(segs)
    assert len(chunks) >= 2
    max_seg_len = max(len(s.text) + 1 for s in segs)
    for chunk in chunks:
        assert sum(len(s.text) + 1 for s in chunk) <= CHUNK_MAX_CHARS + max_seg_len
    total = sum(len(c) for c in chunks)
    assert total == len(segs)


def test_split_segment_chunks_respects_sentence_boundaries():
    """Sentence groups stay atomic: no chunk splits inside a sentence."""
    from app.services.llm_correction import _split_segment_chunks
    from app.models.schemas import Segment

    segs = [
        Segment(0.0, 1.0, "ប្រយោគ។"),
        Segment(1.0, 2.0, "បន្ទាប់"),
        Segment(2.0, 3.0, "ទៀត"),
    ]
    chunks = _split_segment_chunks(segs)
    assert chunks == [segs]


def test_split_segment_chunks_keeps_lone_separator_with_previous_chunk():
    """A standalone '។' segment belongs to the sentence before it, never
    becomes its own chunk (an LLM given a lone separator hallucinates)."""
    from app.services.llm_correction import _split_segment_chunks, CHUNK_MAX_CHARS
    from app.models.schemas import Segment

    segs = [Segment(float(i), float(i + 1), "ពាក្យ" * 20) for i in range(20)]
    segs.append(Segment(20.0, 20.2, "។"))
    chunks = _split_segment_chunks(segs)
    assert segs[-1] in chunks[-1], "lone separator must join the previous chunk"
    assert [segs[-1]] not in chunks, "separator must never form its own chunk"
