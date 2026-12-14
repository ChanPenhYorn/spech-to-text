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


def test_parse_segments_json_plain():
    from app.services.llm_correction import _parse_segments_json

    content = (
        '{"segments": ['
        '{"start": 0.0, "end": 3.5, "text": "សួស្តីអ្នកទាំងអស់គ្នា"},'
        '{"start": 3.5, "end": 6.0, "text": "ថ្ងៃនេះខ្ញុំនឹងបង្ហាញ"}'
        "]}"
    )
    segs = _parse_segments_json(content)
    assert segs is not None
    assert len(segs) == 2
    assert segs[0]["text"] == "សួស្តីអ្នកទាំងអស់គ្នា"
    assert segs[0]["start"] == 0.0
    assert segs[0]["end"] == 3.5


def test_parse_segments_json_markdown_fence():
    from app.services.llm_correction import _parse_segments_json

    content = '```json\n{"segments": [{"start": 1.0, "end": 2.0, "text": "Flutter"}]}\n```'
    segs = _parse_segments_json(content)
    assert segs is not None
    assert segs[0]["text"] == "Flutter"


def test_parse_segments_json_with_stray_prose():
    from app.services.llm_correction import _parse_segments_json

    content = 'Here you go: {"segments": [{"start": 0.0, "end": 1.0, "text": "API"}]}'
    segs = _parse_segments_json(content)
    assert segs is not None
    assert segs[0]["text"] == "API"


def test_parse_segments_json_ignores_empty_texts():
    from app.services.llm_correction import _parse_segments_json

    content = '{"segments": [{"start": 0.0, "end": 1.0, "text": "  "}]}'
    assert _parse_segments_json(content) is None


def test_parse_segments_json_invalid_returns_none():
    from app.services.llm_correction import _parse_segments_json

    assert _parse_segments_json("not json at all") is None
    assert _parse_segments_json('{"foo": "bar"}') is None
    assert _parse_segments_json("") is None


def test_extract_corrected_text_joins_segments():
    from app.services.llm_correction import _extract_corrected_text

    content = (
        '{"segments": ['
        '{"start": 0.0, "end": 3.5, "text": "សួស្តីអ្នកទាំងអស់គ្នា"},'
        '{"start": 3.5, "end": 6.0, "text": "ថ្ងៃនេះខ្ញុំនឹងបង្ហាញ"}'
        "]}"
    )
    assert _extract_corrected_text(content) == (
        "សួស្តីអ្នកទាំងអស់គ្នា ថ្ងៃនេះខ្ញុំនឹងបង្ហាញ"
    )


def test_extract_corrected_text_falls_back_to_raw():
    from app.services.llm_correction import _extract_corrected_text

    raw = " សួស្តី អ្នក ទាំង អស់ គ្នា "
    assert _extract_corrected_text(raw) == "សួស្តី អ្នក ទាំង អស់ គ្នា"


def test_extract_corrected_text_strips_markdown_fence():
    from app.services.llm_correction import _extract_corrected_text

    content = '```text\nសួស្តីអ្នកទាំងអស់គ្នា ថ្ងៃនេះ\n```'
    assert _extract_corrected_text(content) == (
        "សួស្តីអ្នកទាំងអស់គ្នា ថ្ងៃនេះ"
    )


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


def test_safe_correct_chunk_keeps_corrected_when_reasonable(monkeypatch):
    from app.services.llm_correction import _safe_correct_chunk

    monkeypatch.setattr(
        "app.services.llm_correction._correct_via_cascade",
        lambda t: "សួស្តីអ្នកទាំងអស់គ្នា" + t[:80],
    )
    text = "ពាក្យ" * 40
    out = _safe_correct_chunk(text)
    assert out.startswith("សួស្តីអ្នកទាំងអស់គ្នា")


def test_safe_correct_chunk_falls_back_to_raw_on_stub(monkeypatch):
    """An LLM stub response (e.g. 3 chars) must NOT replace the chunk."""
    from app.services.llm_correction import _safe_correct_chunk

    monkeypatch.setattr(
        "app.services.llm_correction._correct_via_cascade",
        lambda t: "។",
    )
    text = "ពាក្យ" * 40
    assert _safe_correct_chunk(text) == text


def test_safe_correct_chunk_keeps_raw_when_cascade_returns_original(monkeypatch):
    from app.services.llm_correction import _safe_correct_chunk

    monkeypatch.setattr(
        "app.services.llm_correction._correct_via_cascade",
        lambda t: t,
    )
    text = "ពាក្យ" * 40
    assert _safe_correct_chunk(text) == text


def test_safe_correct_chunk_short_input_never_guarded(monkeypatch):
    """Tiny chunks (separators etc.) pass through unmodified."""
    from app.services.llm_correction import _safe_correct_chunk

    monkeypatch.setattr(
        "app.services.llm_correction._correct_via_cascade",
        lambda t: "។",
    )
    assert _safe_correct_chunk("។") == "។"
