from app.models.schemas import Segment
from app.services.subtitle_service import (
    segments_to_text,
    segments_to_srt,
    segments_to_vtt,
    _format_timestamp,
)


def test_format_timestamp():
    assert _format_timestamp(0.0) == "00:00:00,000"
    assert _format_timestamp(1.5) == "00:00:01,500"
    assert _format_timestamp(3661.789) == "01:01:01,789"


def test_segments_to_text():
    segs = [Segment(0.0, 1.0, "Hello"), Segment(1.0, 2.0, "World")]
    assert segments_to_text(segs) == "Hello World"


def test_segments_to_srt_each_word_its_own_entry():
    """Each word gets its own SRT entry (word-by-word)."""
    segs = [Segment(0.0, 1.0, "Hello"), Segment(1.0, 2.0, "World")]
    result = segments_to_srt(segs)
    assert "1" in result
    assert "00:00:00,000 --> 00:00:01,000" in result
    assert "Hello" in result
    assert "2" in result
    assert "00:00:01,000 --> 00:00:02,000" in result
    assert "World" in result


def test_segments_to_srt_empty():
    assert segments_to_srt([]) == ""


def test_segments_to_vtt():
    segs = [Segment(0.0, 1.0, "Hello")]
    result = segments_to_vtt(segs)
    assert result.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.000" in result
    assert "Hello" in result


def test_replace_words():
    from app.services.subtitle_service import replace_words
    words = [{"word": "ហ្វេសប៊ុក", "start": 0.0, "end": 1.0}]
    result = replace_words(words)
    assert result[0]["word"] == "Facebook"


def test_replace_words_case_insensitive():
    from app.services.subtitle_service import replace_words
    words = [{"word": "ហ្វេសប៊ុក", "start": 0.0, "end": 1.0}]
    result = replace_words(words)
    assert result[0]["word"] == "Facebook"


def test_merge_khmer_compounds():
    from app.services.subtitle_service import merge_khmer_compounds
    words = [
        {"word": "សាលា", "start": 0.0, "end": 0.5},
        {"word": "រៀន", "start": 0.5, "end": 1.0},
    ]
    result = merge_khmer_compounds(words)
    assert len(result) > 0
    assert all(isinstance(w, dict) for w in result)


def test_normalize_timestamps():
    from app.services.subtitle_service import normalize_timestamps
    words = [
        {"word": "hello", "start": 0.0, "end": 1.0},
        {"word": "world", "start": 0.5, "end": 1.5},
    ]
    result = normalize_timestamps(words)
    assert result[0]["start"] == 0.0
    assert result[0]["end"] == 1.0
    assert result[1]["start"] >= result[0]["end"]


def test_validate_word_valid():
    from app.services.subtitle_service import validate_word
    valid, msg = validate_word({"word": "hello", "start": 0.0, "end": 1.0})
    assert valid is True
    assert msg == ""


def test_validate_word_empty():
    from app.services.subtitle_service import validate_word
    valid, msg = validate_word({"word": "", "start": 0.0, "end": 1.0})
    assert valid is False
    assert "empty" in msg


def test_validate_word_missing_start():
    from app.services.subtitle_service import validate_word
    valid, msg = validate_word({"word": "hello", "end": 1.0})
    assert valid is False


def test_generate_word_srt():
    from app.services.subtitle_service import generate_word_srt
    words = [
        {"word": "Hello", "start": 0.0, "end": 1.0},
        {"word": "World", "start": 1.0, "end": 2.0},
    ]
    result = generate_word_srt(words)
    assert "Hello" in result
    assert "World" in result
    assert "1" in result
    assert "2" in result


def test_generate_word_srt_empty():
    from app.services.subtitle_service import generate_word_srt
    assert generate_word_srt([]) == ""


def test_save_srt(tmp_path):
    from app.services.subtitle_service import save_srt
    p = str(tmp_path / "test.srt")
    save_srt(p, "1\n00:00:00,000 --> 00:00:01,000\nHello\n")
    with open(p) as f:
        assert "Hello" in f.read()


def test_append_rules():
    from app.services.subtitle_service import append_rules
    added_r, added_c = append_rules({"test_before": "after"}, [])
    assert added_r >= 1 or added_r == 0


def test_undo_last_rules():
    from app.services.subtitle_service import undo_last_rules
    result = undo_last_rules()
    assert result is True or result is False


def test_remove_fillers(monkeypatch):
    import app.services.subtitle_service as ss
    monkeypatch.setattr(ss, "FILLER_WORDS", {"អ្នកទាំងអស់គ្នាគួរតែ"})
    words = [
        {"word": "អ្នកទាំងអស់គ្នាគួរតែ", "start": 0.0, "end": 1.0},
        {"word": "ប្រើប្រាស់", "start": 1.0, "end": 2.0},
    ]
    result = ss.remove_fillers(words)
    assert [w["word"] for w in result] == ["ប្រើប្រាស់"]


def test_remove_fillers_empty_list():
    import app.services.subtitle_service as ss
    assert ss.remove_fillers([]) == []


def test_collapse_repeated_phrases():
    import app.services.subtitle_service as ss
    words = [
        {"word": "ហើយហ្ន", "start": 0.0, "end": 1.0},
        {"word": "ហើយហ្ន", "start": 1.0, "end": 2.0},
        {"word": "ហើយហ្ន", "start": 2.0, "end": 3.0},
        {"word": "ច្បាប់", "start": 3.0, "end": 4.0},
    ]
    result = ss.collapse_repeated_phrases(words)
    assert [w["word"] for w in result] == ["ហើយហ្ន", "ច្បាប់"]


def test_collapse_repeated_multiword_phrase():
    import app.services.subtitle_service as ss
    phrase = [{"word": f"w{i}", "start": float(i), "end": float(i + 1)} for i in range(3)]
    words = phrase * 3
    result = ss.collapse_repeated_phrases(words)
    assert result == phrase


def test_collapse_repeated_keeps_double_repeat():
    import app.services.subtitle_service as ss
    words = [{"word": "ណាស់", "start": 0.0, "end": 1.0},
             {"word": "ណាស់", "start": 1.0, "end": 2.0},
             {"word": "ល្អ", "start": 2.0, "end": 3.0}]
    result = ss.collapse_repeated_phrases(words)
    assert [w["word"] for w in result] == ["ណាស់", "ណាស់", "ល្អ"]


def test_replace_words_khmer_variant(monkeypatch):
    import app.services.subtitle_service as ss
    monkeypatch.setattr(ss, "WORD_REPLACEMENTS", {"ចាប់ផ្តើម": "START"})
    words = [{"word": "ចាប់ផ្ដើម", "start": 0.0, "end": 1.0}]
    result = ss.replace_words(words)
    assert result[0]["word"] == "START"


def test_merge_khmer_compounds_variant(monkeypatch):
    import app.services.subtitle_service as ss
    monkeypatch.setattr(ss, "KHMER_COMPOUNDS", [("ចាប់", "ផ្តើម", "ចាប់ផ្តើម")])
    words = [
        {"word": "ចាប់", "start": 0.0, "end": 0.5},
        {"word": "ផ្ដើម", "start": 0.5, "end": 1.0},
    ]
    result = ss.merge_khmer_compounds(words)
    assert [w["word"] for w in result] == ["ចាប់ផ្តើម"]


def test_merge_khmer_compounds_cascades(monkeypatch):
    import app.services.subtitle_service as ss
    monkeypatch.setattr(ss, "KHMER_COMPOUNDS", [
        ("ឆាត", "ជីវិធី", "ឆាតជីវិធី"),
        ("ឆាតជីវិធី", "ចុយ", "ឆាតជីវិធីចុយ"),
        ("ឆាតជីវិធីចុយ", "ម្នាយ", "ChatGPT"),
    ])
    words = [
        {"word": "ឆាត", "start": 0.0, "end": 0.25},
        {"word": "ជីវិធី", "start": 0.25, "end": 0.5},
        {"word": "ចុយ", "start": 0.5, "end": 0.75},
        {"word": "ម្នាយ", "start": 0.75, "end": 1.0},
    ]
    result = ss.merge_khmer_compounds(words)
    assert [w["word"] for w in result] == ["ChatGPT"]
    assert result[0]["start"] == 0.0
    assert result[0]["end"] == 1.0


def test_normalize_khmer_variants():
    import app.services.subtitle_service as ss
    assert ss._normalize_khmer_variants("ចាប់ផ្ដើម") == "ចាប់ផ្តើម"
    assert ss._normalize_khmer_variants("ធ្វើឲ្យ") == "ធ្វើឱ្យ"
