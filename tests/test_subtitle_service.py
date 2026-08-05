from app.models.schemas import Segment
from app.services.subtitle_service import (
    segments_to_text,
    segments_to_srt,
    segments_to_vtt,
    corrected_text_to_srt,
    _format_timestamp,
)


def test_corrected_text_to_srt_word_by_word_preserves_timestamps():
    segs = [Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក")]
    result = corrected_text_to_srt("សួស្តី អ្នក", segs)
    assert "00:00:00,000 --> 00:00:01,000" in result
    assert "00:00:01,000 --> 00:00:02,000" in result
    assert "សួស្តី" in result
    assert "អ្នក" in result
    assert result.count("-->") == 2


def test_corrected_text_to_srt_replaced_word_keeps_raw_timing():
    segs = [Segment(0.0, 1.0, "ហ្ន"), Segment(1.0, 2.0, "អញ្ចឹង")]
    result = corrected_text_to_srt("ហ្ន អញ្ចឹង", segs)
    assert "ហ្ន" in result
    assert "អញ្ចឹង" in result
    assert "00:00:01,000 --> 00:00:02,000" in result


def test_corrected_text_to_srt_deleted_words_dropped():
    segs = [Segment(0.0, 1.0, "បាន"), Segment(1.0, 2.0, "ហើយ"), Segment(2.0, 3.0, "អ្នក")]
    result = corrected_text_to_srt("អ្នក", segs)
    assert "បាន" not in result
    assert "ហើយ" not in result
    assert "អ្នក" in result


def test_corrected_text_to_srt_joined_words_single_entry():
    segs = [Segment(0.0, 1.0, "អញ"), Segment(1.0, 2.0, "ចឹង")]
    result = corrected_text_to_srt("អញ្ចឹង", segs)
    assert "អញ" in result
    assert "ចឹង" in result


def test_corrected_text_to_srt_no_mid_word_fragments():
    segs = [Segment(0.0, 0.86, "រ្គ"), Segment(0.86, 1.0, "មួយ"), Segment(1.0, 1.3, "អាច")]
    result = corrected_text_to_srt("រុស្ស៊ីមួយអាច", segs)
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    assert entries == ["រុស្ស៊ីមួយ", "អាច"]
    assert "00:00:00,000 --> 00:00:01,000" in result
    assert "00:00:01,000 --> 00:00:01,300" in result


def test_corrected_text_to_srt_splits_merged_complete_words():
    segs = [Segment(float(i), float(i + 1), w) for i, w in enumerate(
        ["ខ្ញុំ", "ជឿ", "ថា", "ពណ៌", "ថៃ", "ហ្នឹង"])]
    result = corrected_text_to_srt("ខ្ញុំជឿថាពណ៌ថៃហ្នឹង", segs)
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    assert entries == ["ខ្ញុំ", "ជឿ", "ថា", "ពណ៌", "ថៃ", "ហ្នឹង"]
    assert "00:00:00,000 --> 00:00:01,000" in result
    assert "00:00:03,000 --> 00:00:04,000" in result
    assert "00:00:05,000 --> 00:00:06,000" in result


def test_corrected_text_to_srt_fragment_word_stays_merged():
    segs = [Segment(0.0, 1.0, "អ"), Segment(1.0, 2.0, "ញ្ច"), Segment(2.0, 3.0, "ឹង")]
    result = corrected_text_to_srt("អញ្ចឹង", segs)
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    assert entries == ["អញ្ចឹង"]
    assert "00:00:00,000 --> 00:00:03,000" in result


def test_corrected_text_to_srt_splits_partial_merge():
    segs = [Segment(0.0, 1.0, "កុំ"), Segment(1.0, 2.0, "ភ្លេច")]
    result = corrected_text_to_srt("កុំភ្លេច", segs)
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    assert entries == ["កុំ", "ភ្លេច"]
    assert "00:00:00,000 --> 00:00:01,000" in result
    assert "00:00:01,000 --> 00:00:02,000" in result


def test_corrected_text_to_srt_splits_vowelless_word():
    segs = [Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក"), Segment(2.0, 3.0, "ទាំង")]
    result = corrected_text_to_srt("សួស្តីអ្នកទាំង", segs)
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    assert entries == ["សួស្តី", "អ្នក", "ទាំង"]
    assert "00:00:01,000 --> 00:00:02,000" in result


def test_corrected_text_to_srt_split_skips_reworded_stretch():
    segs = [Segment(0.0, 1.0, "របស់"), Segment(1.0, 2.0, "អង្គការ"),
            Segment(2.0, 3.0, "សហប្រជាជាតិ"), Segment(3.0, 4.0, "មាន")]
    result = corrected_text_to_srt("របស់បង្ការសហប្រជាជាតិមាន", segs)
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    assert entries == ["របស់បង្ការ", "សហប្រជាជាតិ", "មាន"]
    assert "00:00:02,000 --> 00:00:03,000" in result


def test_corrected_text_to_srt_empty():
    assert corrected_text_to_srt("", [Segment(0.0, 1.0, "x")]) == ""
    assert corrected_text_to_srt("text", []) == ""


def test_corrected_chunks_to_srt_word_by_word_from_fragments():
    from app.services.subtitle_service import corrected_chunks_to_srt
    raw = [
        Segment(0.0, 1.0, "ក"),
        Segment(1.0, 2.0, "ុំ"),
        Segment(2.0, 3.0, "ភ្លេច"),
        Segment(3.0, 4.0, "នៅ"),
        Segment(4.0, 5.0, "ខាង"),
        Segment(5.0, 6.0, "ក្រោយ"),
    ]
    corrected = "កុំភ្លេច នៅខាងក្រោយ។"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    assert entries == ["កុំ", "ភ្លេច", "នៅ", "ខាង", "ក្រោយ។"]
    assert "00:00:00,000 --> 00:00:02,000" in result
    assert "00:00:02,000 --> 00:00:03,000" in result
    assert "00:00:03,000 --> 00:00:04,000" in result
    assert "00:00:05,000 --> 00:00:06,000" in result


def test_corrected_chunks_to_srt_reworded_word_keeps_raw_timing():
    from app.services.subtitle_service import corrected_chunks_to_srt
    raw = [Segment(0.0, 1.0, "ចែម"), Segment(1.0, 2.0, "លេខ"), Segment(2.0, 3.0, "មតិ")]
    corrected = "ចែករំលែកមតិ"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    assert entries == ["ចែករំលែក", "មតិ"]
    assert "00:00:00,000 --> 00:00:02,000" in result
    assert "00:00:02,000 --> 00:00:03,000" in result


def test_corrected_chunks_to_srt_empty():
    from app.services.subtitle_service import corrected_chunks_to_srt
    assert corrected_chunks_to_srt([]) == ""
    assert corrected_chunks_to_srt([("", [Segment(0.0, 1.0, "x")])]) == ""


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


def test_normalize_khmer_variants():
    import app.services.subtitle_service as ss
    assert ss._normalize_khmer_variants("ចាប់ផ្ដើម") == "ចាប់ផ្តើម"
    assert ss._normalize_khmer_variants("ធ្វើឲ្យ") == "ធ្វើឱ្យ"
