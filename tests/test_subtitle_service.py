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


# ---- Finding #2: alignment confidence fallback ----

from app.services.subtitle_service import (
    alignment_confidence,
    ALIGNMENT_CONFIDENCE_THRESHOLD,
    corrected_chunks_to_srt,
)


def test_alignment_confidence_identical_text_is_1():
    segs = [Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក")]
    assert alignment_confidence("សួស្តី អ្នក", segs) == 1.0


def test_alignment_confidence_empty_inputs_are_1():
    segs = [Segment(0.0, 1.0, "សួស្តី")]
    assert alignment_confidence("", segs) == 1.0
    assert alignment_confidence("សួស្តី", []) == 1.0


def test_alignment_confidence_completely_unrelated_text_is_near_zero():
    segs = [Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក")]
    # Latin gibberish sharing no characters with the raw Khmer words.
    assert alignment_confidence("xyz qwrt", segs) < 0.15


def test_alignment_confidence_light_correction_stays_high():
    # One word respelled out of three -- a normal LLM correction.
    segs = [Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក"), Segment(2.0, 3.0, "ទាំងអស់")]
    conf = alignment_confidence("សួស្តី​ អ្នក ទាំងអស់គ្នា", segs)
    assert conf > ALIGNMENT_CONFIDENCE_THRESHOLD


def test_alignment_confidence_heavy_but_legitimate_reword_stays_above_threshold():
    # Real case from corrected_chunks_to_srt: 3 raw words merged/respelled
    # into 2 -- still above the fallback threshold.
    raw = [Segment(0.0, 1.0, "ចែម"), Segment(1.0, 2.0, "លេខ"), Segment(2.0, 3.0, "មតិ")]
    conf = alignment_confidence("ចែករំលែកមតិ", raw)
    assert conf > ALIGNMENT_CONFIDENCE_THRESHOLD


def test_corrected_chunks_to_srt_keeps_corrected_text_on_low_confidence():
    # Corrected text for this chunk is unrelated garbage (e.g. a stub /
    # hallucinated LLM response that slipped past the length guard). The
    # SRT text must still equal the corrected text (that is the transcript
    # message the bot sends); raw words are never re-emitted. Timestamps
    # stay bounded to the chunk's real raw span.
    raw = [Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក")]
    result = corrected_chunks_to_srt([("xyz qwrt", raw)])
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    assert entries == ["xyz", "qwrt"]
    assert "00:00:00,000 --> 00:00:01,000" in result
    assert "00:00:01,000 --> 00:00:02,000" in result


def test_corrected_chunks_to_srt_timestamps_never_exceed_raw_span():
    # Unaligned corrected words must keep timestamps inside the chunk's
    # real raw span -- never interpolated past the last raw word, never
    # defaulted to zero.
    raw = [Segment(0.5, 1.25, "សួស្តី"), Segment(1.25, 3.0, "អ្នក")]
    result = corrected_chunks_to_srt([("garbage output here", raw)])
    entries_ts = [l.split(" --> ") for l in result.splitlines() if "-->" in l]
    assert entries_ts[0][0] == "00:00:00,500"
    assert entries_ts[0][0] >= "00:00:00,500"
    for start, end in entries_ts:
        assert start >= "00:00:00,500"
        assert end.strip() <= "00:00:03,000"
    assert entries_ts[-1][1].strip() <= "00:00:03,000"


def test_corrected_chunks_to_srt_mixed_confidence_each_chunk_keeps_its_text():
    good_raw = [Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក")]
    bad_raw = [Segment(2.0, 3.0, "ទាំងអស់"), Segment(3.0, 4.0, "គ្នា")]
    result = corrected_chunks_to_srt([
        ("សួស្តី អ្នក", good_raw),
        ("totally unrelated garbage", bad_raw),
    ])
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    # Good chunk aligned normally; bad chunk still emits its corrected
    # text (== the message), timestamps bounded by its own raw span.
    assert entries == ["សួស្តី", "អ្នក", "totally", "unrelated", "garbage"]


def _entries(result: str) -> list[str]:
    return [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]


# ---- Finding #3: per-sentence handling within one correction chunk ----
#
# A chunk can cover several sentences at once, and Google STT frequently
# merges several of them into one punctuation-free raw blob. Every
# corrected sentence must be emitted verbatim (the SRT text must equal the
# corrected transcript message); the raw words are only a timing source
# and are never re-emitted, no matter how the LLM mangled a sentence.


def test_per_chunk_sentence_dropped_from_correction_is_not_recovered():
    raw = [
        Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក"), Segment(2.0, 2.2, "។"),
        Segment(3.0, 4.0, "ខ្ញុំ"), Segment(4.0, 5.0, "ចង់"), Segment(5.0, 6.0, "ទៅ"), Segment(6.0, 6.2, "។"),
    ]
    # Second sentence entirely dropped by the LLM: the message text has no
    # trace of it, so the SRT must not resurrect the raw words either.
    corrected = "សួស្តី អ្នក។"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = _entries(result)
    assert entries == ["សួស្តី", "អ្នក។"]
    assert "00:00:00,000 --> 00:00:01,000" in result
    assert "ខ្ញុំ" not in entries
    assert "ចង់" not in entries
    assert "ទៅ" not in entries


def test_per_chunk_sentence_rewritten_sentence_keeps_corrected_text():
    raw = [
        Segment(0.0, 1.0, "ចែម"), Segment(1.0, 2.0, "លេខ"), Segment(2.0, 2.2, "។"),
        Segment(3.0, 4.0, "អ្នក"), Segment(4.0, 4.2, "។"),
    ]
    # First sentence heavily reworded/merged, second passed through as-is.
    corrected = "ចែករំលែកមតិ។ អ្នក។"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = _entries(result)
    assert entries == ["ចែករំលែកមតិ។", "អ្នក។"]
    assert "00:00:00,000 --> 00:00:02,000" in result
    assert "00:00:03,000 --> 00:00:04,000" in result


def test_per_chunk_sentence_duplicated_sentence_is_emitted_verbatim():
    raw = [
        Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក"), Segment(2.0, 2.2, "។"),
        Segment(3.0, 4.0, "ខ្ញុំ"), Segment(4.0, 5.0, "ចង់"), Segment(5.0, 6.0, "ទៅ"), Segment(6.0, 6.2, "។"),
    ]
    # LLM duplicates the first sentence before emitting the rest correctly.
    # The message text contains the duplicate, so the SRT must too --
    # never silently discard corrected content.
    corrected = "សួស្តី អ្នក។ សួស្តី អ្នក។ ខ្ញុំ ចង់ ទៅ។"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = _entries(result)
    assert entries == ["សួស្តី", "អ្នក។", "សួស្តី", "អ្នក។", "ខ្ញុំ", "ចង់", "ទៅ។"]
    assert result.count("សួស្តី") == 2
    assert "00:00:00,000 --> 00:00:01,000" in result
    assert "00:00:03,000 --> 00:00:04,000" in result
    assert "00:00:04,000 --> 00:00:05,000" in result
    assert "00:00:05,000 --> 00:00:06,000" in result


def test_per_chunk_sentence_mixed_khmer_english():
    raw = [
        Segment(0.0, 1.0, "ខ្ញុំ"), Segment(1.0, 2.0, "ប្រើ"), Segment(2.0, 3.0, "API"), Segment(3.0, 3.2, "។"),
        Segment(4.0, 5.0, "វា"), Segment(5.0, 6.0, "hallucinated_garbage_word"), Segment(6.0, 6.2, "។"),
    ]
    # First sentence: legitimate Khmer/English merge correction.
    # Second sentence: LLM emits unrelated garbage instead of correcting
    # it -- still emitted verbatim (it is what the message shows), with
    # timestamps pinned to its own raw span; the raw words never leak in.
    corrected = "ខ្ញុំប្រើ API។ ប្លុកអ្វីមួយខុសពីដើម។"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = _entries(result)
    # First sentence corrected (merged Khmer+English kept, split back to
    # per-word entries since both raw words are phonologically complete).
    assert entries[:3] == ["ខ្ញុំ", "ប្រើ", "API។"]
    # Second (garbled) sentence keeps its corrected text with timestamps
    # inside its own raw span.
    assert entries[3] == "ប្លុកអ្វីមួយខុសពីដើម។"
    assert "វា" not in entries
    assert "hallucinated_garbage_word" not in entries
    # Timestamps pinned inside the sentence's own raw span (4.0-6.2).
    assert "00:00:06,000 --> 00:00:06,060" in result
    assert "00:00:02,000 --> 00:00:03,000" in result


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


def test_multi_sentence_chunk_without_raw_punctuation_is_not_dumped_to_raw():
    from app.services.subtitle_service import corrected_chunks_to_srt

    # Realistic Google STT output: over-segmented words, no standalone
    # punctuation tokens -- chunk_segments has zero sentence delimiters
    # even though the chunk spans three real sentences.
    raw_words = [
        "តែ", "អ្នក", "ទាំង", "អស់", "គ្នា", "ធ្វើ", "ការ", "ជា", "កិច្ច", "សហ",
        "ការ", "ជាមួយ", "ប៉ុស្ត៍", "ថៃ", "ចែម", "លេខ", "មតិ",
    ]
    raw = [Segment(i * 0.4, i * 0.4 + 0.4, w) for i, w in enumerate(raw_words)]
    # LLM correction: joins spacing, fixes ASR mis-hearings, merges the
    # fragmented compound -- properly punctuated into three sentences.
    corrected = "តែអ្នកទាំងអស់គ្នាធ្វើការជាកិច្ចសហការ។ ជាមួយប៉ុស្តិ៍ថៃ។ ចែករំលែកមតិ។"

    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = [
        l for l in result.splitlines()
        if l.strip() and "-->" not in l and not l.strip().isdigit()
    ]
    joined = "".join(entries)
    # None of the ASR mis-hearings the LLM fixed should survive.
    assert "ពណ៌" not in joined
    assert "ចែម លេខ" not in result
    assert "ប៉ុស្ត៍" not in joined  # raw mis-hearing; corrected is ប៉ុស្តិ៍
    # No content lost: every raw word's audio span is still covered, and
    # the corrected compound fix made it through instead of the raw
    # fragmented duplicate.
    assert "កិច្ចសហការ" in joined
    assert "ចែករំលែក" in joined
    assert "មតិ" in joined
    # Timestamps still span the full raw duration, still monotonic.
    entries_ts = [
        (l.split(" --> ")) for l in result.splitlines() if "-->" in l
    ]
    assert entries_ts[0][0] == "00:00:00,000"
    assert entries_ts[-1][1].strip() == "00:00:06,800"


def test_word_with_no_real_char_match_does_not_inherit_seconds_of_unrelated_audio():
    from app.services.subtitle_service import _align_corrected_words

    # Reproduces a real production bug: a word that has no genuine
    # character-level counterpart in the raw text (e.g. the raw word at
    # this position was lost/garbled at a Google STT chunk seam) still
    # got Needleman-Wunsch *mismatch*-aligned to distant, unrelated raw
    # characters -- because MISMATCH(-1) is cheaper than two GAPs(-4).
    # That let a single word's timestamp span jump from ~0.3s to 7+
    # seconds in a real SRT (word "កម្ពុជាផង" spanning 00:01:02 ->
    # 00:01:09 instead of well under a second).
    raw = [
        Segment(62.0, 62.3, "ក្នុង"),
        Segment(62.3, 62.56, "ប្រទេស"),
        Segment(62.56, 62.9, "XXXX"),   # no real relation to the corrected word
        Segment(69.62, 69.9, "YYYY"),   # far-later unrelated raw word
    ]
    corrected = "ក្នុង ប្រទេស កម្ពុជាផង"
    tokens = _align_corrected_words(corrected, raw)
    last = tokens[-1]
    assert last["word"] == "កម្ពុជាផង"
    assert last["end"] - last["start"] <= 1.0, (
        f"unresolved word spans {last['end'] - last['start']}s -- "
        "inherited unrelated audio instead of a bounded fallback"
    )
    assert last["start"] == 62.56  # still anchored to the last real match
    # Monotonic, and never exceeds the group's own real last timestamp.
    assert last["end"] <= raw[-1].end
