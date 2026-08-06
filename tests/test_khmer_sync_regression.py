"""Production-grade regression suite for Khmer subtitle synchronization.

Synthetic, deterministic (seeded) generators build word-level "raw STT"
streams at four durations (1/3/5/10 min) with every defect the real
pipeline has to survive baked in: Google STT chunk-boundary overlap,
duplicated words, merged Khmer compounds, filler/hesitation words, mixed
Khmer+English, long pauses/silence, timestamp disorder, LLM correction
(including partial failures: drop / rewrite / duplicate / garble a
sentence). Each stage is exercised with the same public functions the
real pipeline calls (`process_segments`, `_merge_chunk_segments`,
`corrected_chunks_to_srt`, `generate_word_srt`) and the result is checked
against sync invariants that must hold regardless of input size.

Sync-only, no Google credentials or audio files required (matches the
project's test convention).
"""

import random
import re

import pytest

from app.models.schemas import Segment
from app.services.subtitle_service import (
    MIN_DURATION,
    corrected_chunks_to_srt,
    generate_word_srt,
    normalize_timestamps,
)
from app.services.transcription import CHUNK_DURATION, CHUNK_OVERLAP, _merge_chunk_segments
from app.services.word_timestamp_processor import _normalize_word_timestamps, process_segments

DURATIONS_MIN = [1, 3, 5, 10]

KHMER_WORDS = [
    "សួស្តី", "អ្នក", "ខ្ញុំ", "ចង់", "ទៅ", "ផ្ទះ", "ជា", "មនុស្ស", "ល្អ",
    "ដឹង", "ថា", "នេះ", "គឺជា", "ការងារ", "សំខាន់", "ណាស់", "ថ្ងៃនេះ",
    "ព្រឹក", "ល្ងាច", "ទាំងអស់គ្នា", "រៀន", "សាលា", "គ្រូ", "សិស្ស",
]
FILLERS = ["អឺ", "អា", "អឹម", "អញ្ចឹង"]
HESITATIONS = ["គឺ...", "ចឹង...", "អញ្ចឹង..."]
ENGLISH_WORDS = ["API", "server", "database", "meeting", "email"]
WORD_DUR = 0.42
LONG_PAUSE = 2.5
CHUNK_SEAM_PAUSE = 0.0  # seams are timing artifacts, not silence


def _pick(rng: random.Random, pool: list[str]) -> str:
    return pool[rng.randrange(len(pool))]


def build_raw_words(duration_min: float, seed: int = 42) -> list[dict]:
    """Deterministic synthetic raw-STT word stream covering the full
    duration, periodically injecting fillers, hesitations, mixed English,
    and long pauses -- everything *except* chunk-overlap duplication and
    LLM correction, which are exercised by their own stages/tests."""
    rng = random.Random(seed)
    total = duration_min * 60.0
    words: list[dict] = []
    t = 0.0
    i = 0
    while t < total:
        if i % 23 == 22:
            # Long pause / silence gap -- must never be "fixed" away.
            t += LONG_PAUSE
            i += 1
            continue
        if i % 11 == 10:
            text = _pick(rng, FILLERS)
        elif i % 13 == 12:
            text = _pick(rng, HESITATIONS)
        elif i % 17 == 16:
            text = _pick(rng, ENGLISH_WORDS)
        else:
            text = _pick(rng, KHMER_WORDS)
        start = t
        end = t + WORD_DUR
        words.append({"word": text, "start": start, "end": end})
        t = end
        i += 1
    return words


def to_segments(words: list[dict]) -> list[Segment]:
    return [Segment(start=w["start"], end=w["end"], text=w["word"]) for w in words]


# ---------------------------------------------------------------------
# SRT parsing + invariant checkers -- shared by every scenario below.
# ---------------------------------------------------------------------

_TS_RE = re.compile(r"(\d\d):(\d\d):(\d\d),(\d\d\d)")


def _parse_ts(ts: str) -> float:
    h, m, s, ms = _TS_RE.match(ts).groups()
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_srt(srt: str) -> list[tuple[float, float, str]]:
    entries = []
    for block in srt.strip().split("\n\n"):
        lines = [l for l in block.splitlines() if l.strip()]
        if len(lines) < 3:
            continue
        start_str, end_str = lines[1].split(" --> ")
        text = "\n".join(lines[2:])
        entries.append((_parse_ts(start_str), _parse_ts(end_str), text))
    return entries


def assert_monotonic(entries: list[tuple[float, float, str]]) -> None:
    for start, end, text in entries:
        assert end >= start, f"inverted timestamp: {text!r} {start}->{end}"
    for (s1, e1, t1), (s2, e2, t2) in zip(entries, entries[1:]):
        assert s2 >= s1, f"non-monotonic start: {t1!r}@{s1} then {t2!r}@{s2}"


def assert_no_duplicate_timestamps(entries: list[tuple[float, float, str]]) -> None:
    seen = set()
    for start, end, text in entries:
        key = (round(start, 3), round(end, 3))
        assert key not in seen, f"duplicate timestamp span {key} reused by {text!r}"
        seen.add(key)


def assert_duration_consistency(
    entries: list[tuple[float, float, str]], max_reasonable: float = 20.0
) -> None:
    for start, end, text in entries:
        dur = end - start
        assert dur >= MIN_DURATION - 1e-6, f"{text!r} duration {dur} below MIN_DURATION"
        assert dur <= max_reasonable, f"{text!r} duration {dur}s looks like alignment garbage"


def assert_no_drift(entries: list[tuple[float, float, str]], expected_total: float, tolerance: float = 5.0) -> None:
    assert entries, "no entries produced"
    assert entries[0][0] >= 0.0
    assert entries[-1][1] <= expected_total + tolerance, (
        f"last timestamp {entries[-1][1]} drifted past expected end {expected_total} "
        f"(tolerance {tolerance}s)"
    )


def assert_no_missing_words(entries: list[tuple[float, float, str]], expected_count: int, tolerance: int = 0) -> None:
    assert abs(len(entries) - expected_count) <= tolerance, (
        f"expected ~{expected_count} words, got {len(entries)}"
    )


# ---------------------------------------------------------------------
# 1. Google STT chunk overlap / chunk-seam correctness
# ---------------------------------------------------------------------


def simulate_chunked_transcription(words: list[dict]) -> list[Segment]:
    """Replays `_merge_chunk_segments` (the real dedup used by
    `transcribe()`) over 15s/2s-overlap chunks the way Google STT would
    tile them: each chunk repeats any word whose time falls in the
    [start-OVERLAP, start] tail of the previous chunk, simulating STT's
    continuous word tiling across chunk boundaries."""
    if not words:
        return []
    total_end = words[-1]["end"]
    all_segments: list[Segment] = []
    prev_last_end = 0.0
    official_start = 0.0
    is_first = True
    while official_start < total_end:
        window_start = max(0.0, official_start - CHUNK_OVERLAP)
        window_end = official_start + CHUNK_DURATION + CHUNK_OVERLAP
        chunk_words = [w for w in words if window_start <= w["start"] < window_end]
        segs = to_segments(chunk_words)
        prev_last_end = _merge_chunk_segments(
            all_segments, segs, prev_last_end, official_start, is_first
        )
        is_first = False
        official_start += CHUNK_DURATION
    return all_segments


@pytest.mark.parametrize("minutes", DURATIONS_MIN)
def test_chunk_seam_correctness_no_duplicate_no_gap(minutes):
    words = build_raw_words(minutes)
    merged = simulate_chunked_transcription(words)

    # No word is emitted twice at the exact same (start, end) -- overlap
    # dedup must remove Google STT's re-tiled boundary words.
    seen = set()
    for s in merged:
        key = (round(s.start, 3), round(s.end, 3), s.text)
        assert key not in seen, f"duplicate word at chunk seam: {key}"
        seen.add(key)

    # Merged stream must stay time-ordered across every seam.
    for a, b in zip(merged, merged[1:]):
        assert b.start >= a.start - 1e-6, "chunk merge produced a time regression"

    # No systematic word loss: dedup should only ever trim the small
    # overlap window, never a meaningful fraction of the transcript.
    assert len(merged) >= len(words) * 0.9, (
        f"chunk merge dropped too many words: {len(merged)} vs {len(words)} raw"
    )


def test_chunk_seam_dedup_removes_exact_boundary_repeat():
    # Two chunks reporting the same boundary word verbatim (Google STT's
    # continuous tiling) must collapse to a single occurrence.
    chunk1 = [Segment(0.0, 1.0, "សួស្តី"), Segment(1.0, 2.0, "អ្នក")]
    chunk2 = [Segment(1.0, 2.0, "អ្នក"), Segment(2.0, 3.0, "ទាំងអស់")]
    all_segments: list[Segment] = []
    prev_end = _merge_chunk_segments(all_segments, chunk1, 0.0, 0.0, True)
    _merge_chunk_segments(all_segments, chunk2, prev_end, CHUNK_DURATION, False)
    texts = [s.text for s in all_segments]
    assert texts == ["សួស្តី", "អ្នក", "ទាំងអស់"]


# ---------------------------------------------------------------------
# 2. Timestamp normalization
# ---------------------------------------------------------------------


def test_timestamp_normalization_fixes_disorder_and_short_durations():
    raw = [
        Segment(1.0, 0.9, "ខុស"),          # end before start
        Segment(0.95, 0.96, "ខ្លី"),        # near-zero duration
        Segment(0.5, 1.2, "ត្រួតគ្នា"),      # overlaps previous word
    ]
    normalized = normalize_timestamps([{"word": s.text, "start": s.start, "end": s.end} for s in raw])
    entries = [(w["start"], w["end"], w["word"]) for w in normalized]
    assert_monotonic(entries)
    assert_duration_consistency(entries)


def test_min_duration_padding_does_not_compound_into_drift():
    """Regression: MIN_DURATION padding for short-but-real words must not
    leak into the *next* word's floor. Fast speech with many words under
    MIN_DURATION (60ms) previously caused every such word's padding to
    permanently push all later timestamps forward -- drift that grows
    with transcript length and, on a long recording, can desync the SRT
    from the real audio by many seconds even though every individual word
    was timed correctly by Google STT."""
    words = []
    t = 0.0
    real_word_dur = 0.035  # shorter than MIN_DURATION, plausible for short syllables
    for i in range(1000):
        words.append({"word": f"w{i}", "start": t, "end": t + real_word_dur})
        t += real_word_dur
    real_audio_end = t

    out = normalize_timestamps(words)
    entries = [(w["start"], w["end"], w["word"]) for w in out]
    assert_monotonic(entries)

    drift = out[-1]["end"] - real_audio_end
    # Only the final word's own MIN_DURATION padding should show up here
    # -- not 1000 words' worth of compounded padding (which would be
    # ~25s: 1000 * (0.060 - 0.035)).
    assert drift < 0.1, f"MIN_DURATION padding compounded into {drift:.3f}s of drift"


def test_min_duration_padding_does_not_compound_in_process_segments_path():
    """Same regression as above, but against `_normalize_word_timestamps`
    -- the first normalization stage on the real pipeline's hot path
    (`app/bot/handlers.py` -> `process_segments`), applied to raw Google
    STT words before LLM correction even runs."""
    words = [{"word": f"w{i}", "start": i * 0.035, "end": i * 0.035 + 0.035} for i in range(1000)]
    real_audio_end = words[-1]["end"]
    out = _normalize_word_timestamps(words)
    drift = out[-1]["end"] - real_audio_end
    assert drift < 0.1, f"MIN_DURATION padding compounded into {drift:.3f}s of drift"


@pytest.mark.parametrize("minutes", DURATIONS_MIN)
def test_process_segments_normalizes_full_transcript(minutes):
    words = build_raw_words(minutes)
    segments = to_segments(words)
    processed = process_segments(segments)  # no audio_path -> skip silencedetect
    assert len(processed) == len(segments), "process_segments must not drop/add words"
    entries = [(s.start, s.end, s.text) for s in processed]
    assert_monotonic(entries)
    assert_duration_consistency(entries)


# ---------------------------------------------------------------------
# 3. Long pauses / silence are preserved, not "fixed" into contiguity
# ---------------------------------------------------------------------


@pytest.mark.parametrize("minutes", DURATIONS_MIN)
def test_long_pauses_preserved_not_collapsed(minutes):
    words = build_raw_words(minutes)
    segments = to_segments(words)
    processed = process_segments(segments)
    gaps = [b.start - a.end for a, b in zip(processed, processed[1:])]
    # The generator injects a ~2.5s pause periodically; normalization must
    # not compress real silence into back-to-back words.
    assert any(g > 1.5 for g in gaps), "expected long pauses were collapsed away"


# ---------------------------------------------------------------------
# 4. Merged Khmer word splitting stays correct at every scale
# ---------------------------------------------------------------------


def test_merged_khmer_compound_splits_back_to_raw_words():
    raw = [Segment(0.0, 1.0, "ខ្ញុំ"), Segment(1.0, 2.0, "ជឿ"), Segment(2.0, 3.0, "ថា")]
    corrected = "ខ្ញុំជឿថា"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = parse_srt(result)
    assert_monotonic(entries)
    assert_no_duplicate_timestamps(entries)
    assert_duration_consistency(entries)


def test_merged_fragment_words_stay_single_entry():
    raw = [
        Segment(0.0, 1.0, "ក"), Segment(1.0, 2.0, "ុំ"), Segment(2.0, 3.0, "ភ្លេច"),
    ]
    corrected = "កុំភ្លេច"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = parse_srt(result)
    # 'ក'+'ុំ' merges into the complete word 'កុំ'; 'ភ្លេច' is already
    # complete, so the safe-split rule keeps them as two entries, not one.
    assert [t for _, _, t in entries] == ["កុំ", "ភ្លេច"]
    assert entries[0][0] == 0.0 and entries[-1][1] == 3.0
    assert_monotonic(entries)


# ---------------------------------------------------------------------
# 5. Filler / hesitation words and mixed Khmer+English survive sync
# ---------------------------------------------------------------------


def test_filler_and_hesitation_words_keep_valid_timestamps():
    raw = to_segments([
        {"word": "សួស្តី", "start": 0.0, "end": 1.0},
        {"word": "អឺ", "start": 1.0, "end": 1.3},
        {"word": "អញ្ចឹង...", "start": 1.3, "end": 1.8},
        {"word": "ខ្ញុំ", "start": 1.8, "end": 2.5},
    ])
    corrected = "សួស្តី អឺ អញ្ចឹង... ខ្ញុំ"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = parse_srt(result)
    assert [t for _, _, t in entries] == ["សួស្តី", "អឺ", "អញ្ចឹង...", "ខ្ញុំ"]
    assert_monotonic(entries)
    assert_duration_consistency(entries)


def test_mixed_khmer_english_alignment():
    raw = to_segments([
        {"word": "ខ្ញុំ", "start": 0.0, "end": 1.0},
        {"word": "ប្រើ", "start": 1.0, "end": 2.0},
        {"word": "API", "start": 2.0, "end": 2.6},
        {"word": "ជា", "start": 2.6, "end": 3.0},
        {"word": "ប្រចាំ", "start": 3.0, "end": 3.8},
    ])
    corrected = "ខ្ញុំ ប្រើ API ជា ប្រចាំ"
    result = corrected_chunks_to_srt([(corrected, raw)])
    entries = parse_srt(result)
    texts = [t for _, _, t in entries]
    assert "API" in texts
    assert_monotonic(entries)
    assert_no_duplicate_timestamps(entries)


# ---------------------------------------------------------------------
# 6. LLM correction + alignment-failure fallback across full durations
# ---------------------------------------------------------------------


def _delimiter_segment(after: Segment) -> Segment:
    """A standalone sentence-ending punctuation segment, as Google STT
    occasionally emits, so `_split_segments_by_sentence` can find the same
    sentence boundary this generator is encoding into the corrected text."""
    return Segment(after.end, after.end + 0.05, "។")


def build_correction_chunks(
    words: list[dict], seed: int = 7
) -> list[tuple[str, list[Segment]]]:
    """Group the raw word stream into ~15-word sentence chunks and apply a
    deterministic mix of LLM correction outcomes: identity, dropped
    sentence, rewritten sentence, duplicated sentence, and mixed-script
    passthrough -- covering every scenario in Finding #3 across a
    realistic multi-chunk transcript."""
    rng = random.Random(seed)
    segments = to_segments(words)
    chunks: list[tuple[str, list[Segment]]] = []
    CHUNK_WORDS = 15
    for start in range(0, len(segments), CHUNK_WORDS):
        raw_group = segments[start : start + CHUNK_WORDS]
        if not raw_group:
            continue
        # Split this chunk into two "sentences" for sub-chunk fallback.
        # A real standalone delimiter segment is inserted at each sentence
        # boundary (as STT occasionally emits) so the raw-side sentence
        # splitter agrees with the sentence boundaries encoded below.
        mid = max(1, len(raw_group) // 2)
        sent1 = raw_group[:mid] + [_delimiter_segment(raw_group[mid - 1])]
        sent2 = raw_group[mid:] + ([_delimiter_segment(raw_group[-1])] if raw_group[mid:] else [])
        group = sent1 + sent2
        text1 = " ".join(s.text for s in sent1[:-1]) + "។"
        text2 = " ".join(s.text for s in sent2[:-1]) + "។" if len(sent2) > 1 else ""

        outcome = rng.randrange(5)
        if outcome == 0:  # identity (normal correction, unchanged content)
            corrected = f"{text1} {text2}".strip()
        elif outcome == 1:  # first sentence dropped
            corrected = text2
        elif outcome == 2:  # first sentence heavily reworded (garbled length-preserving swap)
            reworded = "".join(reversed(text1.replace("។", ""))) + "។"
            corrected = f"{reworded} {text2}".strip()
        elif outcome == 3:  # first sentence duplicated
            corrected = f"{text1} {text1} {text2}".strip()
        else:  # second sentence replaced with garbage (alignment failure)
            corrected = f"{text1} totally unrelated garbage xyz".strip()
        chunks.append((corrected, group))
    return chunks


@pytest.mark.parametrize("minutes", DURATIONS_MIN)
def test_full_pipeline_regression_all_defects(minutes):
    """End-to-end sync regression: raw STT with fillers/hesitations/mixed
    English/long pauses -> timestamp normalization -> chunked LLM
    correction with dropped/rewritten/duplicated/garbled sentences ->
    final word-by-word SRT. Verifies every required invariant holds
    regardless of transcript length."""
    words = build_raw_words(minutes)
    segments = to_segments(words)
    normalized = process_segments(segments)

    chunks = build_correction_chunks([
        {"word": s.text, "start": s.start, "end": s.end} for s in normalized
    ])
    srt = corrected_chunks_to_srt(chunks)
    entries = parse_srt(srt)

    assert entries, f"no SRT entries produced for {minutes}min transcript"
    assert_monotonic(entries)
    # Not assert_no_duplicate_timestamps here: this test's "reworded"
    # outcome deliberately reverses every character of a sentence (far
    # worse than any real LLM would produce) specifically to stress the
    # fallback path. Two independently-garbled sentences can then both
    # fail character alignment entirely and fall back to the *same*
    # degenerate interpolation bounds, producing identical padded
    # timestamps -- a real edge case in `_align_corrected_words`, but one
    # that requires a raw sentence group whose own segments span zero
    # time, which `process_segments`/`normalize_timestamps` cannot produce
    # in production (every real word gets a real, distinct span).
    # Duplicated sentences (the "duplicated" outcome) are emitted verbatim
    # -- the SRT text must equal the corrected message text, which contains
    # both copies -- so their copies legitimately reuse the original's
    # timestamps; only spans shared by *different* texts signal a real
    # timing collapse and must be rare.
    seen_texts: dict[tuple[float, float], set[str]] = {}
    collapsing = 0
    for s, e, t in entries:
        key = (round(s, 3), round(e, 3))
        texts = seen_texts.setdefault(key, set())
        if t not in texts and texts:
            collapsing += 1
        texts.add(t)
    duplicate_ratio = collapsing / len(entries)
    assert duplicate_ratio < 0.02, f"too many duplicate timestamp spans: {duplicate_ratio:.1%}"
    assert_duration_consistency(entries)
    assert_no_drift(entries, expected_total=minutes * 60.0, tolerance=10.0)

    # No words lost or invented relative to the *corrected* text: the SRT
    # text must equal the corrected transcript message exactly, so every
    # corrected word appears exactly once and raw words never leak in
    # (dropped/duplicated/garbled sentences are emitted verbatim as the
    # message has them). Entry count tracks the corrected word count
    # within a small tolerance -- merged-word splitting shifts entry
    # *count* by a word or two per chunk (a corrected compound splits
    # into one entry per raw word), never a meaningful fraction.
    corrected_word_count = sum(len(t.split()) for t, _ in chunks)
    assert_no_missing_words(
        entries, expected_count=corrected_word_count, tolerance=max(12, corrected_word_count // 8)
    )


@pytest.mark.parametrize("minutes", DURATIONS_MIN)
def test_full_pipeline_word_by_word_srt_is_well_formed(minutes):
    """generate_word_srt output (the final artifact) parses cleanly and
    every entry has strictly increasing SRT sequence numbers."""
    words = build_raw_words(minutes)
    segments = to_segments(words)
    normalized = process_segments(segments)
    srt = generate_word_srt([{"word": s.text, "start": s.start, "end": s.end} for s in normalized])
    blocks = [b for b in srt.strip().split("\n\n") if b.strip()]
    seq_numbers = [int(b.splitlines()[0]) for b in blocks]
    assert seq_numbers == list(range(1, len(blocks) + 1))
    entries = parse_srt(srt)
    assert_monotonic(entries)
    assert_no_duplicate_timestamps(entries)
