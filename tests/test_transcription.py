from app.models.schemas import Segment
from app.services.transcription import _merge_chunk_segments


def test_merge_chunk_segments_normal_boundary():
    """A normal seam: dedup drops only words inside the intended overlap,
    everything after the previous chunk's last end survives."""
    merged = []
    segs1 = [Segment(0.0, 1.0, "hi"), Segment(14.5, 15.0, "there")]
    cutoff = _merge_chunk_segments(merged, segs1, 0.0, chunk_start=0.0, is_first=True)
    assert cutoff == 15.0

    segs2 = [Segment(13.0, 13.5, "dup"), Segment(15.5, 16.0, "real")]
    cutoff2 = _merge_chunk_segments(merged, segs2, cutoff, chunk_start=15.0, is_first=False)
    assert [s.text for s in merged] == ["hi", "there", "real"]
    assert cutoff2 == 16.0


def test_merge_chunk_segments_overlap_boundary():
    """Words inside the 2s overlap are dropped; a word starting exactly at
    the dedup threshold is kept (start >= threshold)."""
    merged = []
    segs1 = [Segment(0.0, 1.0, "a"), Segment(14.0, 15.0, "b")]
    cutoff = _merge_chunk_segments(merged, segs1, 0.0, chunk_start=0.0, is_first=True)

    segs2 = [
        Segment(13.2, 13.8, "dup1"),
        Segment(15.0, 15.6, "kept-exact"),
    ]
    cutoff2 = _merge_chunk_segments(merged, segs2, cutoff, chunk_start=15.0, is_first=False)
    assert [s.text for s in merged] == ["a", "b", "kept-exact"]
    assert cutoff2 == 15.6


def test_merge_chunk_segments_inflated_last_end_clamped():
    """The bug: the last word's end is inflated to 19.0 past the official
    boundary (15.0). The threshold must clamp to 15.0 so the next chunk's
    real words are not dropped."""
    merged = []
    segs1 = [Segment(0.0, 1.0, "a"), Segment(14.5, 19.0, "inflated")]
    cutoff = _merge_chunk_segments(merged, segs1, 0.0, chunk_start=0.0, is_first=True)
    assert cutoff == 15.0  # not 19.0

    segs2 = [Segment(15.2, 16.0, "real1"), Segment(16.5, 17.5, "real2")]
    cutoff2 = _merge_chunk_segments(merged, segs2, cutoff, chunk_start=15.0, is_first=False)
    assert [s.text for s in merged] == ["a", "inflated", "real1", "real2"]
    assert cutoff2 == 17.5


def test_merge_chunk_segments_short_audio_no_dedup():
    """Single-chunk (short audio): every segment is kept and the threshold
    is the clamped last end."""
    merged = []
    segs = [Segment(0.0, 0.4, "x"), Segment(0.4, 0.8, "y")]
    cutoff = _merge_chunk_segments(merged, segs, 0.0, chunk_start=0.0, is_first=True)
    assert [s.text for s in merged] == ["x", "y"]
    assert cutoff == 0.8


def test_merge_chunk_segments_empty_chunk_preserves_threshold():
    """A chunk with no recognized words must not lower the dedup threshold."""
    merged = [Segment(0.0, 1.0, "a")]
    cutoff = _merge_chunk_segments(merged, [], 5.0, chunk_start=0.0, is_first=False)
    assert cutoff == 5.0
    assert merged == [Segment(0.0, 1.0, "a")]


def test_transcribe_keeps_words_across_inflated_seam(monkeypatch):
    """End-to-end: with an inflated chunk-tail end at the seam, the next
    chunk's real words survive the overlap dedup."""
    from app.services import transcription as tr

    def fake_transcribe_chunk(path, offset, token):
        if path == "chunk1":
            return [Segment(0.0, 1.0, "hi"), Segment(14.5, 19.0, "inflated")], "km", 19.0
        return [
            Segment(13.5, 14.2, "dup"),
            Segment(15.2, 16.0, "real1"),
            Segment(16.5, 17.5, "real2"),
        ], "km", 17.5

    monkeypatch.setattr(tr, "_get_duration", lambda p: 20.0)
    monkeypatch.setattr(
        tr, "_split_audio",
        lambda p, d: [(0.0, 0.0, "chunk1"), (15.0, 13.0, "chunk2")],
    )
    monkeypatch.setattr(tr, "_get_bearer_token", lambda: "tok")
    monkeypatch.setattr(tr, "_transcribe_chunk", fake_transcribe_chunk)

    result = tr.transcribe("audio.wav")

    assert [s.text for s in result.segments] == ["hi", "inflated", "real1", "real2"]
    assert result.duration == 17.5
