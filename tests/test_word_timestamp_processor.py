from app.models.schemas import Segment
from app.services.word_timestamp_processor import (
    _clamp_to_pauses,
    _detect_silences,
    process_segments,
)


def _w(start, end, text="ពាក្យ"):
    return {"word": text, "start": start, "end": end}


def test_clamp_trim_inflated_end_to_pause_start():
    silences = [(10.0, 10.5)]
    words = [_w(9.5, 11.0, "ចុច")]
    out = _clamp_to_pauses(words, silences)
    assert out[0]["end"] == 10.0
    assert out[0]["start"] == 9.5


def test_clamp_does_not_trim_word_ending_before_pause():
    silences = [(10.0, 10.5)]
    words = [_w(9.0, 9.8)]
    out = _clamp_to_pauses(words, silences)
    assert out[0]["end"] == 9.8


def test_clamp_snaps_word_start_inside_pause_to_pause_end():
    silences = [(10.0, 10.5)]
    words = [_w(10.2, 10.9, "សួស្ដី")]
    out = _clamp_to_pauses(words, silences)
    assert out[0]["start"] == 10.5
    assert out[0]["end"] == 10.9


def test_clamp_word_fully_inside_pause_attaches_to_pause_start():
    silences = [(10.0, 10.5)]
    words = [_w(10.1, 10.4, "ទេ")]
    out = _clamp_to_pauses(words, silences)
    assert out[0]["end"] == 10.0
    assert out[0]["start"] == 9.7


def test_clamp_word_spanning_whole_pause_ends_at_pause_start():
    silences = [(10.0, 10.5)]
    words = [_w(9.5, 11.0, "ចុច")]
    out = _clamp_to_pauses(words, silences)
    assert out[0]["end"] == 10.0


def test_clamp_word_before_pause_untouched():
    silences = [(10.0, 10.5)]
    words = [_w(8.0, 9.0)]
    out = _clamp_to_pauses(words, silences)
    assert out[0]["start"] == 8.0
    assert out[0]["end"] == 9.0


def test_clamp_no_silences_no_change():
    words = [_w(1.0, 2.0)]
    out = _clamp_to_pauses(words, [])
    assert out == words


def test_clamp_multiple_silences():
    silences = [(10.0, 10.5), (20.0, 20.4)]
    words = [
        _w(9.5, 11.0, "ចុច"),
        _w(19.0, 21.0, "ឡាយ"),
        _w(12.0, 13.0, "ការ"),
    ]
    out = _clamp_to_pauses(words, silences)
    assert out[0]["end"] == 10.0
    assert out[1]["end"] == 20.0
    assert out[2]["start"] == 12.0


def test_process_segments_no_audio_path_preserves_timestamps():
    segs = [Segment(1.0, 2.0, "ពាក្យ")]
    out = process_segments(segs)
    assert out[0].start == 1.0
    assert out[0].end == 2.0
    assert out[0].text == "ពាក្យ"


def test_detect_silences_parses_ffmpeg_output(monkeypatch):
    fake_output = (
        "silence_start: 10.2\n"
        "silence_end: 10.5\n"
        "silence_start: 20.0\n"
        "silence_end: 20.4\n"
    )

    class FakeResult:
        stderr = fake_output

    monkeypatch.setattr(
        "app.services.word_timestamp_processor.subprocess.run",
        lambda *a, **k: FakeResult(),
    )
    assert _detect_silences("fake.wav") == [(10.2, 10.5), (20.0, 20.4)]
