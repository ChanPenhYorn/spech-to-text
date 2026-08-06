import re
import subprocess
from typing import Any, Optional

from app.models.schemas import Segment

MIN_DURATION = 0.060
SILENCE_DB = -35
SILENCE_MIN_DUR = 0.4


def _to_word_dicts(segments: list[Segment]) -> list[dict[str, Any]]:
    return [{"word": s.text, "start": s.start, "end": s.end} for s in segments]


def _from_word_dicts(words: list[dict[str, Any]]) -> list[Segment]:
    return [Segment(start=w["start"], end=w["end"], text=w["word"]) for w in words]


def _normalize_word_timestamps(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not words:
        return []

    result = []
    prev_end = 0.0

    for w in words:
        start = max(float(w["start"]), prev_end)
        end = float(w["end"])

        if end < start:
            end = start

        # Unpadded real end: the next word's floor must track actual STT
        # timing, not the MIN_DURATION padding added below -- otherwise a
        # run of legitimately short words (fast speech) compounds an
        # ever-growing artificial delay into every later timestamp.
        real_end = end

        if end - start < MIN_DURATION:
            end = start + MIN_DURATION

        prev_end = real_end

        out = dict(w)
        out["start"] = start
        out["end"] = end
        result.append(out)

    return result


def _detect_silences(audio_path: str) -> list[tuple[float, float]]:
    """Find real silence gaps in the audio. Used to clamp STT word ends
    that absorb pauses (Google STT tiles word boundaries continuously,
    pushing the end of the last word into the following silence)."""
    result = subprocess.run(
        [
            "ffmpeg", "-i", audio_path,
            "-af", f"silencedetect=noise={SILENCE_DB}dB:d={SILENCE_MIN_DUR}",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    silences: list[tuple[float, float]] = []
    start: Optional[float] = None
    for line in result.stderr.splitlines():
        m = re.search(r"silence_(start|end): ([\d.]+)", line)
        if not m:
            continue
        if m.group(1) == "start":
            start = float(m.group(2))
        elif start is not None:
            silences.append((start, float(m.group(2))))
            start = None
    return silences


def _clamp_to_pauses(
    words: list[dict[str, Any]],
    silences: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Trim inflated word ends to real pause starts and snap word starts
    that fall inside a real pause to the pause end. Timestamp-only.

    A word fully inside a pause is an STT artifact (the word was spoken
    before the pause, e.g. as part of the previous phrase) — it attaches
    to the pause START, not the end, so it never lands late."""
    if not words or not silences:
        return words

    for s, e in silences:
        for w in words:
            start = w["start"]
            end = w["end"]
            if start < s and end > s:
                w["end"] = max(s, start + MIN_DURATION)
            elif s <= start < e and end <= e:
                d = max(end - start, MIN_DURATION)
                w["end"] = s
                w["start"] = max(s - d, 0.0)
            elif s <= start < e:
                w["start"] = e
                if w["end"] < w["start"]:
                    w["end"] = w["start"] + MIN_DURATION

    return words


def process_segments(
    segments: list[Segment],
    audio_path: Optional[str] = None,
) -> list[Segment]:
    """Normalize raw STT segments (timestamps only). Text correction is
    left entirely to the LLM correction step."""
    if not segments:
        return []

    words = _to_word_dicts(segments)

    words = _normalize_word_timestamps(words)

    if audio_path:
        try:
            silences = _detect_silences(audio_path)
            words = _clamp_to_pauses(words, silences)
            words = _normalize_word_timestamps(words)
        except Exception:
            pass

    return _from_word_dicts(words)
