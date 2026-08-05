from typing import Any, Optional

from app.models.schemas import Segment

MIN_DURATION = 0.060
ADJUSTMENT_MS = 5

# Characters that make a Khmer word phonologically complete: independent
# vowels (U+17A3–17B3), vowel signs, anusvara, reahmuk, yukaleapintu and
# most diacritics (U+17B6–17D1) plus punctuation ។ ៕ ៖ ៗ. The coeng
# (U+17D2) is deliberately excluded so fragments like 'ញ្ច' stay fragments.
_KHMER_VOWELISH = set(range(0x17A3, 0x17D2))
_KHMER_PUNCTUATION = set(range(0x17D4, 0x17D8))


def _normalize_khmer_variants(text: str) -> str:
    """Canonicalize common Khmer spelling variants for alignment matching
    only (never for output): 'ឲ' → 'ឱ', coeng 'ដ' (U+178A) → coeng 'ត'
    (U+178F)."""
    return text.replace("ឲ", "ឱ").replace("្ដ", "្ត")


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


_format_timestamp = format_timestamp


def validate_word(word: dict[str, Any]) -> tuple[bool, str]:
    text = word.get("word", "").strip()
    if not text:
        return False, "empty"
    if not text.strip():
        return False, "whitespace"
    start = word.get("start")
    end = word.get("end")
    if start is None or end is None:
        return False, "missing_timestamp"
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return False, "corrupted_timestamp"
    return True, ""


def normalize_timestamps(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not words:
        return []
    result = []
    prev_end = 0.0
    for w in words:
        start = max(float(w["start"]), prev_end)
        end = float(w["end"])
        if end < start:
            end = start
        if end - start < MIN_DURATION:
            end = start + MIN_DURATION
        if start < prev_end:
            start = prev_end
            if end <= start:
                end = start + ADJUSTMENT_MS / 1000
        prev_end = end
        out = dict(w)
        out["start"] = start
        out["end"] = end
        result.append(out)
    return result


def generate_word_srt(words: list[dict[str, Any]]) -> str:
    valid = []
    for w in words:
        ok, _ = validate_word(w)
        if ok:
            valid.append(w)
    if not valid:
        return ""
    valid = normalize_timestamps(valid)
    lines: list[str] = []
    for i, w in enumerate(valid, start=1):
        start_ts = format_timestamp(w["start"])
        end_ts = format_timestamp(w["end"])
        text = w.get("word", "").strip()
        lines.append(str(i))
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def save_srt(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def segments_to_text(segments: list[Segment]) -> str:
    return " ".join(seg.text for seg in segments)


def segments_to_srt(segments: list[Segment]) -> str:
    raw = [{"word": s.text, "start": s.start, "end": s.end} for s in segments]
    return generate_word_srt(raw)


def _char_align(text_a: str, text_b: str) -> list[int]:
    """Global character-level alignment (Needleman–Wunsch). Returns, for
    each char of text_a, the index of its matched char in text_b, or -1
    for a gap. Globally optimal — unlike greedy substring search it cannot
    desync on one missing/rewritten word and corrupt the tail."""
    n, m = len(text_a), len(text_b)
    if n == 0 or m == 0:
        return [-1] * n
    GAP, MATCH, MISMATCH = -2, 2, -1
    score = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        score[0][j] = GAP * j
    for i in range(1, n + 1):
        score[i][0] = GAP * i
        ai = text_a[i - 1]
        row = score[i]
        prev_row = score[i - 1]
        for j in range(1, m + 1):
            diag = prev_row[j - 1] + (MATCH if ai == text_b[j - 1] else MISMATCH)
            row[j] = max(diag, prev_row[j] + GAP, row[j - 1] + GAP)
    a_to_b: list[int] = [-1] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            diag = score[i - 1][j - 1] + (
                MATCH if text_a[i - 1] == text_b[j - 1] else MISMATCH
            )
            if score[i][j] == diag:
                a_to_b[i - 1] = j - 1
                i -= 1
                j -= 1
                continue
        if i > 0 and score[i][j] == score[i - 1][j] + GAP:
            i -= 1
            continue
        j -= 1
    return a_to_b


def _is_complete_word(word: str) -> bool:
    """True when a raw STT word looks like a complete word rather than a
    fragment of a longer word split across segments. Khmer words are complete
    when they carry a vowel sign or punctuation, or are subscript-stacked
    words of 4+ chars ('អ្នក' has no vowel sign); non-Khmer words (Latin,
    digits) are complete when multi-character."""
    if not word:
        return False
    if any(ord(c) in _KHMER_VOWELISH or ord(c) in _KHMER_PUNCTUATION for c in word):
        return True
    if any(0x1780 <= ord(c) <= 0x17FF for c in word):
        return "\u17D2" in word and len(word) >= 4
    return len(word) >= 2


def _align_corrected_words(text: str, segments: list[Segment]) -> list[dict[str, Any]]:
    """Word-by-word timestamps for LLM-corrected text. The corrected text
    is aligned to the raw STT text at character level (Needleman–Wunsch),
    so merged fragment words ('ក ុំ ភ្ល' → 'កុំភ្លេច'), reworded phrases
    and small insertions/deletions all inherit the raw words' real
    timestamps. One SRT entry is emitted per raw word boundary — fragments
    never leak into the output. When the LLM merges several complete words
    into one unspaced string, the entry is split back into per-word entries
    (e.g. 'ខ្ញុំជឿថា' over raw 'ខ្ញុំ ជឿ ថា'); splits only happen where
    adjacent raw words match the corrected text verbatim, so reworded
    stretches stay merged."""
    if not text or not segments:
        return []
    chunk_start = segments[0].start
    chunk_end = segments[-1].end
    raw = [{"word": s.text or "", "start": s.start, "end": s.end} for s in segments]
    parts = [_normalize_khmer_variants(w["word"]) for w in raw]
    char_offsets: list[int] = []
    pos = 0
    for part in parts:
        char_offsets.append(pos)
        pos += len(part) + 1
    b_chars = " ".join(parts)
    b_word_of_char: list[int] = []
    for idx, part in enumerate(parts):
        b_word_of_char.extend([idx] * len(part))
        if idx < len(parts) - 1:
            b_word_of_char.append(idx)

    a_norm = _normalize_khmer_variants(text)
    a_to_b = _char_align(a_norm, b_chars)

    def char_time(b_idx: int) -> float:
        widx = b_word_of_char[b_idx]
        w = raw[widx]
        offset = b_idx - char_offsets[widx]
        length = max(len(parts[widx]) - 1, 1)
        if offset >= len(parts[widx]):
            offset = len(parts[widx]) - 1
        return w["start"] + (w["end"] - w["start"]) * offset / length

    n = len(a_norm)
    times: list[Optional[float]] = [None] * n
    for i, b in enumerate(a_to_b):
        if b >= 0:
            times[i] = char_time(b)

    tokens: list[dict[str, Any]] = []
    i = 0
    prev_time: Optional[float] = None
    while i < n:
        while i < n and a_norm[i] == " ":
            i += 1
        if i >= n:
            break
        j = i
        while j < n and a_norm[j] != " ":
            j += 1
        word = text[i:j]
        known = [t for t in times[i:j] if t is not None]
        if known:
            start = min(known)
            end = max(known)
        else:
            nxt: Optional[float] = None
            for k in range(j, n):
                if times[k] is not None:
                    nxt = times[k]
                    break
            start = prev_time if prev_time is not None else chunk_start
            end = nxt if nxt is not None else chunk_end
        if start == end:
            end = start + MIN_DURATION

        covered = sorted({b_word_of_char[a_to_b[k]] for k in range(i, j) if a_to_b[k] >= 0})
        split_at = []
        if len(covered) >= 2:
            spans: dict[int, list[int]] = {w: [] for w in covered}
            for k in range(i, j):
                b = a_to_b[k]
                if b >= 0:
                    spans[b_word_of_char[b]].append(k)
            for m in range(len(covered) - 1):
                w1, w2 = covered[m], covered[m + 1]
                if not (_is_complete_word(parts[w1]) and _is_complete_word(parts[w2])):
                    continue
                ks1, ks2 = spans[w1], spans[w2]
                t2 = "".join(a_norm[k] for k in ks2).rstrip("។៕៖!?.,")
                if t2 == parts[w2] and ks1[-1] + 1 == ks2[0]:
                    split_at.append(m)
        if split_at:
            gid: dict[int, int] = {}
            cur = 0
            for m, w in enumerate(covered):
                gid[w] = cur
                if m in split_at:
                    cur += 1
            groups: list[list[str]] = [[] for _ in range(cur + 1)]
            pending: list[str] = []
            for k in range(i, j):
                b = a_to_b[k]
                if b >= 0:
                    g = gid[b_word_of_char[b]]
                    if pending:
                        groups[g].extend(pending)
                        pending = []
                    groups[g].append(text[k])
                else:
                    pending.append(text[k])
            if pending:
                groups[-1].extend(pending)
            for g, chars in enumerate(groups):
                if not chars:
                    continue
                gwords = [w for w in covered if gid[w] == g]
                gstart = raw[gwords[0]]["start"]
                gend = raw[gwords[-1]]["end"]
                if gstart == gend:
                    gend = gstart + MIN_DURATION
                tokens.append({"word": "".join(chars), "start": gstart, "end": gend})
                prev_time = gend
        else:
            tokens.append({"word": word, "start": start, "end": end})
            prev_time = end
        i = j
    return tokens


def corrected_text_to_srt(text: str, segments: list[Segment]) -> str:
    """Build a word-by-word SRT from corrected text, aligning it against the
    raw STT segments' timestamps."""
    tokens = _align_corrected_words(text, segments)
    if not tokens:
        return ""
    return generate_word_srt(tokens)


def corrected_chunks_to_srt(chunks: list[tuple[str, list[Segment]]]) -> str:
    """Build one continuous word-by-word SRT from several independently
    corrected (text, raw_segments) chunks. Each chunk's corrected text is
    aligned to its raw words by character-level sequence alignment, so a
    bad match in one chunk can't drag down the timing of unrelated later
    chunks — unlike aligning the whole transcript in one pass."""
    tokens: list[dict[str, Any]] = []
    for chunk_text, chunk_segments in chunks:
        if not chunk_text or not chunk_segments:
            continue
        tokens.extend(_align_corrected_words(chunk_text, chunk_segments))
    if not tokens:
        return ""
    return generate_word_srt(tokens)


def segments_to_vtt(segments: list[Segment]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        start_ts = format_timestamp(seg.start).replace(",", ".")
        end_ts = format_timestamp(seg.end).replace(",", ".")
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(seg.text)
        lines.append("")
    return "\n".join(lines)
