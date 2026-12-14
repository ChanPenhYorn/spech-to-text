import re
from typing import Any, Optional

from app.models.schemas import Segment

# Sentence-ending delimiters (Khmer khan/bariyoosan/etc. plus ASCII
# sentence enders) used to split a correction chunk into per-sentence
# regions for fallback granularity.
_SENT_END_RE = re.compile(r"[។៕!?….]")
# Same delimiter class, but as a run ("..." collapses into one terminator
# instead of three) -- used when splitting corrected text into sentences.
_SENT_END_RUN_RE = re.compile(r"[។៕!?….]+")

MIN_DURATION = 0.060
ADJUSTMENT_MS = 5

# Ceiling for a single word's span when it has no character alignment at
# all AND no later word in the same call found one either (see
# `_align_corrected_words`). Without this, such a word inherits the
# group's entire remaining duration via the `chunk_end` fallback -- e.g. a
# single trailing word absorbing 7+ real seconds when only ~0.3s of
# speech remained. 1.0s is generous for a single (or merged) Khmer word/
# phrase while still catching the multi-second misattribution.
MAX_UNKNOWN_WORD_SPAN = 1.0

# Below this, the aligned character overlap is too thin to trust the
# match — treated as a desync/garbage correction rather than a legitimate
# (even heavily reworded) correction. Measured empirically: a short chunk
# where the LLM rewrites most of its words (e.g. 3 raw words -> 2 merged,
# heavily respelled words) still lands around ~0.45; completely unrelated
# or garbled text (wrong-chunk match, stub/garbage LLM output) lands near
# 0.0-0.2. 0.35 sits below normal heavy rewrites with margin above garbage.
ALIGNMENT_CONFIDENCE_THRESHOLD = 0.35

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
    # Round, never truncate: chained padding (e.g. +MIN_DURATION steps)
    # accumulates float error slightly below the true value, and
    # truncating then reports one millisecond short (0.0600 -> "059").
    millis = int(round((seconds - int(seconds)) * 1000))
    if millis == 1000:
        millis = 0
        secs += 1
        if secs == 60:
            secs = 0
            minutes += 1
            if minutes == 60:
                minutes = 0
                hours += 1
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
        clamped = False
        if end <= start:
            # Zero-length or inverted span (a duplicate copy whose anchors
            # were consumed by an earlier identical sentence, or two STT
            # words sharing one span): the word still occupies time, so the
            # next word's floor must advance past the padded span --
            # otherwise a whole chain of such words stalls on one repeated
            # span. Genuinely-short words (end > start) are NOT clamped:
            # their padding must not leak into the next word's floor or
            # fast-speech padding compounds into transcript-wide drift.
            end = start
            clamped = True
        real_end = end  # unpadded: the next word's floor must not inherit MIN_DURATION padding
        if end - start < MIN_DURATION:
            end = start + MIN_DURATION
            if clamped:
                real_end = end
        if start < prev_end:
            start = prev_end
            if end <= start:
                end = start + ADJUSTMENT_MS / 1000
                real_end = end
        prev_end = real_end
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


def _raw_words_from_segments(segments: list[Segment]) -> list[dict[str, Any]]:
    """Raw STT words as-is, with their original timestamps untouched. Used
    as the fallback when a corrected chunk's alignment confidence is too
    low to trust — never invents timestamps, never drops any."""
    return [{"word": s.text or "", "start": s.start, "end": s.end} for s in segments]


def alignment_confidence(text: str, segments: list[Segment]) -> float:
    """Confidence that `text` (LLM-corrected chunk text) genuinely
    corresponds to `segments` (the raw STT words it was corrected from).

    Computed from the same Needleman-Wunsch character alignment used to
    build timestamps (`_char_align`): of the two texts' combined character
    count, what fraction landed in a matching (non-gap, same-character)
    pair.

        confidence = 2 * matches / (len(a) + len(b))

    where `matches` is the count of aligned character pairs with
    `a[i] == b[j]`. This is the standard Needleman-Wunsch match-ratio
    (equivalent to Levenshtein similarity ratio: identical texts score 1.0,
    completely disjoint texts score ~0.0, and a normal LLM correction pass
    — which touches a minority of characters for spelling/hallucination/
    merge fixes — keeps the great majority of characters identical and
    scores close to 1.0).

    Returns 1.0 for empty inputs (nothing to misalign) so callers only see
    low scores when there is real, comparable text to disagree over.
    """
    if not text or not segments:
        return 1.0
    raw = _raw_words_from_segments(segments)
    b_chars = " ".join(w["word"] for w in raw)
    return _char_similarity(text, b_chars)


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
        # Only a true character match anchors a real timestamp. A
        # mismatched (but non-gap) alignment still costs less than a gap
        # in Needleman-Wunsch (MISMATCH=-1 vs two GAPs=-4), so when a
        # word has no real counterpart in the raw text (STT chunk-seam
        # gap, heavy rewording) the algorithm still "aligns" its
        # characters to whatever unrelated raw characters are cheapest --
        # sometimes seconds away. Trusting those non-matches as if they
        # were timing anchors is what let one word inherit several
        # seconds of unrelated audio as its span.
        if b >= 0 and a_norm[i] == b_chars[b]:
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

        # True-match count only, for scaling the span cap below (kept
        # separate from `covered`/`spans` further down, which need
        # mismatched-but-contiguous positions too to find safe split
        # boundaries between fragment-like raw words).
        true_match_words = {
            b_word_of_char[a_to_b[k]] for k in range(i, j)
            if a_to_b[k] >= 0 and a_norm[k] == b_chars[a_to_b[k]]
        }
        # A merged/unspaced corrected word can legitimately span several
        # raw words (e.g. a 4-word compound), so the cap scales with how
        # many distinct raw words it truly covers. But when Google STT
        # loses recognition for a stretch of audio (a real gap, not a
        # misalignment) and the LLM merges text across that gap into one
        # token, `known`'s min/max -- or the forward `nxt` scan -- can
        # still be two genuine anchors several seconds apart, handing one
        # word a multi-second span it never had. Cap generously per
        # covered raw word so real long compounds pass through untouched.
        word_span_cap = max(MAX_UNKNOWN_WORD_SPAN, len(true_match_words) * MAX_UNKNOWN_WORD_SPAN)

        known = [t for t in times[i:j] if t is not None]
        if known:
            start = min(known)
            end = max(known)
            if end - start > word_span_cap:
                end = start + word_span_cap
        else:
            nxt: Optional[float] = None
            for k in range(j, n):
                if times[k] is not None:
                    nxt = times[k]
                    break
            start = prev_time if prev_time is not None else chunk_start
            if nxt is not None and nxt - start <= word_span_cap:
                end = nxt
            else:
                # No later real anchor within a plausible span -- don't
                # let this one word claim the group's entire remaining
                # (or an implausibly distant) duration.
                end = min(chunk_end, start + word_span_cap)
        # A token whose chars align backwards (all anchors already
        # consumed by an earlier identical sentence, e.g. a duplicated
        # sentence) must not emit an inverted span or stall the walk:
        # treat it like a zero-length token so the next floor advances.
        if end <= start:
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
                # Same sanity cap as the plain-token path: `gwords` can
                # include a mismatch-covered raw word (kept deliberately,
                # for contiguity detection above), so bound how far a
                # split group's real span is allowed to run away.
                gcap = max(MAX_UNKNOWN_WORD_SPAN, len(gwords) * MAX_UNKNOWN_WORD_SPAN)
                if gend - gstart > gcap:
                    gend = gstart + gcap
                if gstart == gend:
                    gend = gstart + MIN_DURATION
                tokens.append({"word": "".join(chars), "start": gstart, "end": gend})
                prev_time = gend
        else:
            tokens.append({"word": word, "start": start, "end": end})
            prev_time = end
        i = j
    return tokens


def _split_segments_by_sentence(segments: list[Segment]) -> list[list[Segment]]:
    """Split raw STT segments into per-sentence groups at sentence-ending
    punctuation (`_SENT_END_RE`), so a chunk covering several sentences can
    be fallback-checked one sentence at a time instead of all-or-nothing."""
    groups: list[list[Segment]] = []
    cur: list[Segment] = []
    for seg in segments:
        cur.append(seg)
        if _SENT_END_RE.search(seg.text or ""):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def _char_similarity(a: str, b: str) -> float:
    """Symmetric Needleman-Wunsch match-ratio between two texts (see
    `alignment_confidence`'s docstring for the math). Shared by
    `alignment_confidence` and the per-sentence pairing below."""
    if not a or not b:
        return 1.0
    a_norm = _normalize_khmer_variants(a)
    b_norm = _normalize_khmer_variants(b)
    a_to_b = _char_align(a_norm, b_norm)
    matches = sum(1 for i, bi in enumerate(a_to_b) if bi >= 0 and a_norm[i] == b_norm[bi])
    return 2 * matches / (len(a_norm) + len(b_norm))


def _split_text_by_sentence(text: str) -> list[str]:
    """Split corrected chunk text into sentence substrings at the same
    delimiters as `_split_segments_by_sentence`, keeping each delimiter
    attached to the sentence it ends."""
    parts = re.split(f"({_SENT_END_RUN_RE.pattern})", text)
    sentences: list[str] = []
    cur = ""
    for part in parts:
        cur += part
        if part and _SENT_END_RUN_RE.fullmatch(part):
            sentences.append(cur)
            cur = ""
    if cur.strip():
        sentences.append(cur)
    return sentences


def _pair_sentences_to_tokens(
    chunk_text: str, chunk_segments: list[Segment]
) -> list[dict[str, Any]]:
    """Give every LLM-corrected sentence of `chunk_text` word-by-word
    timestamps from the raw STT words it was corrected from.

    The corrected text is the ground truth: the bot's transcript message
    is exactly this text, so every corrected sentence is emitted verbatim
    and the raw words are used only as a timing source — never re-emitted,
    no matter how the LLM rewrote, dropped, or reordered content. This
    guarantees the SRT text is always identical to the corrected message.

    Google STT often merges several real sentences into one
    punctuation-free raw blob, so a raw sentence can contain several
    corrected sentences; matching raw groups to sentences one-to-one would
    silently drop every corrected sentence that shares its group. Instead
    a single global character alignment per chunk gives each corrected
    sentence its own sub-range of raw words (its true footprint), and each
    sentence is aligned within that range.
    """
    if not chunk_text or not chunk_segments:
        return []
    sentences = _split_text_by_sentence(chunk_text)
    if not sentences:
        return []
    if len(sentences) == 1:
        return _align_corrected_words(chunk_text, chunk_segments)

    a_norm = _normalize_khmer_variants(chunk_text)
    parts = [_normalize_khmer_variants(s.text or "") for s in chunk_segments]
    b_chars = " ".join(parts)
    b_word_of_char: list[int] = []
    for idx, part in enumerate(parts):
        b_word_of_char.extend([idx] * len(part))
        if idx < len(parts) - 1:
            b_word_of_char.append(idx)
    a_to_b = _char_align(a_norm, b_chars)

    regions: list[Optional[tuple[int, int]]] = []
    pos = 0
    for sent in sentences:
        snorm = _normalize_khmer_variants(sent)
        i0, i1 = pos, pos + len(snorm)
        pos = i1
        covered = sorted({b_word_of_char[b] for b in a_to_b[i0:i1] if b >= 0})
        regions.append((covered[0], covered[-1]) if covered else None)

    n_segs = len(chunk_segments)
    spans: list[tuple[int, int]] = []
    for k, covered in enumerate(regions):
        if covered is not None:
            lo, hi = covered
        else:
            lo = regions[k - 1][1] + 1 if k > 0 and regions[k - 1] is not None else 0
            hi = (
                regions[k + 1][0] - 1
                if k < len(sentences) - 1 and regions[k + 1] is not None
                else n_segs - 1
            )
            if lo > hi:
                lo = hi = min(lo, n_segs - 1)
        # Expand into the raw words neither neighboring sentence claimed
        # (a garbled sentence's only anchor can be a stray delimiter word,
        # which would otherwise collapse its whole span onto that one
        # word; its real audio is the gap up to the next sentence).
        prev_hi = regions[k - 1][1] if k > 0 and regions[k - 1] is not None else -1
        next_lo = (
            regions[k + 1][0]
            if k < len(sentences) - 1 and regions[k + 1] is not None
            else n_segs
        )
        lo = min(lo, prev_hi + 1)
        hi = max(hi, next_lo - 1)
        if lo > hi:
            lo = hi = min(lo, n_segs - 1)
        spans.append((lo, hi))

    tokens: list[dict[str, Any]] = []
    for k, sent in enumerate(sentences):
        lo, hi = spans[k]
        tokens.extend(_align_corrected_words(sent, chunk_segments[lo : hi + 1]))
    return tokens


def corrected_text_to_srt(text: str, segments: list[Segment]) -> str:
    """Build a word-by-word SRT from corrected text, aligning it against the
    raw STT segments' timestamps. Every corrected sentence is emitted
    verbatim (the SRT text always equals the corrected transcript); the raw
    words only supply timestamps (see `_pair_sentences_to_tokens`)."""
    if not text or not segments:
        return ""
    tokens = _pair_sentences_to_tokens(text, segments)
    if not tokens:
        return ""
    return generate_word_srt(tokens)


def corrected_chunks_to_srt(chunks: list[tuple[str, list[Segment]]]) -> str:
    """Build one continuous word-by-word SRT from several independently
    corrected (text, raw_segments) chunks. Each chunk's corrected text is
    aligned to its raw words by character-level sequence alignment, so a
    bad match in one chunk can't drag down the timing of unrelated later
    chunks — unlike aligning the whole transcript in one pass.

    Within a chunk, every corrected sentence is emitted verbatim (the SRT
    text is always identical to the corrected transcript message); the raw
    words are only a timing source and are never re-emitted (see
    `_pair_sentences_to_tokens`)."""
    tokens: list[dict[str, Any]] = []
    for chunk_text, chunk_segments in chunks:
        if not chunk_text or not chunk_segments:
            continue
        tokens.extend(_pair_sentences_to_tokens(chunk_text, chunk_segments))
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
