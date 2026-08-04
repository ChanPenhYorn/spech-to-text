import os
import re
from typing import Any, Optional

from app.models.schemas import Segment
from app.utils.file_utils import read_json_with_lock, write_json_with_lock

MIN_DURATION = 0.060
ADJUSTMENT_MS = 5

RULES_PATH = os.path.join(os.path.dirname(__file__), "..", "training", "data", "rules.json")
RULES_BACKUP_PATH = RULES_PATH + ".bak"


def _load_rules() -> dict[str, Any]:
    data = read_json_with_lock(RULES_PATH)
    if data:
        return data
    return {"word_replacements": {}, "compounds": [], "filler_words": []}


def _save_rules(rules: dict) -> None:
    os.makedirs(os.path.dirname(RULES_PATH), exist_ok=True)
    if os.path.exists(RULES_PATH):
        import shutil
        shutil.copy2(RULES_PATH, RULES_BACKUP_PATH)
    write_json_with_lock(RULES_PATH, rules)


_rules = _load_rules()

WORD_REPLACEMENTS: dict[str, str] = _rules["word_replacements"]
FILLER_WORDS: set[str] = set(_rules.get("filler_words", []))
KHMER_COMPOUNDS: list[tuple[str, str, str]] = [tuple(c) for c in _rules["compounds"]]


def reload_rules() -> None:
    global WORD_REPLACEMENTS, FILLER_WORDS, KHMER_COMPOUNDS, _rules
    _rules = _load_rules()
    WORD_REPLACEMENTS = _rules["word_replacements"]
    FILLER_WORDS = set(_rules.get("filler_words", []))
    KHMER_COMPOUNDS = [tuple(c) for c in _rules["compounds"]]


def append_rules(new_replacements: dict[str, str], new_compounds: list[tuple[str, str, str]]) -> tuple[int, int]:
    rules = _load_rules()
    added_repl = 0
    added_comp = 0
    for k, v in new_replacements.items():
        if k not in rules["word_replacements"]:
            rules["word_replacements"][k] = v
            added_repl += 1
    for c in new_compounds:
        entry = list(c)
        if entry not in rules["compounds"]:
            rules["compounds"].append(entry)
            added_comp += 1
    if added_repl or added_comp:
        _save_rules(rules)
        reload_rules()
    return added_repl, added_comp


def undo_last_rules() -> bool:
    if not os.path.exists(RULES_BACKUP_PATH):
        return False
    import shutil
    shutil.copy2(RULES_BACKUP_PATH, RULES_PATH)
    os.remove(RULES_BACKUP_PATH)
    reload_rules()
    return True


def _make_ci_lookup() -> dict[str, str]:
    lookup = {}
    for k, v in WORD_REPLACEMENTS.items():
        if k and k[0].isascii():
            lookup[k.lower()] = v
    return lookup


def _normalize_khmer_variants(text: str) -> str:
    """Canonicalize common Khmer spelling variants for rule matching only
    (never for output): 'ឲ' → 'ឱ', coeng 'ដ' (U+178A) → coeng 'ត' (U+178F).
    E.g. 'ចាប់ផ្ដើម' and 'ចាប់ផ្តើម' match the same rule."""
    return text.replace("ឲ", "ឱ").replace("្ដ", "្ត")


def _make_khmer_variant_lookup() -> dict[str, str]:
    return {_normalize_khmer_variants(k): v for k, v in WORD_REPLACEMENTS.items()}


def remove_fillers(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop hallucinated filler words (e.g. repeated 'អ្នកទាំងអស់គ្នាគួរតែ')."""
    if not words or not FILLER_WORDS:
        return words
    norm = {_normalize_khmer_variants(f) for f in FILLER_WORDS}
    result = []
    for w in words:
        word = w.get("word", "")
        if word in FILLER_WORDS or _normalize_khmer_variants(word) in norm:
            continue
        result.append(w)
    return result


def collapse_repeated_phrases(
    words: list[dict[str, Any]],
    max_ngram: int = 8,
    min_repeats: int = 3,
) -> list[dict[str, Any]]:
    """Collapse consecutive repeated n-grams (STT hallucination loops).
    Keeps the first occurrence with its timestamps, drops the repeats."""
    if not words:
        return []
    n = len(words)
    result: list[dict[str, Any]] = []
    i = 0
    while i < n:
        collapsed = False
        for k in range(min(max_ngram, n - i), 0, -1):
            block = tuple(w["word"] for w in words[i : i + k])
            j = i + k
            count = 1
            while j + k <= n and tuple(w["word"] for w in words[j : j + k]) == block:
                count += 1
                j += k
            if count >= min_repeats:
                result.extend(words[i : i + k])
                i = j
                collapsed = True
                break
        if not collapsed:
            result.append(words[i])
            i += 1
    return result


def replace_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not words:
        return []
    ci_lookup = _make_ci_lookup()
    variant_lookup = _make_khmer_variant_lookup()
    result = []
    for w in words:
        out = dict(w)
        word = out["word"]
        replacement = WORD_REPLACEMENTS.get(word)
        if replacement is None and word and word[0].isascii():
            replacement = ci_lookup.get(word.lower())
        if replacement is None:
            replacement = variant_lookup.get(_normalize_khmer_variants(word))
        if replacement is not None:
            if replacement == "":
                continue
            out["word"] = replacement
        result.append(out)
    return result


def merge_khmer_compounds(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not words:
        return []

    pairs: dict[tuple[str, str], str] = {}
    ci_pairs: dict[tuple[str, str], str] = {}
    norm_pairs: dict[tuple[str, str], str] = {}
    for first, second, compound in KHMER_COMPOUNDS:
        pairs[(first, second)] = compound
        if first and first[0].isascii() and second and second[0].isascii():
            ci_pairs[(first.lower(), second.lower())] = compound
        norm_pairs[(_normalize_khmer_variants(first), _normalize_khmer_variants(second))] = compound

    result = list(words)
    changed = True
    while changed:
        changed = False
        merged: list[dict[str, Any]] = []
        i = 0
        while i < len(result):
            current = result[i]
            nxt = result[i + 1] if i + 1 < len(result) else None
            match = None
            if nxt is not None:
                cur_word = current["word"]
                nxt_word = nxt["word"]
                match = pairs.get((cur_word, nxt_word))
                if match is None and cur_word and cur_word[0].isascii():
                    match = ci_pairs.get((cur_word.lower(), nxt_word.lower()))
                if match is None:
                    match = norm_pairs.get(
                        (_normalize_khmer_variants(cur_word), _normalize_khmer_variants(nxt_word))
                    )
            if match is not None:
                merged.append({
                    "word": match,
                    "start": current["start"],
                    "end": nxt["end"],
                })
                i += 2
                changed = True
            else:
                merged.append(current)
                i += 1
        result = merged
    return result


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
    raw = merge_khmer_compounds(raw)
    return generate_word_srt(raw)


def corrected_text_to_srt(text: str, segments: list[Segment]) -> str:
    """Build a word-by-word SRT from corrected text, locating each raw STT
    token in the corrected text via ordered exact substring search and
    reusing its original timestamps. Rewritten words (not found verbatim)
    inherit the timestamps of the raw tokens between the found anchors."""
    if not text or not segments:
        return ""
    raw = [{"word": s.text or "", "start": s.start, "end": s.end} for s in segments]
    text_norm = _normalize_khmer_variants(text)

    spans: list[tuple[int, int, int]] = []
    search_pos = 0
    for idx, w in enumerate(raw):
        word_norm = _normalize_khmer_variants(w["word"]).strip()
        if not word_norm:
            continue
        pos = text_norm.find(word_norm, search_pos)
        if pos == -1:
            continue
        spans.append((pos, pos + len(word_norm), idx))
        search_pos = pos + len(word_norm)

    token_of_char: list[Optional[int]] = [None] * len(text_norm)

    def _assign_gap(gap_start: int, gap_end: int, tokens: list[int]) -> None:
        total = gap_end - gap_start
        n = len(tokens)
        if n == 0:
            return
        for i, tok in enumerate(tokens):
            start = gap_start + i * total // n
            end = gap_start + (i + 1) * total // n
            for p in range(start, end):
                token_of_char[p] = tok

    cursor = 0
    missing_start = 0
    for span_ptr, (pos_start, pos_end, idx) in enumerate(spans):
        if pos_start > cursor:
            missing = list(range(missing_start, idx))
            if missing:
                _assign_gap(cursor, pos_start, missing)
            else:
                for p in range(cursor, pos_start):
                    token_of_char[p] = spans[span_ptr - 1][2] if span_ptr > 0 else idx
            cursor = pos_start
        for p in range(pos_start, pos_end):
            token_of_char[p] = idx
        cursor = pos_end
        missing_start = idx + 1

    if cursor < len(text_norm):
        missing = list(range(missing_start, len(raw)))
        if missing:
            _assign_gap(cursor, len(text_norm), missing)
        else:
            last_tok = spans[-1][2] if spans else 0
            for p in range(cursor, len(text_norm)):
                token_of_char[p] = last_tok

    tokens: list[dict[str, Any]] = []
    cur_word = ""
    cur_token_indices: list[int] = []

    def flush() -> None:
        nonlocal cur_word, cur_token_indices
        if not cur_word:
            return
        used = [raw[i] for i in sorted(set(cur_token_indices))]
        tokens.append(
            {
                "word": cur_word,
                "start": min(w["start"] for w in used),
                "end": max(w["end"] for w in used),
            }
        )
        cur_word = ""
        cur_token_indices = []

    prev_token: Optional[int] = None
    for c, t in zip(text, token_of_char):
        if t is None:
            continue
        if prev_token is not None and t != prev_token:
            flush()
        cur_word += c
        cur_token_indices.append(t)
        prev_token = t
    flush()

    return generate_word_srt(merge_khmer_compounds(tokens))


def segments_to_vtt(segments: list[Segment]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        start_ts = format_timestamp(seg.start).replace(",", ".")
        end_ts = format_timestamp(seg.end).replace(",", ".")
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(seg.text)
        lines.append("")
    return "\n".join(lines)
