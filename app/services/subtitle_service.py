import json
import os
from typing import Any

from app.models.schemas import Segment

MIN_DURATION = 0.060
ADJUSTMENT_MS = 5

RULES_PATH = os.path.join(os.path.dirname(__file__), "..", "training", "data", "rules.json")
RULES_BACKUP_PATH = RULES_PATH + ".bak"


def _load_rules() -> dict:
    if not os.path.exists(RULES_PATH):
        return {"word_replacements": {}, "compounds": [], "filler_words": []}
    with open(RULES_PATH, encoding="utf-8") as f:
        return json.load(f)


def _save_rules(rules: dict) -> None:
    os.makedirs(os.path.dirname(RULES_PATH), exist_ok=True)
    if os.path.exists(RULES_PATH):
        import shutil
        shutil.copy2(RULES_PATH, RULES_BACKUP_PATH)
    with open(RULES_PATH, "w", encoding="utf-8") as f:
        json.dump(rules, f, ensure_ascii=False, indent=2)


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


def replace_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not words:
        return []
    ci_lookup = _make_ci_lookup()
    result = []
    for w in words:
        out = dict(w)
        word = out["word"]
        replacement = WORD_REPLACEMENTS.get(word)
        if replacement is None and word and word[0].isascii():
            replacement = ci_lookup.get(word.lower())
        if replacement is not None:
            if replacement == "":
                continue
            out["word"] = replacement
        result.append(out)
    return result


def merge_khmer_compounds(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not words:
        return []

    ci_pairs: dict[tuple[str, str], str] = {}
    for first, second, compound in KHMER_COMPOUNDS:
        if first and first[0].isascii() and second and second[0].isascii():
            ci_pairs[(first.lower(), second.lower())] = compound

    result = list(words)
    changed = True
    while changed:
        changed = False
        merged: list[dict[str, Any]] = []
        i = 0
        while i < len(result):
            current = result[i]
            matched = False
            for first, second, compound in KHMER_COMPOUNDS:
                if current["word"] == first and i + 1 < len(result) and result[i + 1]["word"] == second:
                    merged.append({
                        "word": compound,
                        "start": current["start"],
                        "end": result[i + 1]["end"],
                    })
                    i += 2
                    matched = True
                    changed = True
                    break
            if not matched:
                cur_word = current["word"]
                if cur_word and cur_word[0].isascii() and i + 1 < len(result):
                    nxt_word = result[i + 1]["word"]
                    ci_match = ci_pairs.get((cur_word.lower(), nxt_word.lower()))
                    if ci_match:
                        merged.append({
                            "word": ci_match,
                            "start": current["start"],
                            "end": result[i + 1]["end"],
                        })
                        i += 2
                        matched = True
                        changed = True
            if not matched:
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


def segments_to_vtt(segments: list[Segment]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        start_ts = format_timestamp(seg.start).replace(",", ".")
        end_ts = format_timestamp(seg.end).replace(",", ".")
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(seg.text)
        lines.append("")
    return "\n".join(lines)
