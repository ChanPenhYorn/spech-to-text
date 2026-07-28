# -*- coding: utf-8 -*-
"""
Usage: python -m app.training.learn_from_audio audio.m4a correct_text.txt [--update-rules]
"""
import json
import os
import re
import sys
from difflib import SequenceMatcher
from typing import Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from app.services import transcription as transcription_v1
from app.services.word_timestamp_processor import process_segments
from app.services.subtitle_service import (
    segments_to_text,
    WORD_REPLACEMENTS,
    KHMER_COMPOUNDS,
    merge_khmer_compounds,
    replace_words,
)
from app.services.audio_service import convert_to_wav
from app.training.rule_extractor import add_pair, is_valid_replacement, is_valid_compound

TEMP_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "temp")
os.makedirs(TEMP_DIR, exist_ok=True)


def run_stt(audio_path: str) -> str:
    wav_path = convert_to_wav(audio_path)
    result = transcription_v1.transcribe(wav_path)
    segments = process_segments(result.segments, wav_path)
    text = segments_to_text(segments)
    return text


def _norm(s: str) -> str:
    return re.sub(r'\s+', '', s)


def _find_word_indices(our_text: str, our_words: list[str], orig_start: int, orig_end: int) -> Tuple[Optional[int], Optional[int]]:
    """Find word indices spanning the original-text range [orig_start, orig_end)."""
    start_idx = None
    end_idx = None
    pos = 0
    for idx, w in enumerate(our_words):
        # Skip leading whitespace to find where this word starts
        while pos < len(our_text) and our_text[pos].isspace():
            pos += 1
        word_start = pos
        word_end = pos + len(w)
        if orig_start >= word_start and orig_start < word_end:
            start_idx = idx
        if orig_end > word_start and orig_end <= word_end:
            end_idx = idx
            break
        pos = word_end
    return start_idx, end_idx


def _build_pos_map(text: str) -> list[int]:
    """Map each stripped char position to its original position (with spaces)."""
    mapping = []
    for i, ch in enumerate(text):
        if not ch.isspace():
            mapping.append(i)
    return mapping


def _simulate_post_process(text: str) -> str:
    """Mirror the production double-pass post-processing (replace_words ->
    merge_khmer_compounds -> replace_words) so a single learning pass sees the
    final text the bot would output. Operates in memory only; raw STT text is
    untouched."""
    words = text.split()
    word_dicts = [
        {"word": w, "start": float(i), "end": float(i) + 0.1}
        for i, w in enumerate(words)
    ]
    # Mirror process_segments: replace -> merge (which itself is while-changed)
    word_dicts = replace_words(word_dicts)
    word_dicts = merge_khmer_compounds(word_dicts)
    # One more replace pass — merge can produce new words that need replacement
    word_dicts = replace_words(word_dicts)
    return " ".join(w["word"] for w in word_dicts)


def find_diffs(our_text: str, correct_text: str) -> list[dict]:
    """Compare our STT output with correct text, find meaningful errors."""
    # Simulate post-processing so the diff compares final bot output, not raw STT.
    # This catches compound-merging cascades in a single pass instead of needing
    # multiple `/learn` runs.
    processed_text = _simulate_post_process(our_text)
    our_text_for_diff = processed_text
    our_stripped = _norm(processed_text)
    correct_stripped = _norm(correct_text)
    our_words = our_text_for_diff.split()
    pos_map = _build_pos_map(our_text_for_diff)

    matcher = SequenceMatcher(None, our_stripped, correct_stripped)
    diffs = []

    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op != "replace":
            continue
        bad_seq = our_stripped[i1:i2]
        good_seq = correct_stripped[j1:j2]
        if not bad_seq or not good_seq:
            continue
        if len(bad_seq) <= 1 and len(good_seq) <= 1:
            continue  # skip single-char noise

        # Strip common prefix/suffix to isolate the actual diff
        # This prevents punctuation or adjacent words from leaking into the diff
        common_prefix_len = 0
        for a, b in zip(bad_seq, good_seq):
            if a == b:
                common_prefix_len += 1
            else:
                break
        common_suffix_len = 0
        for a, b in zip(reversed(bad_seq[common_prefix_len:]), reversed(good_seq[common_prefix_len:])):
            if a == b:
                common_suffix_len += 1
            else:
                break
        bad_seq = bad_seq[common_prefix_len:len(bad_seq) - common_suffix_len]
        good_seq = good_seq[common_prefix_len:len(good_seq) - common_suffix_len]

        if not bad_seq or not good_seq:
            continue

        # Map stripped positions back to original text positions
        if i1 >= len(pos_map):
            continue
        orig_start = pos_map[i1] + common_prefix_len
        orig_end = pos_map[i2 - 1] + 1 if i2 - 1 < len(pos_map) else orig_start + len(bad_seq)

        # Find the word(s) containing the error span
        start_word_idx, end_word_idx = _find_word_indices(our_text_for_diff, our_words, orig_start, orig_end)

        if start_word_idx is None:
            continue

        affected_words = our_words[start_word_idx:end_word_idx + 1] if end_word_idx is not None else [our_words[start_word_idx]]
        affected_text = " ".join(affected_words)
        full_bad = "".join(affected_words)

        # Skip if bad_seq doesn't substantially appear in affected words
        if bad_seq not in full_bad and full_bad not in bad_seq:
            continue

        # Determine rule type
        if len(affected_words) == 1:
            rule_type = "WORD_REPLACEMENT"
            key = affected_words[0]
            value = good_seq
            if key != bad_seq:
                continue
            if not is_valid_replacement(key, value):
                continue
        else:
            rule_type = "COMPOUND"
            key = tuple(affected_words)
            value = good_seq
            if "".join(affected_words) != bad_seq:
                continue
            if len(key) >= 2 and not is_valid_compound((key[0], key[1], value)):
                continue

        # Check if already handled
        already_have = False
        if rule_type == "WORD_REPLACEMENT" and key in WORD_REPLACEMENTS:
            already_have = True
        elif rule_type == "COMPOUND":
            for a, b, c in KHMER_COMPOUNDS:
                if len(key) >= 2 and a == key[0] and b == key[1] and c == value:
                    already_have = True
                    break

        diffs.append({
            "bad_seq": bad_seq,
            "good_seq": good_seq,
            "affected_words": affected_words,
            "affected_text": affected_text,
            "rule_type": rule_type,
            "key": key,
            "value": value,
            "already_have": already_have,
        })

    return diffs


def generate_rule_text(diff: dict) -> str:
    if diff["already_have"]:
        return f'  # Already exists: {diff["affected_text"]} → {diff["value"]}'
    if diff["rule_type"] == "WORD_REPLACEMENT":
        return f'    "{diff["key"]}": "{diff["value"]}",'
    else:
        words = diff["key"]
        return f'    ("{words[0]}", "{words[1]}", "{diff["value"]}"),'


def show_report(our_text: str, correct_text: str, diffs: list[dict]) -> None:
    print("=" * 60)
    print("LEARNING REPORT")
    print("=" * 60)
    print()
    print("OUR STT OUTPUT:")
    print(f"  {our_text}")
    processed = _simulate_post_process(our_text)
    if processed != our_text:
        print()
        print("AFTER POST-PROCESSING (replace + compound merge):")
        print(f"  {processed}")
    print()
    print("CORRECT TEXT:")
    print(f"  {correct_text}")
    print()
    print("DETECTED DIFFERENCES:")
    print()

    new_rules = 0
    existing_rules = 0
    for d in diffs:
        status = "✓ ALREADY FIXED" if d["already_have"] else "✗ NEW ERROR"
        print(f"  {status}")
        print(f"    Heard:   {d['affected_text']}")
        print(f"    Correct: {d['value']}")
        print(f"    Rule:    {d['rule_type']}: {generate_rule_text(d)}")
        print()
        if d["already_have"]:
            existing_rules += 1
        else:
            new_rules += 1

    print(f"Summary: {new_rules} new errors found, {existing_rules} already covered by rules")
    print()


def update_rules_file(diffs: list[dict]) -> None:
    from app.services.subtitle_service import append_rules

    new_replacements = {}
    new_compounds = []
    for d in diffs:
        if d["already_have"]:
            continue
        if d["rule_type"] == "WORD_REPLACEMENT":
            new_replacements[d["key"]] = d["value"]
        else:
            words = d["key"]
            new_compounds.append((words[0], words[1], d["value"]))

    added_repl, added_comp = append_rules(new_replacements, new_compounds)
    print(f"Added {added_repl} WORD_REPLACEMENTS, {added_comp} KHMER_COMPOUNDS to rules.json")


def _download_from_url(url: str) -> Optional[str]:
    """Download audio from URL. Supports direct audio files and YouTube."""
    import requests
    from urllib.parse import urlparse

    parsed = urlparse(url)
    ext = os.path.splitext(parsed.path)[1].lower()
    supported_exts = {".mp3", ".m4a", ".wav", ".ogg", ".mp4", ".webm"}

    # Direct audio file URL
    if ext in supported_exts:
        out_path = os.path.join(TEMP_DIR, f"url_audio{ext}")
        print(f"Downloading audio from {url}...")
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Downloaded to {out_path}")
        return out_path

    # YouTube or other site — try yt-dlp
    try:
        import yt_dlp

        out_path = os.path.join(TEMP_DIR, "%(id)s.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_path,
            "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "m4a"}],
            "quiet": True,
        }
        print(f"Extracting audio from {url} using yt-dlp...")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            audio_path = os.path.join(TEMP_DIR, f"{info['id']}.m4a")
        print(f"Extracted to {audio_path}")
        return audio_path
    except ImportError:
        print("yt-dlp not installed. Install with: pip install yt-dlp")
        return None
    except Exception as e:
        print(f"Failed to download from {url}: {e}")
        return None


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    source = sys.argv[1]
    text_path_or_text = sys.argv[2]
    update = "--update-rules" in sys.argv

    # Determine correct text: from file or inline
    if os.path.exists(text_path_or_text):
        with open(text_path_or_text, encoding="utf-8") as f:
            correct_text = f.read().strip()
        print(f"Loaded correct text from file ({len(correct_text)} chars)")
    else:
        correct_text = text_path_or_text.strip()
        print(f"Using inline correct text ({len(correct_text)} chars)")

    # Determine audio source: file or URL
    if source.startswith(("http://", "https://")):
        audio_path = _download_from_url(source)
        if not audio_path:
            print("Failed to get audio from URL.")
            sys.exit(1)
    elif os.path.exists(source):
        audio_path = source
    else:
        print(f"Source not found: {source}")
        sys.exit(1)

    print("Running STT...")
    our_text = run_stt(audio_path)
    add_pair(our_text, correct_text)

    diffs = find_diffs(our_text, correct_text)
    show_report(our_text, correct_text, diffs)

    if update and diffs:
        confirm = input("Apply these new rules? (y/N): ")
        if confirm.lower() == "y":
            update_rules_file(diffs)
            print("Rules updated. Restart the bot to apply.")
        else:
            print("Skipping rule update.")


if __name__ == "__main__":
    main()
