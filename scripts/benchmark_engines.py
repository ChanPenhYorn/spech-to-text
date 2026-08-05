"""Benchmark the V1 Khmer transcription engine against a reference SRT.

Usage:
    source .venv/bin/activate
    python scripts/benchmark_engines.py <audio.m4a> <reference.srt>

Engine tested: V1 (Google latest_short). Runs through the real bot
pipeline: rule post-processing + Qwen LLM correction
(LLM_CORRECTOR=qwen). Scores are word-accuracy (SequenceMatcher) and
character-accuracy against the reference text.
"""
import argparse
import os
import re
import sys
import time
from difflib import SequenceMatcher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.services.audio_service import convert_to_wav
from app.services.llm_correction import correct_text, set_corrector
from app.services.subtitle_service import segments_to_text
from app.services.transcription import transcribe as transcribe_v1
from app.services.word_timestamp_processor import process_segments
from app.utils.file_utils import create_temp_file, cleanup_temp


def extract_reference(srt_path: str) -> str:
    words = []
    for line in open(srt_path, encoding="utf-8"):
        line = line.strip()
        if not line or line.isdigit() or "-->" in line:
            continue
        words.append(line)
    return " ".join(words)


def norm(text: str) -> str:
    text = re.sub(r"[។៕!?…\s]+", " ", text)
    return text.strip()


def score(text: str, ref: str) -> tuple[float, float]:
    wt = norm(text).split()
    wr = norm(ref).split()
    word_acc = SequenceMatcher(None, wt, wr).ratio()
    char_acc = SequenceMatcher(None, norm(text), norm(ref)).ratio()
    return word_acc, char_acc


def run(audio_wav: str, do_llm: bool) -> tuple[str, float, float]:
    t0 = time.time()
    result = transcribe_v1(audio_wav)
    processed = process_segments(result.segments, audio_wav)
    text = segments_to_text(processed)
    stt_secs = time.time() - t0

    if do_llm:
        t1 = time.time()
        text = correct_text(text)
        llm_secs = time.time() - t1
    else:
        llm_secs = 0
    return text, stt_secs, llm_secs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("reference")
    parser.add_argument("--no-llm", action="store_true", help="skip Qwen LLM correction")
    args = parser.parse_args()

    set_corrector("qwen")
    ref = extract_reference(args.reference)
    print(f"Reference: {len(ref)} chars")

    print("Converting audio to 16kHz mono WAV ...")
    wav = convert_to_wav(args.audio)

    engine = "v1"
    print(f"\n=== {engine} ===")
    try:
        text, stt_secs, llm_secs = run(wav, do_llm=not args.no_llm)
    except Exception as e:
        print(f"  FAILED: {e}")
        cleanup_temp(wav)
        sys.exit(1)
    word_acc, char_acc = score(text, ref)
    print(f"  word_acc={word_acc:.3f} char_acc={char_acc:.3f} "
          f"(stt={stt_secs:.0f}s llm={llm_secs:.0f}s)")
    out = os.path.join(os.path.dirname(args.audio), f"bench_{engine}.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  saved: {out}")

    print("\n================ SUMMARY ================")
    print(f"{'engine':<20} {'word_acc':>8} {'char_acc':>8} {'stt_s':>7} {'llm_s':>7}")
    print(f"{engine:<20} {word_acc:>8.3f} {char_acc:>8.3f} {stt_secs:>7.0f} {llm_secs:>7.0f}")

    cleanup_temp(wav)


if __name__ == "__main__":
    main()
