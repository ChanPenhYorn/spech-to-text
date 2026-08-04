# -*- coding: utf-8 -*-
"""
Fully automated learning system:
1. Auto-extract rules from (STT, correct) pairs
2. Auto-update rules.json
3. Background scraper for YouTube Khmer content
"""
import asyncio
import json
import logging
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

logger = logging.getLogger(__name__)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "pairs.jsonl")


def _read_pairs() -> list[dict]:
    if not os.path.exists(DATA_PATH):
        return []
    with open(DATA_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def apply_rules(new_replacements: dict, new_compounds: list[tuple]) -> bool:
    """Update rules.json with new rules. Returns True on success."""
    try:
        from app.services.subtitle_service import append_rules
        added_repl, added_comp = append_rules(new_replacements, new_compounds)
        logger.info("Added %d replacements, %d compounds to rules.json", added_repl, added_comp)
        return True
    except Exception as e:
        logger.error("Failed to apply rules: %s", e, exc_info=True)
        return False


async def auto_learn_from_pairs() -> tuple[int, int]:
    """Auto-extract and apply rules from all accumulated pairs."""
    from app.training.rule_extractor import auto_extract_rules
    pairs = _read_pairs()
    if not pairs:
        return 0, 0

    all_repl = {}
    all_comp = set()
    for p in pairs:
        repl, comp = auto_extract_rules(p["input"], p["output"])
        all_repl.update(repl)
        all_comp.update(comp)

    if all_repl or all_comp:
        if apply_rules(all_repl, list(all_comp)):
            return len(all_repl), len(all_comp)
    return 0, 0


def learn_from_correction(stt_text: str, corrected_text: str) -> tuple[int, int]:
    """Save an (STT, corrected) pair from an LLM correction and immediately
    extract/apply any new rules. Returns (added_replacements, added_compounds).
    Called after every successful LLM auto-correction so the bot improves over
    time without manual /learn runs. Rules are quality-filtered by the
    extractor, and existing rules are never overwritten."""
    try:
        from app.training.rule_extractor import add_pair, auto_extract_rules

        add_pair(stt_text, corrected_text)

        repl, comp = auto_extract_rules(stt_text, corrected_text)
        if not repl and not comp:
            return 0, 0
        if apply_rules(repl, comp):
            from app.services.subtitle_service import reload_rules
            reload_rules()
            return len(repl), len(comp)
        return 0, 0
    except Exception as e:
        logger.error("learn_from_correction failed: %s", e, exc_info=True)
        return 0, 0


async def auto_train_model() -> bool:
    """Auto-train the Qwen model if enough pairs exist."""
    pairs = _read_pairs()
    if len(pairs) < 5:
        logger.info("Not enough pairs for training (%d < 5)", len(pairs))
        return False

    try:
        from app.training.train_model import train
        train()
        return True
    except Exception as e:
        logger.error("Auto-train failed: %s", e, exc_info=True)
        return False


async def scrape_youtube_channel(channel_url: str, max_videos: int = 3) -> int:
    """Auto-scrape a YouTube channel for Khmer videos with captions."""
    import yt_dlp

    learned = 0
    try:
        with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True}) as ydl:
            info = ydl.extract_info(channel_url, download=False)
            entries = info.get("entries", [])[:max_videos]

        for entry in entries:
            video_url = f"https://youtube.com/watch?v={entry['id']}"
            logger.info("Processing: %s", entry.get("title", video_url))

            result = await _process_youtube_video(video_url)
            if result:
                learned += 1

    except Exception as e:
        logger.error("Scrape failed: %s", e, exc_info=True)

    return learned


async def _process_youtube_video(url: str) -> bool:
    """Process a single YouTube video: download audio + captions, compare, learn."""
    import yt_dlp
    import webvtt
    from app.services.audio_service import convert_to_wav
    from app.services import transcription as transcription_v1
    from app.services.word_timestamp_processor import process_segments
    from app.services.subtitle_service import segments_to_text
    from app.training.learn_from_audio import find_diffs
    from app.training.rule_extractor import add_pair, auto_extract_rules

    temp_dir = os.path.join(os.path.dirname(__file__), "..", "..", "temp")
    os.makedirs(temp_dir, exist_ok=True)

    out_template = os.path.join(temp_dir, "%(id)s.%(ext)s")

    with yt_dlp.YoutubeDL({
        "format": "bestaudio/best",
        "outtmpl": out_template,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "m4a"}],
        "writesubtitles": True,
        "subtitleslangs": ["km"],
        "writeautomaticsub": False,
        "quiet": True,
    }) as ydl:
        info = ydl.extract_info(url, download=True)
        video_id = info["id"]

    audio_path = os.path.join(temp_dir, f"{video_id}.m4a")
    subs_path = os.path.join(temp_dir, f"{video_id}.km.vtt")

    if not os.path.exists(audio_path) or not os.path.exists(subs_path):
        return False

    captions = webvtt.read(subs_path)
    correct_text = " ".join(c.text.replace("\n", " ").strip() for c in captions)

    wav_path = convert_to_wav(audio_path)
    result = transcription_v1.transcribe(wav_path)
    segments = process_segments(result.segments, wav_path)
    our_text = segments_to_text(segments)

    add_pair(our_text, correct_text)

    repl, comp = auto_extract_rules(our_text, correct_text)
    if repl or comp:
        return apply_rules(repl, comp)

    return True
