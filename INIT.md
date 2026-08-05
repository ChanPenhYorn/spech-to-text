# Speech-to-Text Khmer Bot — Project Init

## Overview
Telegram bot that transcribes Khmer audio using Google STT V1 (`latest_short` model), corrects the text with an LLM (AI-only — no rule tables, no auto-learn), and produces word-by-word SRT with real timestamps.

## Architecture

### Pipeline
```
Audio (.m4a/.mp3/.wav/.ogg)
  → ffmpeg 16kHz mono WAV
  → Google STT latest_short (15s chunks, 2s overlap, subword token merging)
  → overlap dedup → timestamp normalization (no text rules)
  → LLM correction (auto, per sentence-safe chunk)
  → _align_corrected_words (char-level Needleman–Wunsch + merged-word splitting)
  → word-by-word SRT + plain text output
```

### Key Files

| File | Purpose |
|------|---------|
| `app/main.py` | Bot entry point, command registration |
| `app/bot/handlers.py` | Telegram handlers: /start, /stats, /v1, /correct |
| `app/services/transcription.py` | V1 engine: Google STT latest_short, chunking, overlap dedup |
| `app/services/subtitle_service.py` | V1 raw → text/SRT; LLM-corrected text → word-by-word SRT (`_char_align` + `_align_corrected_words`) |
| `app/services/word_timestamp_processor.py` | Timestamp normalization only (clamps negative durations; clamps inflated word ends to real silencedetect pauses when audio_path given; words fully inside a pause attach to the pause START) |
| `app/services/llm_correction.py` | The single correction stage (Qwen → OpenCode Zen cascade) |
| `app/services/usage_service.py` | Per-user transcription counts (`app/training/data/usage.json`) |

## Bot Commands

| Command | Description |
|---------|-------------|
| `/start` | Welcome + engine info |
| `/stats` | Engine + correction status |
| `/v1` | Google STT standard (default) |
| `/correct` | Re-run LLM correction on last STT |

## STT Engine Details

### V1 (Default)
- `model: latest_short` — significantly more accurate than default
- `CHUNK_DURATION=15` seconds, `CHUNK_OVERLAP=2` seconds
- `_merge_subword_tokens()` — merges SentencePiece `▁` prefixed tokens
- Overlap dedup: skip words with `start < prev_last_end`
- Audio: ffmpeg conversion to 16kHz mono WAV (no loudnorm — caused regressions)

## Correction (AI-only)

- The LLM prompt (`CORRECTION_PROMPT` in `llm_correction.py`) handles: hallucination deletion (e.g. `!ByeBye!`), misheard words, fragment merging, compound joining, English loanwords, Khmer spelling. It never paraphrases.
- Backend cascade: Alibaba Qwen (DashScope intl, `qwen-plus`) → OpenCode Zen (`deepseek-v4-flash-free`). `LLM_CORRECTOR=qwen|zen` locks one provider.
- Long transcripts are corrected in parallel sentence-boundary chunks (≤450 chars, ≤4 workers).
- The rule-based post-processing / auto-learn system was **removed**: auto-learned compounds corrupted correct LLM output (a learned rule replaced real content `អ្នក ទាំងអស់គ្នា` with the STT artifact `!ByeBye!`).

## Word-by-Word SRT

- Corrected words are aligned to raw STT words by global character-level Needleman–Wunsch (`_char_align`), so fragments, reworded phrases, insertions/deletions inherit real timestamps.
- One SRT entry per corrected word; a merged LLM token is split back into per-word entries only where the split word matches verbatim, is contiguous, and both raw words are phonologically complete (`_is_complete_word`).

## Setup on New PC

```bash
# Clone + install
git clone <repo> && cd spech-to-text
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg

# Environment
cp .env.example .env
# Edit .env: BOT_TOKEN, GOOGLE_APPLICATION_CREDENTIALS, QWEN_API_KEY (and/or OPENCODE_ZEN_API_KEY)

# Run
python -m app.main
```
