# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A Telegram bot that transcribes Khmer audio using Google Cloud Speech-to-Text, with rule-based post-processing for Khmer language corrections and an auto-learning pipeline that extracts rules from user-provided correct text.

## Commands

```bash
# Setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill BOT_TOKEN + GOOGLE_APPLICATION_CREDENTIALS

# Run
python -m app.main              # bot only
python -m app.run               # bot + background auto-learn scheduler
python -m app.run --bot-only    # bot without scheduler
python -m app.run --learn-only  # scheduler only

# Training
python -m app.training.train_model                              # LoRA fine-tune Qwen2.5-0.5B
python -m app.training.learn_from_audio <audio> <correct.txt>   # compare STT vs correct text

# Tests
pytest                              # all tests
pytest tests/test_subtitle_service.py  # single file
```

**Requirement:** `ffmpeg` must be installed (used for audio conversion to 16kHz mono WAV and duration probing).

## Architecture

### Transcription Pipeline

```
Audio → ffmpeg 16kHz mono WAV → Google STT latest_short (15s chunks, 2s overlap)
  → _merge_subword_tokens() (SentencePiece ▁ prefix merging)
  → overlap dedup (skip words where start < prev_last_end)
  → normalize_word_timestamps → replace_words → merge_khmer_compounds → replace_words
  → SRT (sentence-level blocks) + plain text output
```

The post-processing in `word_timestamp_processor.py` runs a **double pass**: `replace_words → merge_khmer_compounds → replace_words`. This is intentional — compound merging can expose words that need replacement.

### Rules Storage (Refactored)

Rules are now stored in `app/training/data/rules.json` instead of hardcoded in Python. `subtitle_service.py` loads from JSON at import time.

- **`WORD_REPLACEMENTS`**: `dict[str, str]` — direct word substitutions (e.g., `"ហ្វេសប៊ុក" → "Facebook"`)
- **`KHMER_COMPOUNDS`**: `list[tuple[str, str, str]]` — `(word1, word2, merged)` — multi-pass while-changed loop enables cascading merges
- **`merge_khmer_compounds`** runs in a loop until no changes
- **`append_rules()`** appends to `rules.json` and refreshes in-memory dicts instantly
- **`undo_last_rules()`** restores backup from `rules.json.bak`
- **Case-insensitive matching** for English words in both `replace_words()` and `merge_khmer_compounds()`

### Three STT Engines

- **V1** (`transcription.py`): Default and best. Google STT `latest_short`, chunked at 15s with 2s overlap. Has tail-retranscription logic for audio that gets truncated. Accepts optional `progress_callback`.
- **V2** (`transcription_v2.py`): Google STT V2 `latest_long`. Uses a hardcoded recognizer name.
- **V3** (`transcription_whisper.py`): faster-whisper Khmer model. VAD filter enabled, `beam_size=5`, word-level timestamps.

### Bot Commands

| Command | Description |
|---------|-------------|
| `/start` | Welcome + engine info |
| `/stats` | Rules count, training pairs, model status |
| `/v1` | Google STT standard (default) |
| `/v2` | Google STT latest_long |
| `/v3` | Whisper Khmer |
| `/learn <correct text>` | Compare last STT with correct text → auto-extract rules |
| `/learn_yt <URL>` | Download YouTube audio + captions → compare → learn |
| `/correct` | Re-process last STT through LLM correction |
| `/undo` | Revert the last auto-learned rule changes |

### Auto-Learning System

The `/learn` and `/learn_yt` bot commands trigger:
1. `rule_extractor.py` — character-level diff between STT output and correct text, deduplicated pair storage
2. `auto_learn.py:apply_rules()` — appends new entries to `rules.json` via `subtitle_service.append_rules()`
3. No bot restart needed — rules are active immediately via `reload_rules()`

### Usage Tracking

`usage_service.py` tracks per-user transcription counts in `app/training/data/usage.json`. `MAX_USAGE_PER_USER` from `.env` is enforced. Admins bypass the usage cap entirely. The `/start` reply and SRT caption show `used/total` counts.

### LLM Correction (`/correct` Command)

`llm_correction.py` re-processes STT output through an LLM to fix Khmer errors. Cascades through 5 backends in order until one succeeds:
1. **OpenRouter** — `openrouter.ai/api/v1/chat/completions`, model `qwen/qwen2.5-vl-72b-instruct`
2. **DeepSeek** — `api.deepseek.com`, model `deepseek-chat`
3. **Gemini** — `generativelanguage.googleapis.com`, model `gemini-1.5-flash`
4. **Ollama** — local `localhost:11434`, model `qwen2.5:3b`
5. **Transformers** — local HuggingFace `Qwen/Qwen2.5-0.5B-Instruct` (same as learner)

Each backend checks connectivity before sending. If all fail, returns original text. `set_corrector("ollama")` / `set_corrector("transformers")` / etc. locks to one provider. `correct_text(text)` is the public entry point.

### Learner Model (LoRA Fine-Tune)

`learner.py` holds a PEFT/LoRA fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` for local Khmer correction. Adapter stored at `app/training/adapters/khmer_corrector/`. Loaded lazily (only on first `correct_with_learner()` call) with MPS priority, falls back to CPU. Trained via:

```bash
python -m app.training.train_model
```

### Background Auto-Scheduler

`auto_scheduler.py` runs a background loop every 6 hours that:
1. Reads Khmer YouTube sources from `app/training/data/sources.json`
2. Downloads audio + webvtt captions via yt-dlp
3. Transcribes audio with V1 engine
4. Compares vs captions via `rule_extractor.auto_extract_rules()`
5. Applies new rules to `rules.json` if any extracted

### Run Modes

`app/run.py` launches the bot with optional background auto-learn. Three modes via `python -m app.run`:
- No flags → bot + scheduler in daemon thread
- `--bot-only` → bot only
- `--learn-only` → scheduler only

## Configuration

Environment variables (via `.env`):
- `BOT_TOKEN` — Telegram bot token (required)
- `GOOGLE_APPLICATION_CREDENTIALS` — path to Google Cloud service account JSON (required)
- `ALLOWED_USERS` — comma-separated user IDs (empty = allow all)
- `ADMIN_USERS` — comma-separated admin IDs (default: `6203285494`, admins bypass usage caps)
- `MAX_USAGE_PER_USER` — max transcriptions per user (default: `2`)
- `TEMP_DIR` — directory for temporary audio files (default: `./temp`)
- `LOG_LEVEL` — logging level (default: `INFO`)

Settings are loaded once at import time via a frozen `Settings` dataclass in `app/config/settings.py`.

## Key Design Decisions

- **No loudnorm filter** in ffmpeg conversion — it caused quality regressions
- `speechContexts` with boost=10 is used to hint Google STT toward common Khmer words and English tech terms
- **SRT grouping**: words are grouped into ~6-second subtitle blocks, breaking at Khmer punctuation (។?!.), natural pauses >1.5s gaps, and sentence boundaries
- **Auth token**: uses actual `credentials.expiry` with 5-min safety margin; falls back to cached token on refresh failure
- **Temp cleanup**: old temp files (>1hr) cleaned on bot startup via `file_utils.cleanup_old_temp_files()`
- **Training pairs**: deduplicated by matching `(input, output)` against existing pairs

## Testing

Tests are sync-only unit tests using pytest. No async tests, no mocking, no integration tests. Google STT credentials are not needed to run tests.

## No CI/Lint/Format

There is no CI pipeline, linter, formatter, or type checker configured.
