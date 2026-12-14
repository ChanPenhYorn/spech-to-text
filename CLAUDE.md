# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A Telegram bot that transcribes Khmer audio using Google Cloud Speech-to-Text and corrects the transcript with an LLM (AI-only — no rule-based post-processing). The final SRT is word-by-word with real timestamps, rebuilt from the raw STT words.

## Commands

```bash
source .venv/bin/activate
pytest                      # all tests; sync-only, no Google creds needed
pytest tests/test_subtitle_service.py   # single file

python -m app.main          # bot
python -m app.run           # same (simple launcher)
```

**Requirement:** `ffmpeg` must be installed (16kHz mono WAV conversion, duration probing). No loudnorm filter — it caused quality regressions.

## Architecture

### Pipeline (AI-only)

```
Audio → ffmpeg 16kHz mono WAV → Google STT latest_short (15s chunks, 2s overlap)
  → _merge_subword_tokens() (SentencePiece ▁ prefix merging)
  → overlap dedup (skip words where start < prev_last_end)
  → process_segments() (timestamp normalization only — NO text rules; when audio_path is given it also clamps inflated STT word ends to real ffmpeg silencedetect pause boundaries, and words fully inside a pause attach to the pause START so they never land late)
  → LLM correction (llm_correction.py) per sentence-safe chunk
  → _align_corrected_words() (char-level Needleman–Wunsch)
  → word-by-word SRT
```

There is deliberately **no rule-based post-processing** (no word replacements, no compound tables, no filler lists, no auto-learned rules.json). All text correction is done by the LLM prompt in `CORRECTION_PROMPT` (llm_correction.py), which covers: hallucination deletion, misheard words, compound joining, fragment merging, English loanwords, spelling. The rules system was removed because auto-learned rules corrupted correct AI output (a learned rule replaced real content `អ្នក ទាំងអស់គ្នា` with the `!ByeBye!` STT artifact).

The prompt (based on `text.md`) instructs the LLM to return **JSON-only segments** (`{"segments": [{"start", "end", "text"}]}`). `_extract_corrected_text` parses this (markdown fences/stray prose tolerated) and joins the segment texts; LLM-provided start/end are discarded — real timestamps always come from the raw STT words via `_align_corrected_words`. If the LLM breaks JSON, the raw response is used as-is. The prompt's examples merge Khmer words without spaces; `_align_corrected_words`' merged-word splitting handles that.

`_safe_correct_chunk` guards each chunk against **degenerate LLM stubs**: if the corrected chunk returns under half the input length, the raw chunk is kept instead so a stub response (e.g. 3 chars) can never silently truncate the transcript.

### STT Engine

- **V1** (`transcription.py`): Default. Google STT `latest_short`, chunked at 15s with 2s overlap. Tail-retranscription logic for truncated audio. Accepts optional `progress_callback`.

### SRT Generation (subtitle_service.py)

- `_char_align`: global character-level Needleman–Wunsch alignment (GAP=-2, MATCH=2, MISMATCH=-1). Greedy substring matching was removed — it desynced on any rewritten word and emitted garbage fragments with wrong timestamps.
- **Corrected text is ground truth.** `_pair_sentences_to_tokens` runs one global char alignment per chunk (`_char_align` over `_normalize_khmer_variants`-normalized text); every corrected sentence is emitted verbatim and raw words only supply timestamps — raw words are never re-emitted. Sentences with no raw anchors take the gap between their neighbors' spans; regions then expand into unclaimed raw words. This replaced the old 1-raw-group→1-corrected-sentence greedy pairing, which silently dropped any corrected sentence sharing a raw group with another (Google STT merges several sentences into one punctuation-free group) and could inject raw words via the low-confidence raw fallback.
- `_align_corrected_words`: one SRT entry per space-delimited corrected word, timestamps interpolated from the raw words it aligns to. Merged fragment words ('ក ុំ ភ្ល' → 'កុំភ្លេច') stay one entry.
- **Merged-word splitting**: when the LLM merges several complete words into one unspaced string, the entry is split back into per-word entries — but only at raw-word boundaries where the second word matches the corrected text verbatim, is contiguous, and both adjacent raw words are phonologically complete (`_is_complete_word`). Reworded stretches stay merged; fragments never leak.
- `corrected_chunks_to_srt`: runs the alignment per correction chunk so one bad chunk can't desync the rest.
- `normalize_timestamps`: clamps negative durations and enforces MIN_DURATION (60ms) per entry. Only zero-length/inverted spans (duplicate copies, STT words sharing a span) advance the next word's floor — genuinely-short words' padding must not compound into transcript-wide drift.

### LLM Correction (llm_correction.py)

Cascades through backends in order until one succeeds:
1. **Alibaba Qwen** — `dashscope-intl.aliyuncs.com/compatible-mode/v1`, model `qwen-plus`
2. **OpenCode Zen** — `opencode.ai/zen/v1`, model `deepseek-v4-flash-free`

`set_corrector("qwen")` / `set_corrector("zen")` locks to one provider. Long transcripts are corrected in parallel sentence-boundary chunks (≤450 chars, ≤4 workers, `_split_segment_chunks` keeps each segment's timestamps attached). If all backends fail, returns original text. Correction is automatic on V1 output (`settings.auto_llm_correct`, default on; disable with `AUTO_LLM_CORRECT=false`). `/correct` re-runs it manually.

### Bot Commands

| Command | Description |
|---------|-------------|
| `/start` | Welcome + engine info |
| `/stats` | Engine + correction status |
| `/v1` | Google STT standard (default) |
| `/correct` | Re-process last STT through LLM correction |

### Usage Tracking

`usage_service.py` tracks per-user transcription counts in `app/training/data/usage.json`. `MAX_USAGE_PER_USER` from `.env` is enforced; admins bypass the cap. Uses fcntl-locked reads/writes via `app/utils/file_utils`.

## Configuration

Environment variables (via `.env`):
- `BOT_TOKEN` — Telegram bot token (required)
- `GOOGLE_APPLICATION_CREDENTIALS` — path to Google Cloud service account JSON (required)
- `QWEN_API_KEY` / `QWEN_MODEL` — Alibaba DashScope (intl) for LLM correction
- `OPENCODE_ZEN_API_KEY` / `OPENCODE_ZEN_MODEL` — OpenCode Zen fallback corrector
- `AUTO_LLM_CORRECT` — auto-correct each transcription (default: `true`)
- `LLM_CORRECTOR` — lock to `qwen` or `zen`
- `ALLOWED_USERS`, `ADMIN_USERS` — access control (empty = allow all)
- `MAX_USAGE_PER_USER` — max transcriptions per user (default: `2`)
- `TEMP_DIR` — temp audio dir (default: `./temp`)
- `LOG_LEVEL` — logging level (default: `INFO`)

Settings are loaded once at import time via a frozen `Settings` dataclass in `app/config/settings.py`. Note: settings.py calls `load_dotenv()` at import — tests that must not hit real APIs must `monkeypatch.delenv(...)` the API keys.

## Key Design Decisions

- **AI-only correction** — no rules.json, no auto-learn, no local rule pipeline. Learned rules destroyed correct AI output; the LLM prompt now owns all correction.
- **No loudnorm filter** in ffmpeg conversion — it caused quality regressions
- `speechContexts` with boost=10 hints Google STT toward common Khmer words and English tech terms
- **Word-by-word SRT from LLM text**: SRT text equals the corrected message exactly (whitespace-insensitive); timestamps come from raw-word alignment; merged LLM words are split only where provably safe
- **Auth token**: uses actual `credentials.expiry` with 5-min safety margin; falls back to cached token on refresh failure
- **Temp cleanup**: old temp files (>1hr) cleaned on bot startup via `file_utils.cleanup_old_temp_files()`

## Testing

Tests are sync-only unit tests using pytest. No async tests, no mocking of APIs except env-key deletion for the fallback test. Google STT credentials are not needed to run tests.

## No CI/Lint/Format

There is no CI pipeline, linter, formatter, or type checker configured.
