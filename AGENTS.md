# AGENTS.md

Telegram bot transcribing Khmer audio via Google Speech-to-Text, with AI-only (LLM) correction and word-by-word SRT. **`CLAUDE.md` is the authoritative, detailed reference — read it before making changes.**

## Commands

```bash
source .venv/bin/activate
pytest                      # all tests; sync-only, no Google creds needed
pytest tests/test_subtitle_service.py   # single file

python -m app.main          # bot
python -m app.run           # same (simple launcher)
```

No linter, formatter, typechecker, or CI exists — there is nothing to run after edits beyond pytest.

## Gotchas (things agents get wrong)

- **Correction is AI-only. There is no rule system.** No `WORD_REPLACEMENTS`, `KHMER_COMPOUNDS`, `FILLER_WORDS`, no `rules.json`, no auto-learn pipeline, no scheduler. The rule system was removed because auto-learned compounds corrupted correct LLM output (a learned rule replaced real content `អ្នក ទាំងអស់គ្នា` with the STT hallucination artifact `!ByeBye!`). All text correction lives in the LLM prompt (`CORRECTION_PROMPT` in `app/services/llm_correction.py`). Do not reintroduce rule tables or learned pairs — the user's decision is AI instead.
- **The LLM returns JSON-only segments** (`{"segments": [{"start", "end", "text"}]}`). `_extract_corrected_text` parses this (markdown fences/stray prose tolerated) and joins segment texts; LLM-provided start/end are **discarded** — real timestamps always come from raw STT words via `_align_corrected_words`. If the LLM breaks JSON, the raw response is used as-is. The prompt's examples merge Khmer words without spaces — the merged-word splitting handles that.
- **`word_timestamp_processor.process_segments` is timestamp normalization only** (clamp negative durations, clamp inflated word ends to real ffmpeg silencedetect pauses when `audio_path` is given). Words fully inside a pause attach to the pause START (never the end) so they don't land late. It must NOT be turned back into a text pipeline.
- **Do not confuse LLM output with STT output.** STT text goes through Google STT → LLM correction → SRT alignment. When output looks wrong, check which stage produced it: check `_align_corrected_words` timing/entry boundaries (word-by-word SRT), and the LLM prompt (text content). Auto-learned rules are no longer a possible cause.
- **Merged-word splitting is deliberate and conservative.** `_align_corrected_words` splits a merged LLM token back into per-word entries only where the split word matches the corrected text verbatim, is contiguous, and both raw words are phonologically complete (`_is_complete_word`). Do not loosen it — reworded stretches must stay merged and fragment words must never leak into output.
- **`_normalize_khmer_variants` is for alignment matching only** — output text is never rewritten.
- **ffmpeg is required** (16kHz mono WAV conversion, duration probing). No loudnorm filter — it caused quality regressions.
- **Bot needs `BOT_TOKEN` + `GOOGLE_APPLICATION_CREDENTIALS`** (see `.env.example`); tests do not.
- **Never write data files directly.** `app/training/data/usage.json` is read/written with fcntl locking via `app/utils/file_utils.read_json_with_lock` / `write_json_with_lock`. Plain `open()` writes can race the bot.
- **LLM correction is automatic on V1 output** (`settings.auto_llm_correct`, default on; disable with `AUTO_LLM_CORRECT=false`). Cascade: Alibaba Qwen (DashScope intl) → OpenCode Zen; `set_corrector("qwen"|"zen")` locks one provider. Long transcripts are corrected in parallel sentence-boundary chunks; `_safe_correct_chunk` keeps the raw chunk when the LLM returns a stub (under half the input length) so a degenerate response can never silently truncate the transcript. Tests delete the API-key env vars to stub these backends. The prompt is Khmer-STT-specific — mishearings/hallucinations/loanwords — and conservative (never paraphrases). `/correct` re-runs it manually.

## Architecture

- `app/main.py` — bot entrypoint + command registration (python-telegram-bot v22)
- `app/bot/handlers.py` — `/start` `/stats` `/v1` `/correct`
- `app/services/subtitle_service.py` — V1 raw → `segments_to_text`/`segments_to_srt`, and LLM-corrected text → word-by-word SRT (`_char_align` Needleman–Wunsch + `_pair_sentences_to_tokens` + `_align_corrected_words` with merged-word splitting). Corrected text is ground truth: every corrected sentence is emitted verbatim and raw words only supply timestamps (never re-emitted) — the SRT text must equal the corrected message exactly.
- `app/services/transcription.py` (V1, default) — Google STT `latest_short`, 15s chunks, 2s overlap, subword token merging, overlap dedup, tail retranscription
- `app/services/llm_correction.py` — the single correction stage
- `app/services/usage_service.py` — per-user transcription counts in `app/training/data/usage.json`
- Settings: frozen `Settings` dataclass in `app/config/settings.py`, env loaded once at import.
