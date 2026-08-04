# AGENTS.md

Telegram bot transcribing Khmer audio via Google Speech-to-Text, with rule-based post-processing and an auto-learning pipeline. **`CLAUDE.md` is the authoritative, detailed reference — read it before making changes.**

## Commands

```bash
source .venv/bin/activate
pytest                      # all tests; sync-only, no Google creds needed
pytest tests/test_subtitle_service.py   # single file

python -m app.main              # bot only
python -m app.run               # bot + 6h auto-learn scheduler thread
python -m app.run --bot-only    # bot, no scheduler
python -m app.run --learn-only  # scheduler only
python -m app.training.train_model            # LoRA fine-tune Qwen2.5-0.5B
python -m app.training.learn_from_audio <a> <correct.txt>
```

No linter, formatter, typechecker, or CI exists — there is nothing to run after edits beyond pytest.

## Gotchas (things agents get wrong)

- **Rules are data, not code.** `WORD_REPLACEMENTS` / `KHMER_COMPOUNDS` / `FILLER_WORDS` live in `app/training/data/rules.json`, loaded by `subtitle_service.py` at import time. Editing a Python dict in the file has no effect. Change the JSON (or call `append_rules()`), then call `reload_rules()` — no bot restart needed.
- **Never write data files directly.** `app/training/data/*.json` are read/written with fcntl locking via `app/utils/file_utils.read_json_with_lock` / `write_json_with_lock`. Plain `open()` writes can race the bot/scheduler.
- **Post-processing is a deliberate pipeline** (`word_timestamp_processor.py:process_segments`): `collapse_repeated_phrases → remove_fillers → replace_words → merge_khmer_compounds → replace_words`. Do not "simplify" it — compound merging exposes words that need replacement (the final `replace_words` is required).
- **Watch for ping-pong rules.** Auto-learned rules can contradict each other (`"អញ្ចឹង"→"ហើយហ្ន"` vs `"ហើយហ្ន"→"អញ្ចឹង"` happened once). The double replace pass makes these conflicts visible — when a fix seems to not stick, check for a rule pointing the wrong direction.
- **`merge_khmer_compounds` loops until stable** (while-changed), enabling cascading merges; matching is case-insensitive for ASCII words.
- **Khmer spelling variants normalize for matching only** (`_normalize_khmer_variants`): coeng `ដ`→`ត`, `ឲ`→`ឱ`. Output text is never rewritten — variants match rules but keep their own spelling.
- **ffmpeg is required** (16kHz mono WAV conversion, duration probing). No loudnorm filter — it caused quality regressions.
- **Bot needs `BOT_TOKEN` + `GOOGLE_APPLICATION_CREDENTIALS`** (see `.env.example`); tests do not.
- **Model files are heavy**: fine-tuned adapter at `app/training/adapters/khmer_corrector/` loads lazily (MPS first, CPU fallback). `pairs.jsonl` training data is currently uncommitted in git — don't rely on it being in the repo.
- **LLM correction is automatic on V1/V2 output** (`settings.auto_llm_correct`, default on; disable with `AUTO_LLM_CORRECT=false`). Cascade: Alibaba Qwen (DashScope intl) → OpenCode Zen; `set_corrector("qwen"|"zen")` locks one provider. Long transcripts are corrected in parallel sentence-boundary chunks. Tests stub these backends. The correction prompt in `llm_correction.py` is Khmer-STT-specific — mishearings/hallucinations/loanwords — and is conservative (never paraphrases). `/correct` re-runs it manually.
- **Bot auto-learns from AI corrections (admin only)**: after each successful LLM correction, `learn_from_correction()` (`app/training/auto_learn.py`) saves the (raw STT, corrected) pair to `pairs.jsonl` and immediately extracts/applies quality-filtered rules to `rules.json` + `reload_rules()` — no restart needed. Only admins trigger learning; the extractor's validity filters keep noisy user transcripts from polluting rules.
- Scheduler sources come from `app/training/data/sources.json` (empty by default, created on first `app.run`).

## Architecture

- `app/main.py` — bot entrypoint + command registration (python-telegram-bot v22)
- `app/bot/handlers.py` — `/v1` `/v2` `/v3` `/learn` `/learn_yt` `/correct` `/undo` `/stats`
- `app/services/transcription.py` (V1, default) — Google STT `latest_short`, 15s chunks, 2s overlap, subword token merging, overlap dedup, tail retranscription
- `app/services/transcription_v2.py` — `latest_long`; `transcription_whisper.py` — faster-whisper Khmer (V3)
- `app/training/rule_extractor.py` → `auto_learn.py:apply_rules()` — extract rules from (STT, correct) pairs into `rules.json`
- Settings: frozen `Settings` dataclass in `app/config/settings.py`, env loaded once at import.
