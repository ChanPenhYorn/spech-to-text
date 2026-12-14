import asyncio
import os
import time

from telegram import Update
from telegram.ext import ContextTypes

from app.bot.responses import (
    WELCOME_MESSAGE,
    NO_AUDIO_MESSAGE,
    UNSUPPORTED_FILE_MESSAGE,
    USAGE_LIMIT_MESSAGE,
    STATS_HEADER,
    ENGINE_SWITCHED_MESSAGE,
    PROCESSING_MESSAGE,
    PROGRESS_TEMPLATE,
    CORRECTING_MESSAGE,
    CORRECTION_DONE_MESSAGE,
    CORRECTION_NO_CHANGE_MESSAGE,
    CORRECTION_NO_PREVIOUS_MESSAGE,
    CORRECTION_UNCHANGED_LABEL,
    CORRECTION_RESULT_LABEL,
    ORIGINAL_TEXT_LABEL,
    TEXT_LABEL,
    TRANSCRIPTION_DONE,
    TRANSCRIPTION_HEADER,
    LANGUAGE_LABEL,
    SRT_LANGUAGE_LABEL,
    get_language_display,
    SRT_FILE_LABEL,
    TIME_LABEL,
    TIME_SECONDS,
    USAGE_LABEL,
    BOT_TECH,
    ERROR_PREFIX,
    ERROR_LABEL,
)
from app.services import transcription as transcription_v1
from app.services.file_service import is_supported, download_audio
from app.services.audio_service import convert_to_wav
from app.services.subtitle_service import segments_to_text, segments_to_srt, corrected_chunks_to_srt
from app.services.usage_service import can_transcribe, increment_usage, get_remaining, is_admin
from app.services.llm_correction import correct_text, correct_segments
from app.services.word_timestamp_processor import process_segments
from app.utils.file_utils import cleanup_temp
from app.utils.logger import setup_logger
from app.config.settings import settings

logger = setup_logger(__name__)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    logger.info("User %s (%s) started the bot", user.id, user.full_name)
    engine = context.user_data.get("engine", "v1")
    engine_label = {"v1": "V1 Google STT standard"}.get(engine, engine)
    await update.message.reply_text(
        f"{WELCOME_MESSAGE}\n\n"
        f"Engine: {engine_label}\n"
        f"/v1 — Google STT standard"
    )


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show bot statistics."""
    try:
        engine = context.user_data.get("engine", "v1")
        engine_label = {"v1": "Google STT"}.get(engine, engine)
        msg = (
            f"{STATS_HEADER}\n"
            f"Engine: {engine_label}\n"
            f"Correction: AI (LLM) — auto on"
        )
        await update.message.reply_text(msg)
    except Exception as e:
        logger.error("stats_command failed: %s", e, exc_info=True)
        await update.message.reply_text(f"{ERROR_LABEL} {str(e)[:200]}")


async def v1_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data["engine"] = "v1"
    logger.info("User %s switched to V1 engine", update.effective_user.id)
    await update.message.reply_text(ENGINE_SWITCHED_MESSAGE)


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    message = update.message

    audio = message.audio or message.voice or message.document
    if not audio:
        await message.reply_text(NO_AUDIO_MESSAGE)
        return

    file_name = getattr(audio, "file_name", None) or f"{audio.file_id}.m4a"

    if not is_supported(file_name):
        await message.reply_text(UNSUPPORTED_FILE_MESSAGE)
        return

    logger.info("User %s sent audio: %s", user.id, file_name)

    if not can_transcribe(user.id):
        await message.reply_text(USAGE_LIMIT_MESSAGE)
        return

    temp_audio = None
    temp_wav = None
    start_time = time.time()

    try:
        file = await audio.get_file()
        temp_audio = await download_audio(file, file_name)

        loop = asyncio.get_event_loop()
        temp_wav = await loop.run_in_executor(None, convert_to_wav, temp_audio)

        engine = context.user_data.get("engine", "v1")
        transcribe_fn = transcription_v1.transcribe
        engine_label = "V1 Google STT standard"

        processing_msg = await message.reply_text(PROCESSING_MESSAGE)

        def _make_progress():
            import asyncio
            _msg = processing_msg
            _loop = loop
            def _cb(current: int, total: int) -> None:
                try:
                    asyncio.run_coroutine_threadsafe(
                        _msg.edit_text(
                            f"{PROCESSING_MESSAGE}\n"
                            f"{PROGRESS_TEMPLATE.format(current=current, total=total)}"
                        ),
                        _loop,
                    )
                except Exception:
                    logger.debug("Progress update failed (non-fatal)")
            return _cb

        result = await loop.run_in_executor(None, transcribe_fn, temp_wav, _make_progress())
        processed = await loop.run_in_executor(
            None, process_segments, result.segments, temp_wav
        )
        plain_text = segments_to_text(processed)

        context.user_data["last_stt"] = plain_text

        lang_display = get_language_display(result.language)
        used = increment_usage(user.id)
        remaining = get_remaining(user.id)
        usage_str = f"{USAGE_LABEL} ∞" if is_admin(user.id) else f"{USAGE_LABEL} {used}/{used + remaining} ដង"

        transcript_msg = (
            f"{TRANSCRIPTION_HEADER}\n"
            f"{LANGUAGE_LABEL} {lang_display}\n"
            f"{plain_text}\n\n"
            f"{usage_str}\n"
            f"Engine: {engine_label}"
        )
        await processing_msg.edit_text(transcript_msg)

        elapsed = int(time.time() - start_time)
        base_name = os.path.splitext(file_name)[0]
        srt_file_name = f"{base_name}.srt"

        def _srt_caption() -> str:
            return (
                f"{TRANSCRIPTION_DONE}\n"
                f"{SRT_FILE_LABEL} {srt_file_name}\n"
                f"{SRT_LANGUAGE_LABEL} {lang_display}\n"
                f"{TIME_LABEL} {elapsed} {TIME_SECONDS}\n"
                f"{usage_str}\n"
                f"{BOT_TECH}"
            )

        logger.info(
            "Completed for user %s: %d segments, %ds elapsed",
            user.id, len(result.segments), elapsed,
        )

        if settings.auto_llm_correct:
            async def _apply_correction() -> None:
                status_msg = None
                try:
                    status_msg = await message.reply_text(CORRECTING_MESSAGE)
                except Exception as e:
                    logger.debug("Correction status message failed: %s", e)

                corrected = None
                chunks = None
                try:
                    chunks = await asyncio.wait_for(
                        loop.run_in_executor(None, correct_segments, processed), timeout=60
                    )
                    corrected = " ".join(t for t, _ in chunks) if chunks else None
                except Exception as e:
                    logger.error("Background LLM correction failed: %s", e, exc_info=True)

                changed = bool(corrected and corrected != plain_text)
                if changed:
                    logger.info(
                        "LLM auto-correction applied: %d -> %d chars",
                        len(plain_text), len(corrected),
                    )
                    context.user_data["last_stt"] = corrected
                    try:
                        await asyncio.wait_for(
                            processing_msg.edit_text(
                                f"{TRANSCRIPTION_HEADER}\n"
                                f"{LANGUAGE_LABEL} {lang_display}\n"
                                f"{corrected}\n\n"
                                f"{usage_str}\n"
                                f"Engine: {engine_label}"
                            ),
                            timeout=20,
                        )
                    except Exception as e:
                        logger.debug("Correction message edit failed: %s", e)
                srt_content = (
                    corrected_chunks_to_srt(chunks)
                    if changed
                    else segments_to_srt(processed)
                )

                try:
                    await asyncio.wait_for(
                        message.reply_document(
                            document=srt_content.encode("utf-8"),
                            filename=srt_file_name,
                            caption=_srt_caption(),
                        ),
                        timeout=30,
                    )
                except Exception as e:
                    logger.error("Failed to send SRT: %s", e, exc_info=True)

                if status_msg is not None:
                    try:
                        await status_msg.edit_text(
                            CORRECTION_DONE_MESSAGE if changed else CORRECTION_NO_CHANGE_MESSAGE
                        )
                    except Exception as e:
                        logger.debug("Correction status update failed: %s", e)

            loop.create_task(_apply_correction())

    except ValueError as e:
        logger.error("Audio processing ValueError for user %s: %s", user.id, e, exc_info=True)
        await message.reply_text(f"{ERROR_PREFIX} Invalid audio or transcription data — {e}")
    except RuntimeError as e:
        logger.error("Audio processing RuntimeError for user %s: %s", user.id, e, exc_info=True)
        await message.reply_text(f"{ERROR_PREFIX} System error — {e}")
    except ConnectionError as e:
        logger.error("Audio processing connection error for user %s: %s", user.id, e, exc_info=True)
        await message.reply_text(f"{ERROR_PREFIX} Network connection to STT service lost. Please try again.")
    except OSError as e:
        logger.error("Audio processing OSError for user %s: %s", user.id, e, exc_info=True)
        await message.reply_text(f"{ERROR_PREFIX} File I/O error — {e}")
    except Exception as e:
        logger.error("Error processing audio for user %s: %s", user.id, str(e), exc_info=True)
        await message.reply_text(f"{ERROR_PREFIX} {str(e)}")

    finally:
        if temp_audio:
            cleanup_temp(temp_audio)
        if temp_wav:
            cleanup_temp(temp_wav)


async def correct_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Re-process the last STT result through LLM correction."""
    try:
        last_stt = context.user_data.get("last_stt")
        if not last_stt:
            await update.message.reply_text(CORRECTION_NO_PREVIOUS_MESSAGE)
            return

        processing_msg = await update.message.reply_text(CORRECTING_MESSAGE)

        loop = asyncio.get_event_loop()
        corrected = await loop.run_in_executor(None, correct_text, last_stt)

        if corrected == last_stt:
            await processing_msg.edit_text(
                f"{CORRECTION_UNCHANGED_LABEL}\n\n"
                f"{TEXT_LABEL}\n{corrected}"
            )
        else:
            await processing_msg.edit_text(
                f"{CORRECTION_RESULT_LABEL}\n{corrected}\n\n"
                f"{ORIGINAL_TEXT_LABEL}\n{last_stt}"
            )

        context.user_data["last_stt"] = corrected

    except Exception as e:
        logger.error("correct_command failed: %s", e, exc_info=True)
        await update.message.reply_text(f"{ERROR_LABEL} {str(e)[:200]}")
