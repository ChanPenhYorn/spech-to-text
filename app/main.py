from telegram.ext import Application, CommandHandler, MessageHandler, filters

from app.config.settings import settings
from app.bot.handlers import start_command, v1_command, v2_command, v3_command, handle_audio, learn_command, learn_yt_command, correct_command, stats_command, undo_command
from app.services.llm_correction import set_corrector
from app.utils.file_utils import cleanup_old_temp_files
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


def main() -> None:
    if not settings.bot_token:
        logger.error("BOT_TOKEN is not set. Create a .env file based on .env.example")
        return

    if settings.llm_corrector:
        set_corrector(settings.llm_corrector)

    app = (
        Application.builder()
        .token(settings.bot_token)
        .read_timeout(120)
        .write_timeout(120)
        .connect_timeout(60)
        .build()
    )

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("stats", stats_command))
    app.add_handler(CommandHandler("v2", v2_command))
    app.add_handler(CommandHandler("v1", v1_command))
    app.add_handler(CommandHandler("v3", v3_command))
    app.add_handler(CommandHandler("learn", learn_command))
    app.add_handler(CommandHandler("correct", correct_command))
    app.add_handler(CommandHandler("undo", undo_command))
    app.add_handler(CommandHandler("learn_yt", learn_yt_command))
    app.add_handler(MessageHandler(filters.AUDIO | filters.VOICE | filters.Document.ALL, handle_audio))

    logger.info("Bot started. Max usage: %d", settings.max_usage_per_user)
    cleanup_old_temp_files()
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
