WELCOME_MESSAGE = (
    "👋 សូមស្វាគមន៍មកកាន់ប្រព័ន្ធប្រែសំឡេងជាអក្សរ\n"
    "🎤 ផ្ញើឯកសារសំឡេង (.m4a, .mp3, .wav, .ogg) ដើម្បីប្រែជាអក្សរ"
)

NO_AUDIO_MESSAGE = "🎤 សូមផ្ញើឯកសារសំឡេង (.m4a, .mp3, .wav, .ogg)"
UNSUPPORTED_FILE_MESSAGE = "⚠️ ប្រភេទឯកសារមិនគាំទ្រ។ សូមផ្ញើ .m4a, .mp3, .wav, .ogg"
USAGE_LIMIT_MESSAGE = "⚠️ អ្នកបានឈានដល់ការកំណត់ការប្រើប្រាស់។ សូមទាក់ទងអ្នកគ្រប់គ្រង។"

STATS_HEADER = "📊 ស្ថិតិប្រព័ន្ធ៖"
ENGINE_SWITCHED_MESSAGE = "✅ បានប្តូរទៅម៉ាស៊ីន Google STT V1 (standard)"

PROCESSING_MESSAGE = "⌛ កំពុងចាប់ផ្តើមបង្កើត SRT..."
PROGRESS_TEMPLATE = "ដំណើរការ {current}/{total}..."

CORRECTING_MESSAGE = "🤖 កំពុងកែកំហុសដោយ AI..."
CORRECTION_DONE_MESSAGE = "✨ ការកែកំហុសដោយ AI បានបញ្ចប់"
CORRECTION_NO_CHANGE_MESSAGE = "✨ AI មិនបានរកឃើញកំហុសទេ"
CORRECTION_NO_PREVIOUS_MESSAGE = "⚠️ មិនទាន់មានអត្ថបទប្រែសម្លេងទេ។ សូមផ្ញើឯកសារសំឡេងមុន។"
CORRECTION_UNCHANGED_LABEL = "✨ អត្ថបទដូចគ្នា (គ្មានការផ្លាស់ប្តូរ)"
CORRECTION_RESULT_LABEL = "✏️ អត្ថបទកែរួច៖"
ORIGINAL_TEXT_LABEL = "📝 អត្ថបទដើម៖"
TEXT_LABEL = "📝 អត្ថបទ៖"

TRANSCRIPTION_HEADER = "📝 ការប្រែសម្លេង៖"
LANGUAGE_LABEL = "\U0001f310 \u1797\u17b6\u179f\u17b6\u17d6"
LANGUAGE_KHMER = "🇰🇭 ខ្មែរ (កម្ពុជា)"
LANGUAGE_ENGLISH = "🇬🇧 អង់គ្លេស (English)"

TRANSCRIPTION_DONE = "🎉 ការប្រែសម្លេងបានបញ្ចប់!"
SRT_FILE_LABEL = "📄 ឯកសារ:"
TIME_LABEL = "⏱️ ពេលវេលាប្រតិបត្តិការ:"
TIME_SECONDS = "វិនាទី"
USAGE_LABEL = "✨ បានប្រើ"
SRT_LANGUAGE_LABEL = "\U0001f310 \u1797\u17b6\u179f\u17b6:"
BOT_TECH = "🤖 ប្រើប្រាស់បច្ចេកវិទ្យា A.I"

ERROR_PREFIX = "❌ ដំណើរការបរាជ័យ:"
ERROR_LABEL = "❌ កំហុស៖"


def get_language_display(lang_code: str) -> str:
    if lang_code.startswith("km"):
        return LANGUAGE_KHMER
    if lang_code.startswith("en"):
        return LANGUAGE_ENGLISH
    return f"\U0001f310 {lang_code}"
