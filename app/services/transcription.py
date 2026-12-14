import base64
import subprocess
import time
from typing import Callable, Optional

import requests
from google.auth import default
from google.auth.transport.requests import Request as AuthRequest

from app.models.schemas import Segment, TranscriptionResult
from app.utils.file_utils import create_temp_file, cleanup_temp
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

_token: Optional[str] = None
_token_expiry: float = 0
CHUNK_DURATION = 15
CHUNK_OVERLAP = 2


def _merge_subword_tokens(tokens: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    words: list[tuple[str, float, float]] = []
    current_word = ""
    current_start = 0.0
    current_end = 0.0

    for txt, st, et in tokens:
        if txt.startswith("▁"):
            if current_word:
                words.append((current_word, current_start, current_end))
            current_word = txt[1:]
            current_start = st
            current_end = et
        else:
            current_word += txt
            current_end = et

    if current_word:
        words.append((current_word, current_start, current_end))

    return words


def _get_bearer_token() -> str:
    global _token, _token_expiry
    if time.time() >= _token_expiry:
        try:
            credentials, _ = default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            credentials.refresh(AuthRequest())
            _token = credentials.token
            if credentials.expiry:
                _token_expiry = credentials.expiry.timestamp() - 300
            else:
                _token_expiry = time.time() + 3000
            logger.info("Google Cloud token refreshed, expires in %ds", int(_token_expiry - time.time()))
        except Exception as e:
            logger.error("Failed to refresh Google Cloud token: %s", e, exc_info=True)
            if _token:
                logger.warning("Using cached token despite refresh failure")
                return _token
            raise RuntimeError(f"Google Cloud authentication failed: {e}") from e
    return _token


def _get_duration(audio_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            audio_path,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return float(result.stdout.strip())


def _split_audio(audio_path: str, chunk_duration: int) -> list[tuple[float, float, str]]:
    duration = _get_duration(audio_path)
    chunks: list[tuple[float, float, str]] = []
    official_start = 0

    while official_start < duration:
        actual_start = max(0, official_start - CHUNK_OVERLAP)
        chunk_end = min(duration, official_start + chunk_duration + CHUNK_OVERLAP)
        chunk_len = chunk_end - actual_start
        output_path = create_temp_file(suffix=".wav")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", audio_path,
                "-ss", str(actual_start),
                "-t", str(chunk_len),
                "-ar", "16000", "-ac", "1", "-sample_fmt", "s16",
                output_path,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        chunks.append((official_start, actual_start, output_path))
        official_start += chunk_duration

    return chunks


def _duration_to_seconds(t) -> float:
    if isinstance(t, dict):
        return t.get("seconds", 0) + t.get("nanos", 0) / 1e9
    s = str(t).rstrip("s")
    return float(s)


def _transcribe_chunk(audio_path: str, time_offset: float, token: str) -> tuple[list[Segment], str, float]:
    logger.info("Reading audio chunk: %s", audio_path)
    with open(audio_path, "rb") as f:
        content = f.read()

    encoded = base64.b64encode(content).decode("utf-8")

    # Try synchronous recognize first (faster for chunks)
    body = {
        "config": {
            "encoding": "LINEAR16",
            "sampleRateHertz": 16000,
            "languageCode": "km-KH",
            "alternativeLanguageCodes": ["en-US"],
            "enableWordTimeOffsets": True,
            "enableAutomaticPunctuation": True,
            "model": "latest_short",
            "speechContexts": [{
                "phrases": [                    "ChatGPT",
                    "Gemini",
                    "DeepFake",
                    "AI Act",
                    "AI",
                    "OpenAI",
                    "Chatbot",
                    "Android",
                    "iPhone",
                    "ទូរស័ព្ទ",
                    "ទិន្នន័យ",
                    "គណនី",
                    "លុប",
                    "App",
                    "server",
                    "Google",
                    "YouTube",
                    "Facebook",
                    "Telegram",
                    "WhatsApp",
                    "Windows",
                    "MacBook",
                    "email",
                    "password",
                    "account",
                    "subscription",
                    "billing",
                    "payment",
                    "invoice",
                    "profile",
                    "settings",
                    "security",
                    "update",
                    "download",
                    "upload",
                    "login",
                    "Wi-Fi",
                    "Bluetooth",
                    "backup",
                    "browser",
                    "keyboard",
                    "screen",
                    "battery",
                    "camera",
                    "laptop",
                    "computer",
                    "software",
                    "hardware",
                    "meeting",
                    "schedule",
                    "deadline",
                    "budget",
                    "contract",
                    "salary",
                    "training",
                    "interview",
                    "manager",
                    "team",
                    "project",
                    "report",
                    "marketing",
                    "sales",
                    "customer",
                    "support",
                    "data",
                    "database",
                    "network",
                    "privacy",
                    "policy",
                    "terms",
                    "license",
                    "version",
                    "link",
                    "click",
                    "notification",
                    "face",
                    "message",
                    "chat",
                    "video call",
                    "voice call",
                    "group chat",
                    "channel",
                    "story",
                    "post",
                    "comment",
                    "like",
                    "share",
                    "follow",
                    "stream",
                    "live stream",
                    "content",
                    "creator",
                    "influencer",
                    "viewer",
                    "headphones",
                    "microphone",
                    "speaker",
                    "charger",
                    "smartphone",
                    "tablet",
                    "smartwatch",
                    "television",
                    "refund",
                    "discount",
                    "promotion",
                    "offer",
                    "transfer",
                    "bank",
                    "bank account",
                    "QR code",
                    "transaction",
                    "delivery",
                    "shipping",
                    "tracking number",
                    "address",
                    "phone number",
                    "customer service",
                    "department",
                    "human resources",
                    "HR",
                    "finance",
                    "accounting",
                    "logistics",
                    "operations",
                    "planning",
                    "strategy",
                    "analysis",
                    "research",
                    "development",
                    "design",
                    "designer",
                    "developer",
                    "engineer",
                    "programmer",
                    "tester",
                    "intern",
                    "employee",
                    "staff",
                    "colleague",
                    "client",
                    "partner",
                    "supplier",
                    "vendor",
                    "appointment",
                    "conference",
                    "workshop",
                    "seminar",
                    "presentation",
                    "slides",
                    "document",
                    "file",
                    "folder",
                    "send",
                    "receive",
                    "confirm",
                    "approve",
                    "reject",
                    "cancel",
                    "accept",
                    "submit",
                    "process",
                    "progress",
                    "status",
                    "result",
                    "feedback",
                    "review",
                    "rating",
                    "survey",
                    "agenda",
                    "minutes",
                    "summary",
                    "overview",
                    "education",
                    "school",
                    "university",
                    "college",
                    "student",
                    "professor",
                    "course",
                    "class",
                    "exam",
                    "test",
                    "homework",
                    "grade",
                    "degree",
                    "bachelor",
                    "master",
                    "scholarship",
                    "tuition",
                    "library",
                    "research paper",
                    "thesis",
                    "travel",
                    "airport",
                    "flight",
                    "ticket",
                    "boarding",
                    "passport",
                    "visa",
                    "reservation",
                    "check in",
                    "check out",
                    "tour",
                    "guide",
                    "luggage",
                    "baggage",
                    "airline",
                    "law",
                    "lawyer",
                    "court",
                    "judge",
                    "contract law",
                    "legal",
                    "police",
                    "crime",
                    "fine",
                    "traffic law",
                    "government",
                    "election",
                    "minister",
                    "prime minister",
                    "parliament",
                    "senate",
                    "president",
                    "regulation",
                    "law enforcement",
                    "public service",
                    "health care",
                    "education system",
                    "infrastructure",
                    "road",
                    "bridge",
                    "construction",
                    "building",
                    "architect",
                    "contractor",
                    "worker",
                    "safety",
                    "helmet",
                    "quality control",
                    "inspection",
                    "agriculture",
                    "farm",
                    "farmer",
                    "harvest",
                    "crop",
                    "fertilizer",
                    "irrigation",
                    "livestock",
                    "market",
                    "price",
                    "export",
                    "import",
                    "business",
                    "company",
                    "startup",
                    "entrepreneur",
                    "investor",
                    "investment",
                    "profit",
                    "loss",
                    "revenue",
                    "income",
                    "expense",
                    "loan",
                    "debt",
                    "interest",
                    "exchange rate",
                    "stock market",
                    "stock",
                    "crypto",
                    "bitcoin",
                    "blockchain",
                    "token",
                    "wallet",
                    "exchange",
                    "mining",
                    "nft",
                    "digital currency",
                    "website",
                    "domain",
                    "hosting",
                    "blog",
                    "article",
                    "page",
                    "search",
                    "virus",
                    "malware",
                    "firewall",
                    "antivirus",
                    "hacker",
                    "phishing",
                    "scam",
                    "fraud",
                    "identity theft",
                    "movie",
                    "film",
                    "cinema",
                    "concert",
                    "music",
                    "song",
                    "singer",
                    "band",
                    "album",
                    "video",
                    "series",
                    "episode",
                    "season",
                    "trailer",
                    "actor",
                    "actress",
                    "drama",
                    "documentary",
                    "news",
                    "weather forecast",
                    "sports news",
                    "internet",
                    "emergency",
                    "ambulance",
                    "firefighter",
                    "accident",
                    "call the police",
                    "truck",
                    "motorcycle",
                    "motorbike",
                    "driver",
                    "driving license",
                    "gas",
                    "fuel",
                    "parking",
                    "traffic jam",
                    "repair",
                    "mechanic",
                    "tire",
                    "engine",
                    "climate",
                    "holiday",
                    "ព័ត៌មាន",
                    "សេវាកម្ម",
                    "ក្រុមហ៊ុន",
                    "ចែករំលែក",
                    "មុខងារ",
                    "artificial intelligence",
                    "machine learning",
                    "deep learning",
                    "neural network",
                    "large language model",
                    "LLM",
                    "GPT",
                    "Claude",
                    "DeepSeek",
                    "Midjourney",
                    "Stable Diffusion",
                    "prompt",
                    "prompt engineering",
                    "fine-tuning",
                    "training data",
                    "dataset",
                    "open source",
                    "API",
                    "API key",
                    "cloud computing",
                    "data center",
                    "bandwidth",
                    "latency",
                    "domain name",
                    "URL",
                    "search engine",
                    "algorithm",
                    "platform",
                    "interface",
                    "dashboard",
                    "online",
                    "offline",
                    "digital",
                    "automation",
                    "robot",
                    "drone",
                    "virtual reality",
                    "augmented reality",
                    "metaverse",
                    "smart home",
                    "IoT",
                    "VPN",
                    "encryption",
                    "two-factor authentication",
                    "TikTok",
                    "Instagram",
                    "LinkedIn",
                    "Netflix",
                    "Spotify",
                    "PayPal",
                    "Google Pay",
                    "e-commerce",
                    "e-wallet",
                    "buffering",
                    "4K",
                    "streaming",
                    "video editing",
                    "GPT-4",
                    "DALL-E",
                    "Sora",
                    "generative AI",
                    "digital marketing",
                    "content creation",
                    "social media",
                    "Korea",
                    "Japan",
                    "Thailand",
                    "Malaysia",
                    "Singapore",
                    "Taiwan",
                    "China",
                    "Vietnam",
                    "Dubai",
                    "Australia",
                    "Canada",
                    "United States",
                    "America",
                    "romance scam",
                    "investment scam",
                    "job scam",
                    "fake job",
                    "fake profile",
                    "fake account",
                    "fake news",
                    "rumor",
                    "gossip",
                    "scandal",
                    "human trafficking",
                    "pig butchering",
                    "con artist",
                    "scammer",
                    "fraudster",
                    "money laundering",
                    "murder",
                    "robbery",
                    "theft",
                    "kidnapping",
                    "drug",
                    "gang",
                    "prison",
                    "make money online",
                    "cash out",
                    "withdrawal",
                    "deposit",
                    "overtime",
                    "agent",
                    "broker",
                    "work permit",
                    "overseas worker",
                    "working abroad",
                    "boyfriend",
                    "girlfriend",
                    "marriage",
                    "wedding",
                    "divorce",
                    "family",
                    "trending",
                    "breaking news",
                    "views",
                    "subscribers",
                    "youtube channel",
                    "thumbnail",
                    "clickbait",
                    "fan page",
                    "តាមរយៈ",
                    "ទាំងស្រុង",
                    "មួយចំនួន",
                    "រក្សាទុក",
                    "លុបចោល",
                    "លុបចេញ",
                    "ធ្លាប់",
                    "ទូរសព្ទ",
                    "ធម្មតា",
                    "ប្រើ",
                    "សន្យា",
                    "បណ្ដាញ",
                    "សង្គម",
                    "បណ្ដាញសង្គម",
                    "សង្ស័យ",
                    "គួរឲ្យ",
                    "ប្រាក់ខែ",
                    "អញ្ចឹង",
                    "ការពិត",
                    "និង",
                    "សួស្ដី",
                    "សួស្តី",
                    "មតិយោបល់",
                    "សុវត្ថិភាព",
                    "អឺរ៉ុប",
                    "ចាប់ផ្ដើម",
                    "រឹតបន្តឹង",
                    "អនុវត្ត",
                    "ទំនួលខុសត្រូវ",
                    "ពិភពលោក",
                    "រីកចម្រើន",
                    "គ្រប់គ្រង",
                    "ច្បាប់",
                    "ផាកពិន័យ"],
                "boost": 10,
            }],
        },
        "audio": {"content": encoded},
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }

    resp = requests.post(
        "https://speech.googleapis.com/v1/speech:recognize",
        headers=headers,
        json=body,
        timeout=120,
    )

    if resp.status_code == 400 and "duration" in resp.text.lower():
        logger.warning("Chunk too long for sync API, using longrunning...")
        resp = requests.post(
            "https://speech.googleapis.com/v1/speech:longrunningrecognize",
            headers=headers,
            json=body,
            timeout=30,
        )
        resp.raise_for_status()
        operation = resp.json()
        operation_name = operation["name"]

        while True:
            time.sleep(2)
            status_resp = requests.get(
                f"https://speech.googleapis.com/v1/operations/{operation_name}",
                headers=headers,
                timeout=30,
            )
            status_resp.raise_for_status()
            status = status_resp.json()
            if status.get("done"):
                break

        if "error" in status:
            raise RuntimeError(f"Google STT error: {status['error']}")

        response_data = status.get("response", {})
    else:
        resp.raise_for_status()
        response_data = resp.json()

    segments: list[Segment] = []
    detected_lang = "km"
    chunk_duration = 0.0

    for entry in response_data.get("results", []):
        alternative = entry["alternatives"][0]
        if "languageCode" in entry:
            detected_lang = entry["languageCode"]

        raw_words = alternative.get("words", [])
        if raw_words:
            raw_tokens: list[tuple[str, float, float]] = []
            for w in raw_words:
                text = w.get("word", "").strip()
                if not text:
                    continue
                start = _duration_to_seconds(w["startTime"]) + time_offset
                end = _duration_to_seconds(w["endTime"]) + time_offset
                if end <= start:
                    end = start + 0.060
                raw_tokens.append((text, start, end))
                if end > chunk_duration:
                    chunk_duration = end

            merged = _merge_subword_tokens(raw_tokens)
            for text, start, end in merged:
                segments.append(Segment(start=start, end=end, text=text))
        else:
            seg_text = alternative.get("transcript", "").strip()
            if seg_text:
                segments.append(Segment(start=time_offset, end=time_offset, text=seg_text))

    return segments, detected_lang, chunk_duration


def _merge_chunk_segments(
    all_segments: list[Segment],
    segs: list[Segment],
    prev_last_end: float,
    chunk_start: float,
    is_first: bool,
) -> float:
    """Merge one chunk's STT word segments into all_segments and return
    the next chunk's overlap-dedup threshold.

    Bug this fixes: Google STT tiles word boundaries continuously, so the
    last word of a chunk can have its end inflated past the chunk's
    official boundary (chunk_start + CHUNK_DURATION) into trailing
    silence. If that inflated end became the dedup threshold, the next
    chunk would drop its first real words (start < inflated end) even
    though they lie outside the intended CHUNK_OVERLAP window — silent
    word loss at every seam on long audio. Clamping the threshold to the
    official boundary keeps dedup bounded by the intended overlap.

    That same clamp opens a narrower gap: a word starting at or after the
    official boundary but still inside the current chunk's own trailing
    CHUNK_OVERLAP window can be reported by both this chunk (whose audio
    extends past the boundary) and the next chunk (whose audio starts
    before it) with an identical (start, text) pair, since the `>=
    prev_last_end` filter no longer excludes it. Guard against that exact
    repeat directly instead of only bounding by the threshold."""
    if not is_first:
        segs = [s for s in segs if s.start >= prev_last_end]
        if segs and all_segments:
            tail = {
                (round(s.start, 3), s.text)
                for s in all_segments[-min(len(all_segments), 8) :]
            }
            segs = [s for s in segs if (round(s.start, 3), s.text) not in tail]
    all_segments.extend(segs)
    if segs:
        prev_last_end = max(
            prev_last_end,
            min(segs[-1].end, chunk_start + CHUNK_DURATION),
        )
    return prev_last_end


def transcribe(audio_path: str, progress_callback: Optional[Callable[[int, int], None]] = None) -> TranscriptionResult:
    duration = _get_duration(audio_path)

    try:
        if duration > CHUNK_DURATION:
            logger.warning(
                "Audio duration %.2fs exceeds %ds. Splitting into chunks...",
                duration, CHUNK_DURATION,
            )
            temp_chunks = _split_audio(audio_path, CHUNK_DURATION)
        else:
            temp_chunks = [(0.0, 0.0, audio_path)]

        token = _get_bearer_token()
        all_segments: list[Segment] = []
        detected_lang = "km"
        total_duration = 0.0
        total_chunks = len(temp_chunks)
        prev_last_end = 0.0

        for i, (chunk_start, actual_start, chunk_path) in enumerate(temp_chunks):
            if progress_callback:
                progress_callback(i + 1, total_chunks)
            segs, lang, chunk_dur = _transcribe_chunk(chunk_path, actual_start, token)
            prev_last_end = _merge_chunk_segments(
                all_segments, segs, prev_last_end, chunk_start, is_first=(i == 0)
            )
            if lang != "km":
                detected_lang = lang
            total_duration = max(total_duration, prev_last_end)
            logger.info("Chunk %d/%d done: %d segments", i + 1, len(temp_chunks), len(segs))

        result = TranscriptionResult(
            language=detected_lang,
            segments=all_segments,
            duration=total_duration,
        )

        logger.info(
            "Transcription complete: %d segments, language %s, duration %.2fs",
            len(all_segments), detected_lang, total_duration,
        )

        return result

    finally:
        for entry in temp_chunks:
            chunk_path = entry[2] if len(entry) == 3 else entry[1]
            if chunk_path != audio_path:
                cleanup_temp(chunk_path)
