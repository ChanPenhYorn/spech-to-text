import logging
import os
import re
from typing import Optional

from openai import OpenAI

from app.utils.logger import setup_logger

logger = setup_logger(__name__)

OPENCODE_ZEN_BASE_URL = "https://opencode.ai/zen/v1"
OPENCODE_ZEN_MODEL = os.getenv("OPENCODE_ZEN_MODEL", "deepseek-v4-flash-free")

QWEN_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen-plus")

CORRECTION_PROMPT = """Fix Speech-to-Text (STT) errors in this Khmer transcript (may contain English loanwords). It is a Khmer news / commentary monologue.

Fix ONLY clear STT errors:
- HALLUCINATIONS — delete inserted nonsense that repeats at sentence starts, e.g. "!ByeBye!", "អ្នកទាំងអស់គ្នាគួរតែ", "បើសិន", "ដំណឹង មួយ នេះ" (when it is not the real content), any repeated gibberish.
- MISHEARD WORDS — use the word that fits the context: "សមត្ថភាព" → "សុវត្ថិភាព" (safety), "ចេះ រំលែក បន្តិច យោបល់" → "ចែករំលែក មតិយោបល់", "ហើយហ្ន" → "អញ្ចឹង", "បន្ទឹង" → "រឹតបន្តឹង".
- SPLIT COMPOUNDS — join words that belong together: "ការ ប្រើប្រាស់" → "ការប្រើប្រាស់", "ចាប់ ផ្ដើម" → "ចាប់ផ្ដើម", "សហភាព អឺរ៉ុប" → "សហភាពអឺរ៉ុប", "ពិភព លោក" → "ពិភពលោក", "ទំនួល ខុស ត្រូវ" → "ទំនួលខុសត្រូវ".
- FRAGMENTS — merge consecutive character fragments into complete words (STT splits words into pieces when it is unsure of Khmer text): "អ ញ្ច ឹង" → "អញ្ចឹង", "ក ុំ ភ្ល េច ចែក" → "កុំភ្លេចចែក", "រំ លែក" → "រំលែក", "មត ិរប ស់" → "មតិរបស់", "ខ ង ក រ្ រ ោ យ" → "ខាងក្រោយ". Apply generally: whenever two or more short tokens spell out a real Khmer word when joined, join them.
- ENGLISH LOANWORDS — Khmer-syllable renderings of English words/acronyms/names → real English spelling, even ones not listed here (use context to judge): "ឆាត ជីវិធី ចុយ ម្នាយ" → "ChatGPT", "ឆាតជីវធី" → "ChatGPT", "ចូវ មីណាយ" → "Gemini", "anac" → "AI Act", "ឌីហ្វេក" → "DeepFake", "am"/"an" → "AI" (when it means AI), "យូអិន" → "UN", "យូអេស" → "US", "អឺយូ" → "EU". Apply this rule generally to any Khmer phonetic spelling of a known English organization, tech term, or acronym, not just the examples listed.
- SPELLING — "ឲ្យ" → "ឱ្យ".

CRITICAL: Keep every other word exactly as written. Do NOT paraphrase, reorder, or add content that was not said. Preserve the meaning and sentence structure.

FORMATTING: Separate every word with a space. Never merge two words into one unspaced string. Always keep sentence-ending punctuation (។ ! ?) attached to the preceding word, then one space.

Output ONLY the corrected text, no explanations.

Text:"""


def _correct_with_alibaba_qwen(text: str) -> Optional[str]:
    """Alibaba DashScope (international) — qwen-plus, OpenAI-compatible API.
    Key from QWEN_API_KEY env."""
    api_key = os.getenv("QWEN_API_KEY")
    if not api_key:
        logger.warning("QWEN_API_KEY not set")
        return None
    try:
        client = OpenAI(api_key=api_key, base_url=QWEN_BASE_URL)
        messages = [
            {"role": "system", "content": CORRECTION_PROMPT},
            {"role": "user", "content": text},
        ]
        resp = client.chat.completions.create(
            model=QWEN_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=4096,
            timeout=120,
        )
        corrected = resp.choices[0].message.content
        if not corrected:
            logger.warning("Alibaba Qwen returned empty content (%s)", QWEN_MODEL)
            return None
        corrected = corrected.strip()
        logger.info("Alibaba Qwen correction succeeded (%s, %d chars)", QWEN_MODEL, len(corrected))
        return corrected
    except Exception as e:
        logger.error("Alibaba Qwen correction failed: %s", e, exc_info=True)
        return None


def _correct_with_opencode_zen(text: str) -> Optional[str]:
    """OpenCode Zen (https://opencode.ai/zen) — free deepseek-v4-flash-free model,
    OpenAI-compatible API at https://opencode.ai/zen/v1."""
    api_key = os.getenv("OPENCODE_ZEN_API_KEY")
    if not api_key:
        logger.warning("OPENCODE_ZEN_API_KEY not set")
        return None
    try:
        client = OpenAI(api_key=api_key, base_url=OPENCODE_ZEN_BASE_URL)
        messages = [
            {"role": "system", "content": CORRECTION_PROMPT},
            {"role": "user", "content": text},
        ]
        resp = client.chat.completions.create(
            model=OPENCODE_ZEN_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=8192,
            timeout=60,
        )
        corrected = resp.choices[0].message.content
        if not corrected:
            reason = resp.choices[0].finish_reason
            usage = getattr(resp, "usage", None)
            logger.warning(
                "OpenCode Zen returned empty content (finish_reason=%s, usage=%s) — retrying",
                reason, usage,
            )
            resp = client.chat.completions.create(
                model=OPENCODE_ZEN_MODEL,
                messages=messages,
                temperature=0.1,
                max_tokens=8192,
                timeout=60,
            )
            corrected = resp.choices[0].message.content
        if not corrected:
            logger.error("OpenCode Zen returned empty content on retry too")
            return None
        corrected = corrected.strip()
        logger.info("OpenCode Zen correction succeeded (%s, %d chars)", OPENCODE_ZEN_MODEL, len(corrected))
        return corrected
    except Exception as e:
        logger.error("OpenCode Zen correction failed: %s", e, exc_info=True)
        return None


_CORRECTOR_CASCADE = [
    _correct_with_alibaba_qwen,
    _correct_with_opencode_zen,
]

_CHUNK_SEP_RE = re.compile(r"([។៕!?…]+)")

CHUNK_MIN_CHARS = 500
CHUNK_MAX_CHARS = 450
CHUNK_MAX_WORKERS = 4


def _split_chunks(text: str) -> list[str]:
    """Split at Khmer/ASCII sentence ends, keeping delimiters, so chunks
    rejoin losslessly and never split mid-sentence."""
    parts = _CHUNK_SEP_RE.split(text)
    chunks: list[str] = []
    cur = ""
    for part in parts:
        if len(cur) + len(part) <= CHUNK_MAX_CHARS or not cur:
            cur += part
        else:
            if cur.strip():
                chunks.append(cur)
            cur = part
    if cur.strip():
        chunks.append(cur)
    return chunks


def _correct_via_cascade(text: str) -> str:
    for fn in _CORRECTOR_CASCADE:
        logger.info("Trying corrector: %s", fn.__name__)
        corrected = fn(text)
        if corrected:
            logger.info("Corrector %s succeeded", fn.__name__)
            return corrected
    logger.info("All LLM correction methods unavailable, returning original text")
    return text


def set_corrector(fn_name: str) -> None:
    if fn_name == "zen":
        _CORRECTOR_CASCADE[:] = [_correct_with_opencode_zen]
    elif fn_name == "qwen":
        _CORRECTOR_CASCADE[:] = [_correct_with_alibaba_qwen]
    else:
        logger.warning("Unknown corrector '%s', keeping default cascade", fn_name)


def correct_text(text: str) -> str:
    if not text or len(text) < CHUNK_MIN_CHARS:
        return _correct_via_cascade(text)

    from concurrent.futures import ThreadPoolExecutor

    chunks = _split_chunks(text)
    if len(chunks) < 2:
        return _correct_via_cascade(text)

    logger.info("Chunked correction: %d chunks, %d chars", len(chunks), len(text))
    workers = min(CHUNK_MAX_WORKERS, len(chunks))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_correct_via_cascade, chunks))

    joined = "".join(results)
    if len(joined) < len(text) * 0.5:
        logger.warning(
            "Chunked correction dropped content (%d -> %d chars), retrying full text",
            len(text), len(joined),
        )
        return _correct_via_cascade(text)
    return joined


def _is_separator_only(segs: list) -> bool:
    return bool(segs) and all(
        seg.text is not None and _CHUNK_SEP_RE.fullmatch(seg.text.strip())
        for seg in segs
    )


def _split_segment_chunks(segments: list) -> list[list]:
    """Group raw STT segments into sentence-safe chunks (same boundary rule
    as _split_chunks, but keeping each segment's timestamp attached) so
    correction and SRT re-alignment can happen chunk-by-chunk instead of
    over the whole transcript at once."""
    chunks: list[list] = []
    cur: list = []
    cur_len = 0
    pending: list = []
    pending_len = 0
    for seg in segments:
        pending.append(seg)
        pending_len += len(seg.text) + 1
        if _CHUNK_SEP_RE.search(seg.text):
            if (
                cur
                and cur_len + pending_len > CHUNK_MAX_CHARS
                and not _is_separator_only(pending)
            ):
                chunks.append(cur)
                cur, cur_len = [], 0
            cur.extend(pending)
            cur_len += pending_len
            pending, pending_len = [], 0
        elif cur_len + pending_len > CHUNK_MAX_CHARS:
            if cur:
                chunks.append(cur)
            cur, cur_len = pending, pending_len
            pending, pending_len = [], 0
    if pending:
        cur.extend(pending)
    if cur:
        chunks.append(cur)
    return chunks


def correct_segments(segments: list) -> list[tuple[str, list]]:
    """Correct raw STT segments in sentence-safe chunks, returning
    (corrected_text, original_segments) pairs so SRT timing can be
    rebuilt per chunk — bounding correction/alignment drift to a single
    chunk instead of letting it desync the rest of the transcript."""
    if not segments:
        return []
    full_text = " ".join(s.text for s in segments)
    if len(full_text) < CHUNK_MIN_CHARS:
        return [(_correct_via_cascade(full_text), segments)]

    chunks = _split_segment_chunks(segments)
    if len(chunks) < 2:
        return [(_correct_via_cascade(full_text), segments)]

    from concurrent.futures import ThreadPoolExecutor

    texts = [" ".join(s.text for s in chunk) for chunk in chunks]
    logger.info("Chunked correction: %d chunks, %d chars", len(chunks), len(full_text))
    workers = min(CHUNK_MAX_WORKERS, len(chunks))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        corrected_texts = list(executor.map(_correct_via_cascade, texts))
    return list(zip(corrected_texts, chunks))
