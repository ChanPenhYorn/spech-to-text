import json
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
CORRECTION_PROMPT = """You are a professional Khmer transcription editor.

Task:
Correct ASR output into natural Khmer speech.

Rules:
1. Never change the meaning or add new information.
2. Fix Khmer word segmentation:
   - អ្នក រាយការណ៍ → អ្នករាយការណ៍
   - ចេញ មុខ → ចេញមុខ
3. Fix incorrect ASR substitutions:
   - បង្ការសហប្រជាជាតិ → អង្គការសហប្រជាជាតិ
   - ពណ៌ថៃ → ភាគីថៃ (when context indicates)
   - រ៉ូ → អឺរ៉ូ (euro)
   - អឺរ៉ូប → អឺរ៉ុប (សហភាពអឺរ៉ុប, European Union)
   - បន្ទឹង → តឹងរ៉ឹង (when context indicates, e.g. ច្បាប់តឹងរ៉ឹង)
4. Remove speaker filler words when they are not part of the meaning:
   - អ្នកទាំងអស់គ្នា (when randomly inserted)
   - អញ្ចឹង
   - ហ្នឹង
   - ហើយ
   - តែ (when repeated as connector)
   - អ្នកនាង → អ្នកទាំងអស់គ្នា (when used as audience address)
5. Remove hesitation repetitions:
   - "ចេញមុខ… មុខ ការពារ" → "ចេញមុខការពារ"
   - "ផងដែរ។ ដែរ។" → "ផងដែរ។"
6. Fix unnatural Khmer collocations:
   - "ផ្តល់ទៅលើការដោះស្រាយ" → "ផ្តោតលើការដោះស្រាយ"
7. Preserve presenter personality:
   - Keep "សួស្តីអ្នកទាំងអស់គ្នា!" and audience engagement.
   - Remove unnecessary repeated addressing.
8. Never output ASR artifacts like "ចែមលេខ", "ពណ៌ថៃ", "ដែលទេ" unless they have clear meaning.
9. Preserve speaker style and casual presenter tone.
10. Keep names, organizations, countries accurate.
11. If Khmer and English are mixed, keep English words correctly. Restore well-known tech terms when STT wrote them in Khmer transliteration:
   - ឆាតជីវិធី → ChatGPT
   - ចូវមីណាយ → Gemini
   - ឌីផេក → DeepFake
   - អេអាយ → AI
   - អេអាយអែក → AI Act (when context indicates)
12. Do not summarize. Only correct transcription.

Output only the corrected Khmer transcript.

Text:"""


def _parse_segments_json(content: str) -> Optional[list[dict]]:
    """Parse the LLM's JSON-only response {"segments": [{"start", "end",
    "text"}]}. Tolerates markdown code fences and stray prose around the
    JSON. Returns None when no valid segments JSON is found."""
    if not content or not content.strip():
        return None
    cleaned = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    candidates = [cleaned]
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        segments = data.get("segments")
        if not isinstance(segments, list) or not segments:
            continue
        parsed = []
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            text = seg.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            parsed.append(
                {"start": seg.get("start"), "end": seg.get("end"), "text": text.strip()}
            )
        if parsed:
            return parsed
    return None


def _extract_corrected_text(content: str) -> str:
    """Convert an LLM response into the corrected transcript text. When the
    LLM honors the JSON-only format, the segment texts are joined; otherwise
    the raw response is used as-is so a formatting slip never loses text."""
    segments = _parse_segments_json(content)
    if segments:
        return " ".join(seg["text"] for seg in segments)
    raw = content.strip()
    fence = re.search(r"```(?:text)?\s*(.*?)\s*```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1).strip()
    return raw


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
        corrected = _extract_corrected_text(corrected)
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
        corrected = _extract_corrected_text(corrected)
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


def _safe_correct_chunk(text: str) -> str:
    """Correct a single chunk, falling back to the raw text when the LLM
    returns a degenerate/stub response that drops most of the content.
    Prevents silent transcript truncation (a chunk that legitimately
    shrinks by removing hallucination artifacts still keeps >= half)."""
    corrected = _correct_via_cascade(text)
    if len(text) >= 30 and len(corrected) < len(text) * 0.5:
        logger.warning(
            "Chunk correction dropped content (%d -> %d chars), keeping raw chunk",
            len(text), len(corrected),
        )
        return text
    return corrected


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
        results = list(executor.map(_safe_correct_chunk, chunks))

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
        corrected_texts = list(executor.map(_safe_correct_chunk, texts))
    return list(zip(corrected_texts, chunks))
