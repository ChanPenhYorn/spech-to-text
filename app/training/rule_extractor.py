import json
import os
import re
from difflib import SequenceMatcher

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "pairs.jsonl")
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

# A single-word replacement value should not exceed this multiple of the key length
MAX_REPLACEMENT_RATIO = 2.5
# Max chars for a replacement value
MAX_REPLACEMENT_LENGTH = 15
# A compound merge value should not exceed this multiple of the combined input length
MAX_COMPOUND_RATIO = 1.5
# Single characters or pure digits with no Khmer are likely false positives
KHMER_CHAR_RANGE = r"[ក-៿᧠-᧿]"


def _is_khmer_dominant(s: str) -> bool:
    """Check if string has substantial Khmer content."""
    khmer_count = len(re.findall(KHMER_CHAR_RANGE, s))
    return khmer_count >= 2


def add_pair(stt_text: str, correct_text: str) -> bool:
    """Add a training pair, deduplicating against existing entries. Returns True if added."""
    existing = load_pairs()
    stt_norm = stt_text.strip()
    corr_norm = correct_text.strip()
    for p in existing:
        if p["input"].strip() == stt_norm and p["output"].strip() == corr_norm:
            return False
    with open(DATA_PATH, "a") as f:
        f.write(json.dumps({"input": stt_text, "output": correct_text}, ensure_ascii=False) + "\n")
    return True


def load_pairs() -> list[dict[str, str]]:
    if not os.path.exists(DATA_PATH):
        return []
    with open(DATA_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm(s: str) -> str:
    return re.sub(r'\s+', '', s)


def _extract_diffs(input_stripped: str, output_stripped: str) -> list[tuple[int, int, int, int]]:
    matcher = SequenceMatcher(None, input_stripped, output_stripped)
    return [op for op in matcher.get_opcodes() if op[0] == 'replace']


def is_valid_khmer_word(s: str) -> bool:
    """Check if the string can be a valid Khmer word/phrase start.
    It must not start with a Khmer combining character (dependent vowel, coeng, diacritic)."""
    first_khmer = None
    for c in s:
        if 'ក' <= c <= '៿':
            first_khmer = c
            break
    if first_khmer is not None:
        # Combining dependent marks range U+17B4 through U+17D3
        if '឴' <= first_khmer <= '៓':
            return False
    return True


def is_valid_replacement(key: str, value: str) -> bool:
    """Filter out obviously wrong single-word replacements."""
    key_stripped = key.strip()
    value_stripped = value.strip()

    if not key_stripped or not value_stripped:
        return False
    if not is_valid_khmer_word(key_stripped) or not is_valid_khmer_word(value_stripped):
        return False

    khmer_stopwords = {"នេះ", "នោះ", "ដែល", "តែ", "និង", "ក្នុង", "ជា", "មាន", "បាន", "ពី", "ទៅ", "មក", "អ្នក", "ក៏", "គឺ", "ថា", "របស់", "ឱ្យ", "ឲ្យ", "តើ", "ទេ", "ឬ", "ហើយ"}
    if key_stripped in khmer_stopwords:
        return False

    khmer_punc = {'។', '៕', '៖', 'ៗ', '៘', '៙', '៚'}
    if any(c in khmer_punc for c in key_stripped) and not any(c in khmer_punc for c in value_stripped):
        return False

    if len(value_stripped) <= 1 and key_stripped != value_stripped and len(key_stripped) > 1:
        return False
    if len(value_stripped) > MAX_REPLACEMENT_LENGTH:
        return False
    if len(value_stripped) > len(key_stripped) * MAX_REPLACEMENT_RATIO:
        return False
    # Pure ASCII digits mapping to non-digit text is often wrong
    if key_stripped.isdigit() and value_stripped.isascii() and not value_stripped.isdigit():
        return False
    # Single character English with no Khmer context is unreliable
    if len(key_stripped) <= 1 and key_stripped.isascii() and not _is_khmer_dominant(value_stripped):
        return False
    return True


def is_valid_compound(words: tuple[str, str, str]) -> bool:
    """Filter out obviously wrong compound merges."""
    w1, w2, merged = words
    if not is_valid_khmer_word(w1) or not is_valid_khmer_word(w2) or not is_valid_khmer_word(merged):
        return False
    combined_len = len(w1) + len(w2)
    if len(merged) > combined_len * MAX_COMPOUND_RATIO:
        return False
    if len(merged) > MAX_REPLACEMENT_LENGTH * 2:
        return False
    # The merged value should contain both input words or be a close variant
    return True


def auto_extract_rules(stt_text: str, correct_text: str) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
    raw = _norm(stt_text)
    corr = _norm(correct_text)
    word_replacements = {}
    compounds = []

    diffs = _extract_diffs(raw, corr)
    for op, i1, i2, j1, j2 in diffs:
        bad_seq = raw[i1:i2]
        good_seq = corr[j1:j2]
        if not bad_seq or not good_seq:
            continue
        if len(bad_seq) > 10 or len(good_seq) > 10:
            continue
        if bad_seq not in stt_text or good_seq not in corr:
            continue

        # Match bad_seq to STT words
        stt_words = stt_text.split()
        for w in stt_words:
            if w == bad_seq and w != good_seq:
                if is_valid_replacement(w, good_seq):
                    word_replacements[w] = good_seq

        # Check if bad_seq spans multiple words
        if bad_seq:
            span = []
            remaining = bad_seq
            for w in stt_words:
                if w in remaining:
                    span.append(w)
                    remaining = remaining.replace(w, '', 1)
                elif remaining.startswith(w[:2]):
                    span.append(w)
                    remaining = remaining[len(w):]
                if not remaining:
                    break
            if len(span) >= 2 and ''.join(span) == bad_seq:
                for i in range(len(span) - 1):
                    candidate = (span[i], span[i + 1], good_seq)
                    if is_valid_compound(candidate):
                        compounds.append(candidate)

    return word_replacements, compounds


def show_stats() -> None:
    pairs = load_pairs()
    if not pairs:
        print("No training data yet.")
        return
    print(f"Collected {len(pairs)} pairs")
    all_replacements = {}
    all_compounds = set()
    for p in pairs:
        repl, comp = auto_extract_rules(p["input"], p["output"])
        all_replacements.update(repl)
        all_compounds.update(comp)
    print(f"Auto-extracted {len(all_replacements)} word replacements:")
    for k, v in sorted(all_replacements.items()):
        print(f'  "{k}" → "{v}"')
    print(f"Auto-extracted {len(all_compounds)} compounds:")
    for a, b, c in sorted(all_compounds):
        print(f'  "{a}" + "{b}" → "{c}"')
