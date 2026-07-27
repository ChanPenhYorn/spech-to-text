# -*- coding: utf-8 -*-
from app.training.rule_extractor import (
    is_valid_khmer_word,
    is_valid_replacement,
    is_valid_compound,
    auto_extract_rules,
)

def test_is_valid_khmer_word():
    # Valid Khmer words/compounds
    assert is_valid_khmer_word("សួស្តី") is True
    assert is_valid_khmer_word("អ្នក") is True
    assert is_valid_khmer_word("ទាំងអស់គ្នា") is True
    assert is_valid_khmer_word("ៗ") is True  # duplication symbol can start a segment/token

    # Invalid Khmer substrings (starting with combining marks)
    assert is_valid_khmer_word("េតុដែល") is False
    assert is_valid_khmer_word("ែន") is False
    assert is_valid_khmer_word("ឺ") is False
    assert is_valid_khmer_word("ើអ្នក") is False

    # English words are valid
    assert is_valid_khmer_word("Facebook") is True
    assert is_valid_khmer_word("123") is True


def test_is_valid_replacement():
    # Valid replacements
    assert is_valid_replacement("ហ្វេសប៊ុក", "Facebook") is True
    assert is_valid_replacement("តុក្កតា", "TikTok") is True

    # Invalid replacements (corrupted fragments or punctuation-only mappings)
    assert is_valid_replacement("អ្នក", "េតុដែល") is False
    assert is_valid_replacement("មេរៀន", "ែន") is False
    assert is_valid_replacement("ៗ", "ក្រាយកាការ") is False


def test_is_valid_compound():
    # Valid compound
    assert is_valid_compound(("ថ្មី", "ៗ", "ថ្មីៗ")) is True

    # Invalid compounds
    assert is_valid_compound(("តែ", "េតុដែល", "ើអ្នក")) is False


def test_auto_extract_rules_regression():
    # Simple correct case
    repl, comp = auto_extract_rules("សួស្ដី េតុដែល ទាំងអស់គ្នា", "សួស្តីអ្នកទាំងអស់គ្នា")
    # This should NOT extract "អ្នក" -> "េតុដែល" or similar invalid rules anymore
    assert "អ្នក" not in repl
    assert "េតុដែល" not in repl
    assert len(repl) == 0
