# -*- coding: utf-8 -*-
"""Tests for auto-learning from LLM corrections."""

import pytest

from app.services import subtitle_service
from app.training import auto_learn, rule_extractor


@pytest.fixture
def isolated_paths(tmp_path, monkeypatch):
    pairs_path = tmp_path / "pairs.jsonl"
    rules_path = tmp_path / "rules.json"
    real_rules_path = subtitle_service.RULES_PATH
    real_backup_path = subtitle_service.RULES_BACKUP_PATH
    monkeypatch.setattr(rule_extractor, "DATA_PATH", str(pairs_path))
    monkeypatch.setattr(subtitle_service, "RULES_PATH", str(rules_path))
    monkeypatch.setattr(subtitle_service, "RULES_BACKUP_PATH", str(rules_path) + ".bak")
    yield pairs_path, rules_path
    subtitle_service.RULES_PATH = real_rules_path
    subtitle_service.RULES_BACKUP_PATH = real_backup_path
    subtitle_service.reload_rules()


def test_learn_from_correction_saves_pair_and_applies_rules(isolated_paths, monkeypatch):
    pairs_path, rules_path = isolated_paths

    repl, comp = auto_learn.learn_from_correction(
        "អត្ថបទ អំពី ការប្រើប្រាស់ ឆាតជីវធី នៅ កម្ពុជា",
        "អត្ថបទ អំពី ការប្រើប្រាស់ ChatGPT នៅ កម្ពុជា",
    )

    assert repl >= 1
    assert rule_extractor.load_pairs() != []
    assert rules_path.exists()


def test_learn_from_correction_no_diffs_no_rules(isolated_paths, monkeypatch):
    pairs_path, rules_path = isolated_paths

    repl, comp = auto_learn.learn_from_correction(
        "អត្ថបទ ដូចគ្នា មិន ផ្លាស់ប្ដូរ",
        "អត្ថបទ ដូចគ្នា មិន ផ្លាស់ប្ដូរ",
    )

    assert repl == 0 and comp == 0
    assert not rules_path.exists()


def test_learn_from_correction_dedupes_pairs(isolated_paths, monkeypatch):
    pairs_path, rules_path = isolated_paths

    auto_learn.learn_from_correction(
        "ប្រើ ឆាតជីវធី",
        "ប្រើ ChatGPT",
    )
    auto_learn.learn_from_correction(
        "ប្រើ ឆាតជីវធី",
        "ប្រើ ChatGPT",
    )

    assert len(rule_extractor.load_pairs()) == 1
