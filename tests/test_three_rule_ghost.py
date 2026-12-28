"""Tests for vertical-CJK-aware CER/WER, VerticalOcrGuard, and Three-Rule Ghost Detector."""

from __future__ import annotations

import numpy as np
import pytest

from comic_loc_eval.docv5 import TextDirection
from comic_loc_eval.ocr_ghost import (
    VerticalOcrConfigurationError,
    VerticalOcrGuard,
    compute_cer,
    compute_corpus_cer,
    compute_wer,
    evaluate_three_rule_ghost,
)


class _DummyHorizontalOcr:
    @property
    def engine_name(self) -> str:
        return "dummy-horizontal-scene-ocr"

    @property
    def supports_vertical_cjk(self) -> bool:
        return False

    def recognize(self, image_rgb: np.ndarray, *, direction: TextDirection) -> str:
        return "garbled"


class _DummyVerticalMangaOcr:
    @property
    def engine_name(self) -> str:
        return "dummy-vertical-manga-ocr"

    @property
    def supports_vertical_cjk(self) -> bool:
        return True

    def recognize(self, image_rgb: np.ndarray, *, direction: TextDirection) -> str:
        return "忘れられた門"


def test_vertical_ocr_guard_blocks_horizontal_engine_on_vertical_blocks() -> None:
    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    guard_horiz = VerticalOcrGuard(_DummyHorizontalOcr())
    assert guard_horiz.recognize_block(crop, direction="horizontal-tb") == "garbled"
    with pytest.raises(VerticalOcrConfigurationError, match="does not support vertical CJK"):
        guard_horiz.recognize_block(crop, direction="vertical-rl")

    guard_vert = VerticalOcrGuard(_DummyVerticalMangaOcr())
    assert guard_vert.recognize_block(crop, direction="vertical-rl") == "忘れられた門"


def test_nfc_cer_and_wer_for_vertical_cjk() -> None:
    # Decomposed NFD vs NFC must yield 0.0 CER
    assert compute_cer("Cafe\u0301", "Caf\u00e9") == 0.0
    # Vertical line-wrap whitespace ignored when vertical_cjk=True
    assert compute_cer("忘れられた\n門が開く", "忘れられた門が開く", vertical_cjk=True) == 0.0
    assert compute_corpus_cer([("abc", "abc"), ("ab", "abcd")]) == pytest.approx(2 / 7)
    assert compute_wer("The gate opens", "The gate opens") == 0.0
    assert compute_wer("The door opens", "The gate opens") == pytest.approx(1 / 3)


def test_three_rule_ghost_detector_all_rules_and_cognate_exemption() -> None:
    # Rule 1: Japanese Hiragana/Katakana leaked into English translation
    r1 = evaluate_three_rule_ghost(
        source_text="忘れられた門が開く",
        target_text="The Forgotten Gate opens.",
        rendered_ocr_text="The Forgotten が開く",
        source_lang="ja-JP",
        target_lang="en-US",
    )
    assert r1.is_ghost
    assert r1.rule1_script_leakage
    assert "hiragana" in r1.leaked_scripts

    # Rule 1: Korean Hangul leaked into English
    r1_ko = evaluate_three_rule_ghost(
        source_text="마법의 탑",
        target_text="Tower of Magic",
        rendered_ocr_text="Tower 마법",
        source_lang="ko-KR",
        target_lang="en-US",
    )
    assert r1_ko.is_ghost and "hangul" in r1_ko.leaked_scripts

    # Rule 2: Asymmetric similarity dominance (same-script FR -> EN untranslated remnant)
    r2 = evaluate_three_rule_ghost(
        source_text="Bonjour mon ami",
        target_text="Hello my friend",
        rendered_ocr_text="Bonjour mon am",
        source_lang="fr-FR",
        target_lang="en-US",
    )
    assert r2.is_ghost and r2.rule2_similarity_dominance and not r2.cognate_exempt

    # Cognate exemption: "OK!" in JA -> "OK!" in EN MUST NEVER be flagged!
    cognate = evaluate_three_rule_ghost(
        source_text="OK!",
        target_text="OK!",
        rendered_ocr_text="OK!",
        source_lang="ja-JP",
        target_lang="en-US",
    )
    assert not cognate.is_ghost
    assert cognate.cognate_exempt
    assert not cognate.rule2_similarity_dominance

    # Rule 3: Uncovered source-mask stroke residue detected on faint ghost strokes
    src_crop = np.full((32, 32, 3), 250, dtype=np.uint8)
    stroke_mask = np.zeros((32, 32), dtype=bool)
    stroke_mask[6:26, 12:18] = True
    src_crop[stroke_mask] = 20  # dark original source stroke

    # Cleanly erased crop (filled with white background 250) -> 0.0 residue
    erased_crop = np.full((32, 32, 3), 250, dtype=np.uint8)
    r3_clean = evaluate_three_rule_ghost(
        source_text="ドン",
        target_text="BOOM",
        rendered_ocr_text="BOOM",
        source_lang="ja-JP",
        target_lang="en-US",
        source_crop_rgb=src_crop,
        rendered_crop_rgb=erased_crop,
        source_stroke_mask=stroke_mask,
    )
    assert not r3_clean.is_ghost and not r3_clean.rule3_stroke_residue

    # Un-erased residual stroke (dark pixels left inside uncovered source mask) -> Rule 3 triggers!
    ghost_crop = src_crop.copy()
    ghost_crop[stroke_mask] = 35
    r3_dirty = evaluate_three_rule_ghost(
        source_text="ドン",
        target_text="BOOM",
        rendered_ocr_text="BOOM",
        source_lang="ja-JP",
        target_lang="en-US",
        source_crop_rgb=src_crop,
        rendered_crop_rgb=ghost_crop,
        source_stroke_mask=stroke_mask,
    )
    assert r3_dirty.is_ghost and r3_dirty.rule3_stroke_residue
    assert r3_dirty.stroke_residue_score > 0.9


def test_rule1_halfwidth_katakana_cjk_ext_and_cognate_underscore() -> None:
    from comic_loc_eval.ocr_ghost import detect_exclusive_source_scripts, normalize_for_cognate_check

    # Half-width Katakana (U+FF76) and CJK Ext B (U+20000) / Compatibility (U+F900)
    assert "katakana" in detect_exclusive_source_scripts("boom ｶﾀｶﾅ", source_lang="ja", target_lang="en")
    assert "cjk_han" in detect_exclusive_source_scripts("test \U00020000", source_lang="zh", target_lang="en")
    assert "cjk_han" in detect_exclusive_source_scripts("test \uF900", source_lang="ja", target_lang="en")
    # Underscore stripped while Hangul Jamo preserved (NFKC maps compat Jamo to conjoining Jamo)
    assert normalize_for_cognate_check("OK_!") == "ok"
    assert normalize_for_cognate_check("\u1100\u1102") == "\u1100\u1102"
    assert normalize_for_cognate_check("\u3131") == "\u1100"
