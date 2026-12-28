"""Tests for glossary adherence, 12-code taxonomy all-page denominator, and clustered paired bootstrap."""

from __future__ import annotations

import pytest

from comic_loc_eval.docv5 import GlossaryEntry
from comic_loc_eval.metrics import (
    FailureCode,
    aggregate_failure_taxonomy,
    evaluate_glossary_adherence,
    paired_cluster_bootstrap,
)


def test_glossary_adherence_exact_and_case_insensitive() -> None:
    glossary = [
        GlossaryEntry(source="忘れられた門", target="Forgotten Gate", case_sensitive=False),
        GlossaryEntry(source="黒鉄", target="BlackIron", case_sensitive=True),
    ]
    score = evaluate_glossary_adherence(
        ["忘れられた門が開く", "黒鉄の剣"],
        ["The forgotten gate opens.", "A blackiron sword"],
        glossary,
    )
    assert score.applicable_terms == 2
    assert score.adhered_terms == 1
    assert score.adherence_rate == pytest.approx(0.5)
    assert len(score.missed_terms) == 1


def test_taxonomy_enforces_strict_all_page_denominator() -> None:
    records = [
        {"page_id": "p1", "status": "ok", "zero_edit_accept": True},
        {"page_id": "p2", "status": "ok", "zero_edit_accept": False, "primary_failure_code": "E1"},
        # Timeout MUST count as 0 in denominator (never dropped!) and map to FailureCode.O
        {"page_id": "p3", "status": "timeout", "zero_edit_accept": True},
        {"page_id": "p4", "status": "missing", "zero_edit_accept": False},
    ]
    tax = aggregate_failure_taxonomy(records)
    assert tax.total_pages == 4
    assert tax.accepted_pages == 1
    assert tax.failed_pages == 3
    assert tax.zero_edit_acceptance_rate == pytest.approx(0.25)
    assert tax.counts_by_code[FailureCode.E1.value] == 1
    assert tax.counts_by_code[FailureCode.O.value] == 2


def test_work_clustered_paired_bootstrap_deterministic_and_significant() -> None:
    # 10 works x 3 pages = 30 pages; System B clearly beats System A
    works = [f"work_{i}" for i in range(10) for _ in range(3)]
    scores_a = [0.0, 0.0, 1.0] * 10
    scores_b = [1.0, 1.0, 1.0] * 10

    r1 = paired_cluster_bootstrap(
        scores_a,
        scores_b,
        cluster_ids=works,
        resamples=2000,
        seed=42,
    )
    r2 = paired_cluster_bootstrap(
        scores_a,
        scores_b,
        cluster_ids=works,
        resamples=2000,
        seed=42,
    )
    assert r1 == r2  # 100% deterministic under fixed seed
    assert r1.n_pages == 30
    assert r1.n_clusters == 10
    assert r1.mean_diff == pytest.approx(2.0 / 3.0)
    assert r1.ci_low > 0.0
    assert r1.significant

    # Identical systems -> p_value == 1.0 and not significant
    same = paired_cluster_bootstrap(scores_b, scores_b, cluster_ids=works, resamples=500, seed=7)
    assert same.mean_diff == 0.0
    assert same.p_value == 1.0
    assert not same.significant


def test_bootstrap_single_cluster_rejected_and_glossary_word_boundary() -> None:
    # Single cluster must raise ValueError instead of fabricating p=0.000999
    with pytest.raises(ValueError, match="at least 2 clusters"):
        paired_cluster_bootstrap([0.0, 0.0], [1.0, 1.0], cluster_ids=["w1", "w1"], resamples=200)

    # Small cluster count (n=3) constant diff must obey sign-flip floor 2/2^3 = 0.25 -> not significant
    small = paired_cluster_bootstrap(
        [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], cluster_ids=["w1", "w2", "w3"], resamples=500, seed=42
    )
    assert small.p_value >= 0.25
    assert not small.significant

    # ASCII glossary term "AI" must NOT falsely match inside "WAIT"
    g = [GlossaryEntry(source="人工知能", target="AI", case_sensitive=False)]
    res_miss = evaluate_glossary_adherence(["人工知能が動く"], ["WAIT for it!"], g)
    assert res_miss.applicable_terms == 1
    assert res_miss.adhered_terms == 0
    res_hit = evaluate_glossary_adherence(["人工知能が動く"], ["The AI awakens!"], g)
    assert res_hit.adhered_terms == 1

    # Mismatched sequence lengths must raise ValueError
    with pytest.raises(ValueError, match="equal length"):
        evaluate_glossary_adherence(["a", "b"], ["c"], g)


def test_bootstrap_rejects_non_finite_and_unicode_glossary_boundaries() -> None:
    # Lossless PSNR=inf or NaN must raise ValueError instead of fabricating p_value
    with pytest.raises(ValueError, match="finite"):
        paired_cluster_bootstrap(
            [float("inf"), 1.0, 1.0], [0.5, 0.5, 0.5], cluster_ids=["w1", "w2", "w3"], resamples=200
        )
    with pytest.raises(ValueError, match="finite"):
        paired_cluster_bootstrap(
            [1.0, float("nan"), 1.0], [0.5, 0.5, 0.5], cluster_ids=["w1", "w2", "w3"], resamples=200
        )

    # Accented Latin word boundaries (café/cafés/decafé, René/Renée, Über/Übermensch, naïve/naïvely)
    cases = [
        ("カフェ", "café", "We met at the café!", True),
        ("カフェ", "café", "We visited two cafés yesterday.", False),
        ("カフェ", "café", "Order a decafé latte.", False),
        ("ルネ", "René", "Hello, René!", True),
        ("ルネ", "René", "Hello, Renée!", False),
        ("超", "Über", "That is über cool.", True),
        ("超", "Über", "The Übermensch rises.", False),
        ("素朴", "naïve", "Don't be naïve.", True),
        ("素朴", "naïve", "He spoke naïvely.", False),
        # Accented Latin NFD vs NFC normalization
        ("カフェ", "cafe\u0301", "We met at the café!", True),
        # Punctuation-terminated spaced terms (C++ vs C++20, Mr. vs Mr.s)
        ("C++", "C++", "Written in C++ today.", True),
        ("C++", "C++", "Upgrading to C++20 now.", False),
        ("氏", "Mr.", "Hello, Mr. Smith.", True),
        ("氏", "Mr.", "Hello, Mr.s Smith.", False),
        # Mixed Latin+CJK manga terms inside unspaced Japanese/Chinese/Korean dialogue
        ("S-Rank", "S級", "俺はS級ハンターだ！", True),
        ("S-Rank", "S級", "彼はXS級ではない", False),
        ("AI Translation", "AI翻訳", "最新のAI翻訳ツールを使う", True),
        ("HP", "HP", "残りのHPが低い！", True),
        ("HP", "HP", "PHPで書かれたコード", False),
        ("SSR", "SSR", "伝説のSSRが出た！", True),
        # Greek & Cyrillic word boundaries
        ("alpha", "α", "Use α here.", True),
        ("alpha", "α", "Use αβ here.", False),
        ("peace", "мир", "Наш мир велик.", True),
        ("peace", "мир", "Это мирный день.", False),
        # Unspaced East Asian scripts keep substring matching
        ("Gate", "忘れられた門", "ついに忘れられた門が開いた！", True),
        ("Gate", "마법탑", "저기가 마법탑이다!", True),
    ]
    for src, tgt, sentence, expected in cases:
        score = evaluate_glossary_adherence(
            [src], [sentence], [GlossaryEntry(source=src, target=tgt, case_sensitive=False)]
        )
        assert score.applicable_terms == 1
        assert (score.adhered_terms == 1) is expected, f"Failed on {tgt!r} in {sentence!r}"
