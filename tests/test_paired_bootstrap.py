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
