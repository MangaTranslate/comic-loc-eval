"""Translation adequacy (glossary adherence, optional COMET), 12-code taxonomy, and clustered bootstrap."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from comic_loc_eval.docv5 import GlossaryEntry


class FailureCode(str, Enum):
    """Mutually exclusive 12-code root-cause failure taxonomy for ComicTrans-Open."""

    D1 = "D1"  # Missed text
    D2 = "D2"  # False detection / artwork erasure
    R1 = "R1"  # Reading-order error
    T1 = "T1"  # Source OCR misread
    T2 = "T2"  # Mistranslation / hallucination
    T3 = "T3"  # Glossary / speaker inconsistency
    E1 = "E1"  # Residual source-text ghost
    E2 = "E2"  # Background / screentone corruption
    S1 = "S1"  # SFX / style mismatch
    L1 = "L1"  # Typesetting overflow / clipping / illegible font
    P1 = "P1"  # Protected-region violation
    O = "O"  # noqa: E741  # Other runtime / pipeline failure


FAILURE_DESCRIPTIONS: dict[FailureCode, str] = {
    FailureCode.D1: "Missed text",
    FailureCode.D2: "False detection / erroneous artwork erasure",
    FailureCode.R1: "Reading-order error",
    FailureCode.T1: "Source OCR misread",
    FailureCode.T2: "Mistranslation or hallucination",
    FailureCode.T3: "Glossary or speaker inconsistency",
    FailureCode.E1: "Residual source-text ghost",
    FailureCode.E2: "Background or screentone corruption",
    FailureCode.S1: "SFX or typography style mismatch",
    FailureCode.L1: "Typesetting overflow, clipping, or illegible font",
    FailureCode.P1: "Protected-region violation",
    FailureCode.O: "Other runtime or pipeline failure",
}


@dataclass(frozen=True, slots=True)
class GlossaryScore:
    applicable_terms: int
    adhered_terms: int
    adherence_rate: float | None
    missed_terms: list[str] = field(default_factory=list)


def _is_unspaced_script_char(ch: str) -> bool:
    """Returns True for unspaced East/Southeast Asian scripts where word boundaries are not whitespace."""
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x309F  # Hiragana
        or 0x30A0 <= cp <= 0x30FF  # Katakana
        or 0xFF65 <= cp <= 0xFF9F  # Half-width Katakana
        or 0x3400 <= cp <= 0x4DBF  # CJK Ext A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified
        or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
        or 0x20000 <= cp <= 0x323AF  # CJK Ext B-I
        or 0xAC00 <= cp <= 0xD7AF  # Hangul Syllables
        or 0x1100 <= cp <= 0x11FF  # Hangul Jamo
        or 0x3130 <= cp <= 0x318F  # Hangul Compatibility Jamo
        or 0x0E00 <= cp <= 0x0E7F  # Thai
        or 0x0E80 <= cp <= 0x0EFF  # Lao
        or 0x1000 <= cp <= 0x109F  # Myanmar
        or 0x1780 <= cp <= 0x17FF  # Khmer
    )


def _is_spaced_word_char(ch: str) -> bool:
    return ch.isalnum() and not _is_unspaced_script_char(ch)


def _term_matches(term: str, text: str, *, case_sensitive: bool) -> bool:
    """Matches glossary terms using spaced-script word boundaries (Latin/Greek/Cyrillic/digits).

    Supports mixed Latin+CJK manga terms (e.g., 'S級', 'AI翻訳', 'HP', 'SSR') inside unspaced
    East Asian dialogue while blocking false Latin/numeric substring hits (e.g., 'AI' in 'WAIT',
    'café' in 'cafés', 'C++' in 'C++20', 'Mr.' in 'Mr.s').
    """
    if not term or not text:
        return False
    norm_term = unicodedata.normalize("NFC", term)
    norm_text = unicodedata.normalize("NFC", text)
    lead_spaced = _is_spaced_word_char(norm_term[0])
    trail_spaced = _is_spaced_word_char(norm_term[-1]) or (
        not norm_term[-1].isalnum()
        and not _is_unspaced_script_char(norm_term[-1])
        and any(_is_spaced_word_char(ch) for ch in norm_term)
    )
    if not (lead_spaced or trail_spaced):
        if case_sensitive:
            return norm_term in norm_text
        return norm_term.casefold() in norm_text.casefold()

    flags = re.UNICODE | (0 if case_sensitive else re.IGNORECASE)
    for m in re.finditer(re.escape(norm_term), norm_text, flags=flags):
        if lead_spaced and m.start() > 0 and _is_spaced_word_char(norm_text[m.start() - 1]):
            continue
        if trail_spaced and m.end() < len(norm_text) and _is_spaced_word_char(norm_text[m.end()]):
            continue
        return True
    return False


def evaluate_glossary_adherence(
    source_texts: Sequence[str],
    translated_texts: Sequence[str],
    glossary: Sequence[GlossaryEntry],
) -> GlossaryScore:
    """Computes exact glossary consistency rate over all glossary entries appearing in source."""
    if len(source_texts) != len(translated_texts):
        raise ValueError("source_texts and translated_texts must have equal length")
    if not glossary:
        return GlossaryScore(applicable_terms=0, adhered_terms=0, adherence_rate=None)

    applicable = 0
    adhered = 0
    missed: list[str] = []

    for src, tgt in zip(source_texts, translated_texts, strict=True):
        s_raw = src or ""
        t_raw = tgt or ""
        for entry in glossary:
            src_hit = _term_matches(entry.source, s_raw, case_sensitive=entry.case_sensitive)
            if src_hit:
                applicable += 1
                tgt_hit = _term_matches(entry.target, t_raw, case_sensitive=entry.case_sensitive)
                if tgt_hit:
                    adhered += 1
                else:
                    missed.append(f"{entry.source} -> {entry.target}")

    if applicable == 0:
        return GlossaryScore(applicable_terms=0, adhered_terms=0, adherence_rate=None)
    return GlossaryScore(
        applicable_terms=applicable,
        adhered_terms=adhered,
        adherence_rate=adhered / applicable,
        missed_terms=missed,
    )


def compute_optional_comet_score(
    sources: Sequence[str],
    hypotheses: Sequence[str],
    references: Sequence[str],
    *,
    model_name: str = "Unbabel/wmt22-comet-da",
) -> float | None:
    """Computes corpus COMET score when optional `[comet]` (`unbabel-comet`) extra is installed."""
    if not sources or not (len(sources) == len(hypotheses) == len(references)):
        return None
    try:
        from comet import download_model, load_from_checkpoint  # type: ignore[import-not-found]
    except ImportError:
        return None

    model_path = download_model(model_name)
    model = load_from_checkpoint(model_path)
    data = [
        {"src": s, "mt": h, "ref": r}
        for s, h, r in zip(sources, hypotheses, references, strict=True)
    ]
    out = model.predict(data, batch_size=8, gpus=0)
    return float(out.system_score)


@dataclass(frozen=True, slots=True)
class TaxonomySummary:
    total_pages: int
    accepted_pages: int
    failed_pages: int
    zero_edit_acceptance_rate: float
    counts_by_code: dict[str, int]
    rates_by_code: dict[str, float]


def aggregate_failure_taxonomy(
    page_records: Sequence[dict[str, Any]],
) -> TaxonomySummary:
    """Aggregates 12-code root-cause taxonomy and enforces strict all-page Zero-Edit denominator.

    Pages with `status != "ok"` (timeouts, crashes, missing predictions) are explicitly counted
    in `total_pages` with `zero_edit_accept = 0` and classified under `FailureCode.O` if no more
    specific root cause is assigned.
    """
    total = len(page_records)
    counts: Counter[str] = Counter({code.value: 0 for code in FailureCode})
    accepted = 0

    for rec in page_records:
        status = str(rec.get("status", "ok")).lower()
        is_ok = status == "ok"
        ze = bool(rec.get("zero_edit_accept", False)) and is_ok
        if ze:
            accepted += 1
            continue
        raw_code = rec.get("primary_failure_code")
        if raw_code is not None:
            try:
                code = FailureCode(str(raw_code))
            except ValueError as exc:
                raise ValueError(f"Unknown taxonomy failure code: {raw_code!r}") from exc
            counts[code.value] += 1
        else:
            counts[FailureCode.O.value] += 1

    rate = (accepted / total) if total > 0 else 0.0
    rates = {code.value: (counts[code.value] / total if total > 0 else 0.0) for code in FailureCode}
    return TaxonomySummary(
        total_pages=total,
        accepted_pages=accepted,
        failed_pages=total - accepted,
        zero_edit_acceptance_rate=rate,
        counts_by_code=dict(counts),
        rates_by_code=rates,
    )


@dataclass(frozen=True, slots=True)
class PairedBootstrapResult:
    metric_name: str
    n_pages: int
    n_clusters: int
    resamples: int
    seed: int
    alpha: float
    mean_a: float
    mean_b: float
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "n_pages": self.n_pages,
            "n_clusters": self.n_clusters,
            "resamples": self.resamples,
            "seed": self.seed,
            "alpha": self.alpha,
            "mean_a": self.mean_a,
            "mean_b": self.mean_b,
            "mean_diff": self.mean_diff,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "significant": self.significant,
        }


def paired_cluster_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    cluster_ids: Sequence[str] | None = None,
    metric_name: str = "zero_edit_accept",
    resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> PairedBootstrapResult:
    """Computes work-level clustered paired bootstrap 95% CI and two-sided p-value (B - A).

    Resamples whole clusters (works/titles) with replacement so intra-work style correlation
    does not artificially narrow confidence intervals. Preserves strict all-page denominators
    by weighting each sampled cluster by its page count.
    """
    n = len(scores_a)
    if n == 0 or n != len(scores_b):
        raise ValueError("scores_a and scores_b must be non-empty sequences of equal length")
    if resamples < 100:
        raise ValueError("resamples must be >= 100")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")

    if cluster_ids is None:
        clusters_list = [f"page_{i}" for i in range(n)]
    else:
        if len(cluster_ids) != n:
            raise ValueError("cluster_ids length must match scores length")
        clusters_list = [str(c) for c in cluster_ids]

    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for sa, sb, cid in zip(scores_a, scores_b, clusters_list, strict=True):
        fa = float(sa)
        fb = float(sb)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            raise ValueError(
                "paired_cluster_bootstrap requires finite scores (got NaN or Inf); "
                "filter or cap non-finite metrics such as lossless PSNR=inf before bootstrapping"
            )
        grouped[cid].append((fa, fb))

    cluster_keys = sorted(grouped.keys())
    n_clusters = len(cluster_keys)
    if n_clusters < 2:
        raise ValueError("paired_cluster_bootstrap requires at least 2 clusters")
    cluster_diff_sums = np.array(
        [sum(b - a for a, b in grouped[k]) for k in cluster_keys],
        dtype=np.float64,
    )
    cluster_sizes = np.array([len(grouped[k]) for k in cluster_keys], dtype=np.float64)

    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    obs_a = float(np.mean(arr_a))
    obs_b = float(np.mean(arr_b))
    obs_diff = obs_b - obs_a

    rng = np.random.default_rng(seed)
    # Vectorized chunked sampling so 10,000 resamples execute in milliseconds with low peak memory.
    boot_diffs = np.empty(resamples, dtype=np.float64)
    chunk_size = 2000
    offset = 0
    while offset < resamples:
        cur = min(chunk_size, resamples - offset)
        idx = rng.integers(0, n_clusters, size=(cur, n_clusters))
        num = np.sum(cluster_diff_sums[idx], axis=1)
        den = np.sum(cluster_sizes[idx], axis=1)
        boot_diffs[offset : offset + cur] = num / den
        offset += cur

    ci_low = float(np.percentile(boot_diffs, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_diffs, 100.0 * (1.0 - alpha / 2.0)))

    # Standard paired two-sided bootstrap p-value under H0: E[B - A] = 0 via shift centering,
    # floored by the exact cluster sign-flip bound 2 / 2^n_clusters for small / zero-variance clusters.
    centered = boot_diffs - np.mean(boot_diffs)
    if abs(obs_diff) <= 1e-15:
        p_value = 1.0
    else:
        raw_p = float((np.sum(np.abs(centered) >= abs(obs_diff)) + 1.0) / (resamples + 1.0))
        sign_flip_floor = min(1.0, 2.0 / float(2**n_clusters)) if n_clusters <= 30 else 0.0
        p_value = max(raw_p, sign_flip_floor)

    significant = (p_value < alpha) and ((ci_low > 0.0) or (ci_high < 0.0))
    return PairedBootstrapResult(
        metric_name=metric_name,
        n_pages=n,
        n_clusters=n_clusters,
        resamples=resamples,
        seed=seed,
        alpha=alpha,
        mean_a=obs_a,
        mean_b=obs_b,
        mean_diff=obs_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        significant=significant,
    )
