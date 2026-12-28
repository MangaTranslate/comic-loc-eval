"""Vertical-CJK-aware OCR scoring (Unicode NFC CER/WER) and Three-Rule Ghost Detector."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from comic_loc_eval.docv5 import TextDirection

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(
    r"(?:[^\w\u1100-\u11FF\u3040-\u30FF\u3130-\u318F\u3400-\u9FFF\uAC00-\uD7AF"
    r"\uF900-\uFAFF\uFF65-\uFF9F\U00020000-\U000323AF]|_)+",
    re.UNICODE,
)


def normalize_ocr_text(text: str, *, strip_whitespace: bool = False, lowercase: bool = False) -> str:
    """Applies Unicode NFC normalization and canonical whitespace cleanup."""
    norm = unicodedata.normalize("NFC", text or "")
    norm = _WHITESPACE_RE.sub("" if strip_whitespace else " ", norm).strip()
    if lowercase:
        norm = norm.casefold()
    return norm


def normalize_for_cognate_check(text: str) -> str:
    """Normalizes text for cognate comparison `norm(s) == norm(t)` (e.g., 'OK!' == 'ok')."""
    nfkc = unicodedata.normalize("NFKC", text or "").casefold()
    return _PUNCT_STRIP_RE.sub("", nfkc)


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Computes exact Levenshtein edit distance between two sequences."""
    la, lb = len(seq_a), len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        seq_a, seq_b = seq_b, seq_a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = seq_a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def normalized_similarity(a: str, b: str) -> float:
    """Computes normalized edit similarity in `[0.0, 1.0]` over NFC-normalized strings."""
    na = normalize_ocr_text(a, strip_whitespace=True, lowercase=True)
    nb = normalize_ocr_text(b, strip_whitespace=True, lowercase=True)
    if not na and not nb:
        return 1.0
    max_len = max(len(na), len(nb))
    if max_len == 0:
        return 1.0
    return 1.0 - (levenshtein_distance(list(na), list(nb)) / max_len)


def is_cjk_or_kana_char(ch: str) -> bool:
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
    )


def compute_cer(
    hypothesis: str,
    reference: str,
    *,
    vertical_cjk: bool = False,
) -> float:
    """Computes Unicode NFC Character Error Rate (CER).

    When `vertical_cjk=True`, line-break whitespace differences introduced by vertical
    column wrapping are stripped before character comparison so layout reflow does not
    masquerade as OCR transcription errors.
    """
    ref = normalize_ocr_text(reference, strip_whitespace=vertical_cjk)
    hyp = normalize_ocr_text(hypothesis, strip_whitespace=vertical_cjk)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(list(hyp), list(ref)) / len(ref)


def compute_corpus_cer(
    pairs: Sequence[tuple[str, str]],
    *,
    vertical_cjk: bool = False,
) -> float:
    """Computes length-weighted corpus CER: sum(edit_dist) / sum(|ref|)."""
    total_edits = 0
    total_chars = 0
    for hyp_raw, ref_raw in pairs:
        ref = normalize_ocr_text(ref_raw, strip_whitespace=vertical_cjk)
        hyp = normalize_ocr_text(hyp_raw, strip_whitespace=vertical_cjk)
        total_edits += levenshtein_distance(list(hyp), list(ref))
        total_chars += len(ref)
    if total_chars == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / total_chars


def _tokenize_words(text: str) -> list[str]:
    norm = normalize_ocr_text(text)
    if not norm:
        return []
    tokens: list[str] = []
    buf: list[str] = []
    for ch in norm:
        if is_cjk_or_kana_char(ch):
            if buf:
                tokens.append("".join(buf))
                buf.clear()
            tokens.append(ch)
        elif ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf.clear()
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def compute_wer(hypothesis: str, reference: str) -> float:
    """Computes Word Error Rate (WER) with character-level CJK/kana tokenization."""
    ref_toks = _tokenize_words(reference)
    hyp_toks = _tokenize_words(hypothesis)
    if not ref_toks:
        return 0.0 if not hyp_toks else 1.0
    return levenshtein_distance(hyp_toks, ref_toks) / len(ref_toks)


class VerticalOcrConfigurationError(ValueError):
    """Raised when a horizontal-only OCR engine is invoked on `vertical-rl`/`vertical-lr` text."""


@runtime_checkable
class OcrAdapter(Protocol):
    """Protocol for pluggable OCR engines audited by `VerticalOcrGuard`."""

    @property
    def engine_name(self) -> str: ...

    @property
    def supports_vertical_cjk(self) -> bool: ...

    def recognize(self, image_rgb: np.ndarray, *, direction: TextDirection) -> str: ...


class VerticalOcrGuard:
    """Guards evaluation runs against the horizontal scene-OCR blind spot on vertical CJK blocks."""

    def __init__(self, adapter: OcrAdapter, *, allow_unsafe_horizontal: bool = False) -> None:
        self._adapter = adapter
        self._allow_unsafe_horizontal = allow_unsafe_horizontal

    def recognize_block(self, image_rgb: np.ndarray, *, direction: TextDirection) -> str:
        if (
            direction in ("vertical-rl", "vertical-lr")
            and not self._adapter.supports_vertical_cjk
            and not self._allow_unsafe_horizontal
        ):
            raise VerticalOcrConfigurationError(
                f"OCR adapter '{self._adapter.engine_name}' does not support vertical CJK "
                f"(direction='{direction}'). Use a vertical-capable manga OCR engine to avoid "
                "severe horizontal scene-OCR evaluation blind spots."
            )
        return self._adapter.recognize(image_rgb, direction=direction)


def _lang_base(lang_code: str) -> str:
    return (lang_code or "").strip().lower().split("-")[0].split("_")[0]


def detect_exclusive_source_scripts(
    rendered_text: str,
    *,
    source_lang: str,
    target_lang: str,
) -> list[str]:
    """Rule 1: Detects source-exclusive Unicode scripts leaked into rendered output text."""
    src = _lang_base(source_lang)
    tgt = _lang_base(target_lang)
    if not rendered_text or src == tgt:
        return []

    found: set[str] = set()
    for ch in rendered_text:
        cp = ord(ch)
        if src == "ja" and tgt != "ja":
            if 0x3040 <= cp <= 0x309F:
                found.add("hiragana")
            elif 0x30A0 <= cp <= 0x30FF or 0xFF65 <= cp <= 0xFF9F:
                found.add("katakana")
        if src == "ko" and tgt != "ko" and (
            0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F
        ):
            found.add("hangul")
        if src in ("zh", "ja") and tgt not in ("zh", "ja") and (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF
            or 0x20000 <= cp <= 0x323AF
        ):
            found.add("cjk_han")
    return sorted(found)


def compute_uncovered_stroke_residue_score(
    source_crop_rgb: np.ndarray,
    rendered_crop_rgb: np.ndarray,
    *,
    source_stroke_mask: np.ndarray,
    target_ink_mask: np.ndarray | None = None,
) -> float:
    """Rule 3 helper: measures residual source-glyph stroke similarity on uncovered mask pixels.

    Computes the fraction of uncovered source-stroke pixels whose local pixel intensity
    remains close to the original source glyph stroke rather than matching the surrounding
    background fill. Returns a score in `[0.0, 1.0]`.
    """
    src_f = np.asarray(source_crop_rgb, dtype=np.float32)
    ren_f = np.asarray(rendered_crop_rgb, dtype=np.float32)
    if src_f.shape != ren_f.shape or src_f.ndim < 2:
        raise ValueError("source_crop_rgb and rendered_crop_rgb must have identical spatial shapes")

    stroke = np.asarray(source_stroke_mask, dtype=bool)
    if target_ink_mask is not None:
        uncovered = np.logical_and(stroke, ~np.asarray(target_ink_mask, dtype=bool))
    else:
        uncovered = stroke
    if int(uncovered.sum()) == 0:
        return 0.0

    # Background pixels inside the crop outside both source strokes and target ink
    bg_mask = ~stroke
    if target_ink_mask is not None:
        bg_mask = np.logical_and(bg_mask, ~np.asarray(target_ink_mask, dtype=bool))

    if src_f.ndim == 3:
        src_luma = 0.299 * src_f[..., 0] + 0.587 * src_f[..., 1] + 0.114 * src_f[..., 2]
        ren_luma = 0.299 * ren_f[..., 0] + 0.587 * ren_f[..., 1] + 0.114 * ren_f[..., 2]
    else:
        src_luma = src_f
        ren_luma = ren_f

    bg_level = float(np.median(src_luma[bg_mask])) if int(bg_mask.sum()) > 0 else 255.0
    src_contrast = np.abs(src_luma[uncovered] - bg_level)
    valid_stroke = src_contrast >= 15.0
    if int(valid_stroke.sum()) == 0:
        return 0.0

    # For genuine source-stroke pixels, compute how much of the original stroke contrast remains.
    rem_diff_to_src = np.abs(ren_luma[uncovered][valid_stroke] - src_luma[uncovered][valid_stroke])
    rem_diff_to_bg = np.abs(ren_luma[uncovered][valid_stroke] - bg_level)
    retained = np.logical_and(
        rem_diff_to_src < 0.35 * src_contrast[valid_stroke],
        rem_diff_to_bg > 0.50 * src_contrast[valid_stroke],
    )
    return float(retained.mean())


@dataclass(frozen=True, slots=True)
class GhostDetectionResult:
    is_ghost: bool
    rule1_script_leakage: bool
    leaked_scripts: list[str]
    rule2_similarity_dominance: bool
    source_similarity: float
    target_similarity: float
    rule3_stroke_residue: bool
    stroke_residue_score: float
    cognate_exempt: bool


def evaluate_three_rule_ghost(
    *,
    source_text: str,
    target_text: str,
    rendered_ocr_text: str,
    source_lang: str,
    target_lang: str,
    similarity_threshold: float = 0.55,
    dominance_margin: float = 0.10,
    source_crop_rgb: np.ndarray | None = None,
    rendered_crop_rgb: np.ndarray | None = None,
    source_stroke_mask: np.ndarray | None = None,
    target_ink_mask: np.ndarray | None = None,
    stroke_residue_threshold: float = 0.25,
) -> GhostDetectionResult:
    """Evaluates the Three-Rule Residual Source-Text Ghost detector on a single localized block.

    - **Rule 1 (Exclusive Script Leakage):** Detects source-only Unicode script codepoints
      (e.g., Hiragana/Katakana in non-Japanese outputs, Hangul in non-Korean outputs).
    - **Rule 2 (Asymmetric Similarity Dominance):** Triggers ONLY when `norm(s) != norm(t)`
      (preventing false penalties on cognates like `"OK!"`) and rendered OCR text is strictly
      closer to source text `s` than target translation `t` above `similarity_threshold`.
    - **Rule 3 (Uncovered Source-Mask Stroke Residue):** Optionally inspects uncovered source-mask
      pixels to catch faint unerased glyph strokes missed by OCR.
    """
    norm_s = normalize_for_cognate_check(source_text)
    norm_t = normalize_for_cognate_check(target_text)
    cognate_exempt = bool(norm_s and norm_s == norm_t)

    # Rule 1: Exclusive script leakage
    leaked_scripts = detect_exclusive_source_scripts(
        rendered_ocr_text,
        source_lang=source_lang,
        target_lang=target_lang,
    )
    rule1 = len(leaked_scripts) > 0

    # Rule 2: Asymmetric similarity dominance (cognate-safe!)
    sim_src = normalized_similarity(rendered_ocr_text, source_text) if source_text.strip() else 0.0
    sim_tgt = normalized_similarity(rendered_ocr_text, target_text) if target_text.strip() else 0.0
    rule2 = False
    if (
        not cognate_exempt
        and rendered_ocr_text.strip()
        and source_text.strip()
        and sim_src >= similarity_threshold
        and (sim_src - sim_tgt) >= dominance_margin
    ):
        rule2 = True

    # Rule 3: Uncovered source-mask pixel stroke residue
    residue_score = 0.0
    rule3 = False
    if (
        source_crop_rgb is not None
        and rendered_crop_rgb is not None
        and source_stroke_mask is not None
    ):
        residue_score = compute_uncovered_stroke_residue_score(
            source_crop_rgb,
            rendered_crop_rgb,
            source_stroke_mask=source_stroke_mask,
            target_ink_mask=target_ink_mask,
        )
        rule3 = residue_score >= stroke_residue_threshold

    return GhostDetectionResult(
        is_ghost=(rule1 or rule2 or rule3),
        rule1_script_leakage=rule1,
        leaked_scripts=leaked_scripts,
        rule2_similarity_dominance=rule2,
        source_similarity=sim_src,
        target_similarity=sim_tgt,
        rule3_stroke_residue=rule3,
        stroke_residue_score=residue_score,
        cognate_exempt=cognate_exempt,
    )
