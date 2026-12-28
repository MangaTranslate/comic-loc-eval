"""100% offline directory evaluation engine (`eval-dir`) for local comic localization outputs."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from comic_loc_eval.artwork import evaluate_dual_artwork_fidelity, load_rgb_image
from comic_loc_eval.detection import evaluate_detection_page
from comic_loc_eval.docv5 import DocumentV5, validate_document_v5
from comic_loc_eval.metrics import (
    FailureCode,
    aggregate_failure_taxonomy,
    evaluate_glossary_adherence,
)
from comic_loc_eval.ocr_ghost import (
    compute_cer,
    compute_wer,
    evaluate_three_rule_ghost,
    levenshtein_distance,
    normalize_ocr_text,
)
from comic_loc_eval.runners.base import (
    BenchmarkReport,
    EvaluationBackend,
    PageEvaluationResult,
    PagePrediction,
)

_IMAGE_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")


def _find_matching_image(directory: Path | None, stem: str) -> Path | None:
    if directory is None or not directory.is_dir():
        return None
    for ext in _IMAGE_EXTS:
        candidate = directory / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _safe_float(val: float) -> float | None:
    if math.isinf(val) or math.isnan(val):
        return None
    return round(val, 6)


class LocalDirectoryBackend:
    """Offline evaluation backend reading pre-rendered Document v5 JSON & images from disk."""

    def __init__(
        self,
        pred_dir: str | Path,
        *,
        pred_images_dir: str | Path | None = None,
        pred_raw_images_dir: str | Path | None = None,
    ) -> None:
        self._pred_dir = Path(pred_dir)
        self._pred_images_dir = Path(pred_images_dir) if pred_images_dir else self._pred_dir
        self._pred_raw_images_dir = Path(pred_raw_images_dir) if pred_raw_images_dir else None

    @property
    def backend_name(self) -> str:
        return f"local_dir:{self._pred_dir.name}"

    def predict_page(
        self,
        gt_doc: DocumentV5,
        source_image_path: Path | None,
    ) -> PagePrediction:
        pred_json_path = self._pred_dir / f"{gt_doc.page_id}.json"
        comp_path = _find_matching_image(self._pred_images_dir, gt_doc.page_id)
        raw_path = _find_matching_image(self._pred_raw_images_dir, gt_doc.page_id)

        if not pred_json_path.is_file() and comp_path is None:
            return PagePrediction(
                page_id=gt_doc.page_id,
                status="missing",
                error_message=f"No prediction JSON or image found for page_id='{gt_doc.page_id}'",
            )

        pred_doc: DocumentV5 | None = None
        if pred_json_path.is_file():
            try:
                raw_payload = json.loads(pred_json_path.read_text(encoding="utf-8"))
                pred_doc = validate_document_v5(raw_payload)
            except Exception as exc:
                return PagePrediction(
                    page_id=gt_doc.page_id,
                    status="invalid_prediction",
                    error_message=f"Prediction Document v5 validation error: {exc}",
                )

        comp_rgb = load_rgb_image(comp_path) if comp_path is not None else None
        raw_rgb = load_rgb_image(raw_path) if raw_path is not None else None
        if pred_doc is None:
            return PagePrediction(
                page_id=gt_doc.page_id,
                status="missing_document",
                error_message=f"Prediction image found without Document v5 JSON for page_id='{gt_doc.page_id}'",
                pred_doc=None,
                composited_rgb=comp_rgb,
                raw_rgb=raw_rgb,
            )
        return PagePrediction(
            page_id=gt_doc.page_id,
            status="ok",
            pred_doc=pred_doc,
            composited_rgb=comp_rgb,
            raw_rgb=raw_rgb,
        )


def evaluate_page_prediction(
    gt_doc: DocumentV5,
    prediction: PagePrediction,
    *,
    source_image_path: Path | None = None,
    target_lang: str | None = None,
    iou_threshold: float = 0.5,
    delta_e_threshold: float = 2.0,
    max_cer_for_accept: float = 0.05,
    min_ssim_for_accept: float = 0.99,
) -> PageEvaluationResult:
    """Computes all offline metric families for a single `(gt_doc, prediction)` page pair."""
    work_id = gt_doc.work_id or gt_doc.page_id
    if prediction.status != "ok":
        return PageEvaluationResult(
            page_id=gt_doc.page_id,
            work_id=work_id,
            status=prediction.status,
            zero_edit_accept=False,
            primary_failure_code=FailureCode.O.value,
            error_message=prediction.error_message,
        )

    det_dict: dict[str, Any] | None = None
    ocr_dict: dict[str, Any] | None = None
    gloss_dict: dict[str, Any] | None = None
    art_dict: dict[str, Any] | None = None
    failure_code: FailureCode | None = None

    # 1. Detection, Reading Order, Protected-Region, OCR/Ghost, and Glossary Audit
    if prediction.pred_doc is not None:
        det = evaluate_detection_page(gt_doc, prediction.pred_doc, iou_threshold=iou_threshold)
        det_dict = {
            "gt_count": det.gt_count,
            "pred_count": det.pred_count,
            "true_positives": det.true_positives,
            "precision": round(det.precision, 6),
            "recall": round(det.recall, 6),
            "f1": round(det.f1, 6),
            "missed_text_rate": round(det.missed_text_rate, 6),
            "split_error_rate": round(det.split_error_rate, 6),
            "merge_error_rate": round(det.merge_error_rate, 6),
            "reading_order_pairwise_accuracy": (
                round(det.reading_order_pairwise_accuracy, 6)
                if det.reading_order_pairwise_accuracy is not None
                else None
            ),
            "reading_order_kendall_tau": (
                round(det.reading_order_kendall_tau, 6)
                if det.reading_order_kendall_tau is not None
                else None
            ),
            "protected_region_violations": det.protected_region_violations,
            "protected_region_violation_rate": round(det.protected_region_violation_rate, 6),
        }

        # Authoritative target language: explicit CLI/caller override > GT > "en" (never pred_doc)
        effective_target_lang = (
            (target_lang or "").strip() or (gt_doc.target_lang or "").strip() or "en"
        )
        target_lang_lower = effective_target_lang.lower()
        target_lang_base = target_lang_lower.split("-")[0].split("_")[0]
        cer_entries: list[tuple[str, str, bool]] = []
        wer_scores: list[float] = []
        ghost_hits = 0
        matched_sources: list[str] = []
        matched_targets: list[str] = []

        for m in det.matches:
            gb = gt_doc.blocks[m.gt_index]
            pb = prediction.pred_doc.blocks[m.pred_index]
            ref_map_norm = {k.strip().lower(): v for k, v in gb.text.references.items()}
            ref_from_map = ref_map_norm.get(target_lang_lower)
            if ref_from_map is None:
                ref_from_map = ref_map_norm.get(target_lang_base)
            ref_text = (
                ref_from_map
                if ref_from_map is not None
                else (gb.text.reference_en or gb.text.translated or gb.text.source)
            )
            pred_text = pb.text.translated if pb.text.translated is not None else pb.text.source
            is_vert = gb.direction in ("vertical-rl", "vertical-lr")
            cer_entries.append((pred_text, ref_text, is_vert))
            wer_scores.append(compute_wer(pred_text, ref_text))
            matched_sources.append(gb.text.source)
            matched_targets.append(pred_text)

            ghost = evaluate_three_rule_ghost(
                source_text=gb.text.source,
                target_text=ref_text,
                rendered_ocr_text=pred_text,
                source_lang=gt_doc.source_lang,
                target_lang=effective_target_lang,
            )
            if ghost.is_ghost:
                ghost_hits += 1

        # Compute length-weighted corpus CER honoring per-block vertical_cjk so horizontal
        # blocks never lose spaces when mixed with vertical blocks on the same page.
        total_edits = 0
        total_chars = 0
        block_cers: list[float] = []
        for h, r, is_vert in cer_entries:
            nh = normalize_ocr_text(h, strip_whitespace=is_vert)
            nr = normalize_ocr_text(r, strip_whitespace=is_vert)
            total_edits += levenshtein_distance(list(nh), list(nr))
            total_chars += len(nr)
            block_cers.append(round(compute_cer(h, r, vertical_cjk=is_vert), 6))
        corpus_cer = (
            (total_edits / total_chars)
            if total_chars > 0
            else (0.0 if total_edits == 0 else 1.0)
        )
        mean_wer = (sum(wer_scores) / len(wer_scores)) if wer_scores else 0.0
        ghost_rate = (ghost_hits / len(det.matches)) if det.matches else 0.0
        ocr_dict = {
            "matched_blocks": len(det.matches),
            "render_cer": round(corpus_cer, 6),
            "render_wer": round(mean_wer, 6),
            "ghost_count": ghost_hits,
            "ghost_rate": round(ghost_rate, 6),
            "block_cers": block_cers,
        }

        gloss = evaluate_glossary_adherence(matched_sources, matched_targets, gt_doc.glossary)
        gloss_dict = {
            "applicable_terms": gloss.applicable_terms,
            "adhered_terms": gloss.adhered_terms,
            "adherence_rate": (
                round(gloss.adherence_rate, 6) if gloss.adherence_rate is not None else None
            ),
            "missed_terms": gloss.missed_terms,
        }

        # Deterministic primary root-cause classification priority
        if det.protected_region_violations > 0:
            failure_code = FailureCode.P1
        elif det.missed_text_rate > 0.0:
            failure_code = FailureCode.D1
        elif det.false_positives > 0:
            failure_code = FailureCode.D2
        elif det.reading_order_pairwise_accuracy is not None and det.reading_order_pairwise_accuracy < 1.0:
            failure_code = FailureCode.R1
        elif ghost_hits > 0:
            failure_code = FailureCode.E1
        elif gloss.adherence_rate is not None and gloss.adherence_rate < 1.0:
            failure_code = FailureCode.T3
        elif corpus_cer > max_cer_for_accept:
            failure_code = FailureCode.T2

    # 2. Unmasked Artwork Fidelity (Dual Composited + Optional Raw)
    page_status = "ok"
    page_err: str | None = None
    if source_image_path is not None and source_image_path.is_file():
        if prediction.composited_rgb is None:
            page_status = "missing_image"
            page_err = f"Source image present for '{gt_doc.page_id}' but predicted image is missing"
            if failure_code is None:
                failure_code = FailureCode.O
        else:
            orig_rgb = load_rgb_image(source_image_path)
            dual = evaluate_dual_artwork_fidelity(
                orig_rgb,
                prediction.composited_rgb,
                doc=gt_doc,
                raw_rgb=prediction.raw_rgb,
                delta_e_threshold=delta_e_threshold,
            )
            comp = dual.composited
            art_dict = {
                "composited": {
                    "unmasked_pixel_count": comp.unmasked_pixel_count,
                    "ring_pixel_count": comp.ring_pixel_count,
                    "bit_exact_ratio": round(comp.bit_exact_ratio, 6),
                    "is_bit_exact": comp.is_bit_exact,
                    "changed_pixel_ratio": round(comp.changed_pixel_ratio, 6),
                    "mean_delta_e": round(comp.mean_delta_e, 6),
                    "max_delta_e": round(comp.max_delta_e, 6),
                    "psnr_db": _safe_float(comp.psnr_db),
                    "ssim": round(comp.ssim, 6),
                    "ring_mean_delta_e": round(comp.ring_mean_delta_e, 6),
                    "ring_lpips": comp.ring_lpips,
                },
                "raw": (
                    {
                        "unmasked_pixel_count": dual.raw.unmasked_pixel_count,
                        "ring_pixel_count": dual.raw.ring_pixel_count,
                        "bit_exact_ratio": round(dual.raw.bit_exact_ratio, 6),
                        "is_bit_exact": dual.raw.is_bit_exact,
                        "changed_pixel_ratio": round(dual.raw.changed_pixel_ratio, 6),
                        "mean_delta_e": round(dual.raw.mean_delta_e, 6),
                        "max_delta_e": round(dual.raw.max_delta_e, 6),
                        "psnr_db": _safe_float(dual.raw.psnr_db),
                        "ssim": round(dual.raw.ssim, 6),
                        "ring_mean_delta_e": round(dual.raw.ring_mean_delta_e, 6),
                        "ring_lpips": dual.raw.ring_lpips,
                    }
                    if dual.raw is not None
                    else None
                ),
            }
            if failure_code is None and comp.ssim < min_ssim_for_accept:
                failure_code = FailureCode.E2

    zero_edit_accept = (failure_code is None) and (page_status == "ok")
    return PageEvaluationResult(
        page_id=gt_doc.page_id,
        work_id=work_id,
        status=page_status,
        zero_edit_accept=zero_edit_accept,
        primary_failure_code=failure_code.value if failure_code is not None else None,
        error_message=page_err,
        detection=det_dict,
        ocr_and_ghost=ocr_dict,
        glossary=gloss_dict,
        artwork=art_dict,
    )


def evaluate_backend(
    gt_dir: str | Path,
    backend: EvaluationBackend,
    *,
    gt_images_dir: str | Path | None = None,
    target_lang: str | None = None,
    iou_threshold: float = 0.5,
    delta_e_threshold: float = 2.0,
) -> BenchmarkReport:
    """Runs any `EvaluationBackend` across all Document v5 JSON ground-truth files in `gt_dir`."""
    gt_root = Path(gt_dir)
    img_root = Path(gt_images_dir) if gt_images_dir else gt_root
    gt_files = sorted(f for f in gt_root.glob("*.json") if f.is_file())
    if not gt_files:
        raise ValueError(f"No Document v5 .json files found in '{gt_root}'")

    pages: list[PageEvaluationResult] = []
    for gt_file in gt_files:
        raw = json.loads(gt_file.read_text(encoding="utf-8"))
        gt_doc = validate_document_v5(raw)
        src_img = _find_matching_image(img_root, gt_doc.page_id) or _find_matching_image(
            img_root, gt_file.stem
        )
        pred = backend.predict_page(gt_doc, src_img)
        res = evaluate_page_prediction(
            gt_doc,
            pred,
            source_image_path=src_img,
            target_lang=target_lang,
            iou_threshold=iou_threshold,
            delta_e_threshold=delta_e_threshold,
        )
        pages.append(res)

    return summarize_benchmark_report(backend.backend_name, pages)


def _mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def summarize_benchmark_report(
    backend_name: str,
    pages: Sequence[PageEvaluationResult],
) -> BenchmarkReport:
    """Aggregates per-page results into a deterministic benchmark report."""
    tax = aggregate_failure_taxonomy([p.to_dict() for p in pages])

    recalls = [p.detection["recall"] for p in pages if p.detection is not None]
    precisions = [p.detection["precision"] for p in pages if p.detection is not None]
    missed_rates = [p.detection["missed_text_rate"] for p in pages if p.detection is not None]
    taus = [
        p.detection["reading_order_kendall_tau"]
        for p in pages
        if p.detection is not None and p.detection["reading_order_kendall_tau"] is not None
    ]
    cers = [p.ocr_and_ghost["render_cer"] for p in pages if p.ocr_and_ghost is not None]
    wers = [p.ocr_and_ghost["render_wer"] for p in pages if p.ocr_and_ghost is not None]
    ghosts = [p.ocr_and_ghost["ghost_rate"] for p in pages if p.ocr_and_ghost is not None]
    gloss_rates = [
        p.glossary["adherence_rate"]
        for p in pages
        if p.glossary is not None and p.glossary["adherence_rate"] is not None
    ]
    ssims = [p.artwork["composited"]["ssim"] for p in pages if p.artwork is not None]
    bit_exact = [p.artwork["composited"]["bit_exact_ratio"] for p in pages if p.artwork is not None]

    evaluated_count = sum(1 for p in pages if p.status == "ok")
    summary: dict[str, Any] = {
        "zero_edit_acceptance_rate": round(tax.zero_edit_acceptance_rate, 6),
        "accepted_pages": tax.accepted_pages,
        "failed_pages": tax.failed_pages,
        "taxonomy_counts": tax.counts_by_code,
        "mean_detection_precision": _mean_or_none(precisions),
        "mean_detection_recall": _mean_or_none(recalls),
        "mean_missed_text_rate": _mean_or_none(missed_rates),
        "mean_reading_order_kendall_tau": _mean_or_none(taus),
        "mean_render_cer": _mean_or_none(cers),
        "mean_render_wer": _mean_or_none(wers),
        "mean_ghost_rate": _mean_or_none(ghosts),
        "mean_glossary_adherence_rate": _mean_or_none(gloss_rates),
        "mean_unmasked_ssim": _mean_or_none(ssims),
        "mean_unmasked_bit_exact_ratio": _mean_or_none(bit_exact),
    }
    return BenchmarkReport(
        backend_name=backend_name,
        total_pages=len(pages),
        evaluated_pages=evaluated_count,
        failed_pages=len(pages) - evaluated_count,
        summary=summary,
        pages=list(pages),
    )


def evaluate_directory(
    gt_dir: str | Path,
    pred_dir: str | Path,
    *,
    gt_images_dir: str | Path | None = None,
    pred_images_dir: str | Path | None = None,
    pred_raw_images_dir: str | Path | None = None,
    target_lang: str | None = None,
    iou_threshold: float = 0.5,
    delta_e_threshold: float = 2.0,
) -> BenchmarkReport:
    """Primary 100% offline entrypoint evaluating pre-rendered local outputs against Document v5 GT."""
    backend = LocalDirectoryBackend(
        pred_dir,
        pred_images_dir=pred_images_dir,
        pred_raw_images_dir=pred_raw_images_dir,
    )
    return evaluate_backend(
        gt_dir,
        backend,
        gt_images_dir=gt_images_dir,
        target_lang=target_lang,
        iou_threshold=iou_threshold,
        delta_e_threshold=delta_e_threshold,
    )
