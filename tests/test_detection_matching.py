"""Tests for polygon IoU, 1:1 bipartite matching, split/merge errors, reading order, and protected regions."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from comic_loc_eval.detection import (
    compute_reading_order_metrics,
    evaluate_detection_page,
    polygon_area,
    polygon_intersection_area,
    polygon_iou,
)
from comic_loc_eval.docv5 import validate_document_v5


def test_polygon_iou_exact_convex_and_concave_fallback() -> None:
    sq_a = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    sq_b = [(5.0, 0.0), (15.0, 0.0), (15.0, 10.0), (5.0, 10.0)]
    assert polygon_area(sq_a) == pytest.approx(100.0)
    assert polygon_intersection_area(sq_a, sq_b) == pytest.approx(50.0)
    assert polygon_iou(sq_a, sq_b) == pytest.approx(50.0 / 150.0)

    # Disjoint polygons
    sq_c = [(50.0, 50.0), (60.0, 50.0), (60.0, 60.0), (50.0, 60.0)]
    assert polygon_iou(sq_a, sq_c) == 0.0

    # Concave L-shape raster fallback
    l_shape = [(0.0, 0.0), (40.0, 0.0), (40.0, 10.0), (10.0, 10.0), (10.0, 40.0), (0.0, 40.0)]
    assert polygon_iou(l_shape, l_shape) == pytest.approx(1.0, abs=0.05)


def test_perfect_detection_and_reading_order(sample_docv5_dict: dict[str, Any]) -> None:
    gt = validate_document_v5(sample_docv5_dict)
    pred = validate_document_v5(copy.deepcopy(sample_docv5_dict))
    m = evaluate_detection_page(gt, pred)
    assert m.true_positives == 2
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.missed_text_rate == 0.0
    assert m.split_error_count == 0
    assert m.merge_error_count == 0
    assert m.reading_order_pairwise_accuracy == 1.0
    assert m.reading_order_kendall_tau == 1.0
    assert m.protected_region_violations == 0


def test_split_merge_reading_order_inversion_and_protected_violation(
    sample_docv5_dict: dict[str, Any],
) -> None:
    gt = validate_document_v5(sample_docv5_dict)
    pred_dict = copy.deepcopy(sample_docv5_dict)
    # Invert reading order on blk_001 and blk_002
    pred_dict["blocks"][0]["reading_order"] = 1
    pred_dict["blocks"][1]["reading_order"] = 0
    # Split blk_001 into two overlapping boxes + intrude into protected_regions [100..150, 100..150]
    pred_dict["blocks"][0]["geometry"]["polygon"] = [[20, 20], [50, 20], [50, 70], [20, 70]]
    pred_dict["blocks"].append(
        {
            "id": "blk_split_half",
            "reading_order": 2,
            "kind": "speech_bubble",
            "direction": "vertical-rl",
            "geometry": {
                "polygon": [[50, 20], [80, 20], [80, 70], [50, 70]],
                "inpaint_polygons": [[[105, 105], [145, 105], [145, 145], [105, 145]]],
            },
            "text": {"source": "半分", "translated": "half"},
        }
    )
    pred_dict["layer_order"].append("blk_split_half")
    pred = validate_document_v5(pred_dict)

    m = evaluate_detection_page(gt, pred)
    assert m.split_error_count == 1
    assert m.protected_region_violations == 1
    assert m.protected_region_violation_rate == 1.0

    # Direct reading-order inversion check
    pair_acc, tau = compute_reading_order_metrics([0, 1, 2], [2, 1, 0])
    assert pair_acc == 0.0
    assert tau == -1.0


def test_hungarian_maximizes_valid_match_cardinality_before_raw_iou() -> None:
    """Strict counterexample where raw IoU sum (1.33) > valid 2-match sum (1.05), yet 2 valid matches exist."""
    from comic_loc_eval.detection import evaluate_detection_blocks
    from comic_loc_eval.docv5 import BlockGeometry, DocumentBlock

    def _rect(bid: str, x1: float, y1: float) -> DocumentBlock:
        return DocumentBlock(
            id=bid,
            geometry=BlockGeometry(polygon=[[0, 0], [x1, 0], [x1, y1], [0, y1]]),
        )

    # gt0=[0..100, 0..100], pred0=[0..98, 0..100] -> IoU=0.98
    # pred1=[0..100, 0..52] -> IoU(gt0, pred1)=0.52
    # gt1=[0..52, 0..100]   -> IoU(gt1, pred0)=0.5306, IoU(gt1, pred1)=0.3514 (<0.50)
    # Ungated raw-IoU sum picks (0.98 + 0.3514 = 1.3314) -> ONLY 1 valid match!
    # Threshold-gated matching picks (0.52 + 0.5306 = 1.0506) -> 2 valid matches!
    gt_blocks = [_rect("gt0", 100, 100), _rect("gt1", 52, 100)]
    pred_blocks = [_rect("pred0", 98, 100), _rect("pred1", 100, 52)]
    m = evaluate_detection_blocks(gt_blocks, pred_blocks, iou_threshold=0.5)
    assert m.true_positives == 2
    assert m.recall == 1.0
    assert m.precision == 1.0


def test_reading_order_returns_none_when_fewer_than_two_comparable_pairs() -> None:
    """Single-block pages and all-tied orders return (None, None) rather than inflating averages."""
    assert compute_reading_order_metrics([], []) == (None, None)
    assert compute_reading_order_metrics([0], [0]) == (None, None)
    assert compute_reading_order_metrics([1, 1], [0, 1]) == (None, None)
    # Tied predictions against distinct GT orders are skipped (aligned with manga-ocr-bench)
    assert compute_reading_order_metrics([0, 1], [0, 0]) == (None, None)
    assert compute_reading_order_metrics([0, 1, 2], [0, 0, 1]) == (1.0, 1.0)


def test_concave_pentagon_vs_square_iou_is_exact_075() -> None:
    """Supersampled half-open grid prevents +28% PIL rounding error on concave polygons."""
    from comic_loc_eval.detection import evaluate_detection_blocks
    from comic_loc_eval.docv5 import BlockGeometry, DocumentBlock

    concave = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (5.0, 5.0), (0.0, 10.0)]
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert polygon_area(concave) == pytest.approx(75.0)
    assert polygon_intersection_area(concave, square) == pytest.approx(75.0, abs=1.0)
    assert polygon_iou(concave, square) == pytest.approx(0.75, abs=0.02)

    # Skinny 1.2px x 600px concave L-shape: evaluate_detection_blocks and polygon_iou must agree 1:1
    skinny_l = [
        (0.0, 0.0),
        (1.2, 0.0),
        (1.2, 598.8),
        (20.0, 598.8),
        (20.0, 600.0),
        (0.0, 600.0),
    ]
    direct_iou = polygon_iou(skinny_l, skinny_l)
    assert direct_iou == pytest.approx(1.0)
    blk = DocumentBlock(id="b_l", geometry=BlockGeometry(polygon=[[x, y] for x, y in skinny_l]))
    det = evaluate_detection_blocks([blk], [blk], iou_threshold=0.5)
    assert det.true_positives == 1
    assert det.matches[0].iou == pytest.approx(direct_iou)
