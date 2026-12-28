"""Polygon IoU, 1:1 bipartite detection matching, split/merge, reading-order, and protected-region audit."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from comic_loc_eval.docv5 import DocumentBlock, DocumentV5, Point2D, Polygon, ProtectedRegion


def polygon_signed_area(poly: Sequence[Point2D]) -> float:
    """Computes signed area via the shoelace formula."""
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return 0.5 * acc


def polygon_area(poly: Sequence[Point2D]) -> float:
    """Computes unsigned area of a simple polygon."""
    return abs(polygon_signed_area(poly))


def _ensure_ccw(poly: Sequence[Point2D]) -> list[Point2D]:
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if polygon_signed_area(pts) < 0:
        pts.reverse()
    return pts


def is_convex_polygon(poly: Sequence[Point2D], eps: float = 1e-7) -> bool:
    """Checks whether a polygon is convex (allowing collinear consecutive edges)."""
    n = len(poly)
    if n < 3:
        return False
    sign = 0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        x2, y2 = poly[(i + 2) % n]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) > eps:
            cur = 1 if cross > 0 else -1
            if sign == 0:
                sign = cur
            elif sign != cur:
                return False
    return sign != 0


def _clip_polygon_against_edge(
    subject: list[Point2D], edge_start: Point2D, edge_end: Point2D
) -> list[Point2D]:
    """Clips `subject` polygon against the left half-plane of directed edge `edge_start -> edge_end`."""
    if not subject:
        return []
    ex = edge_end[0] - edge_start[0]
    ey = edge_end[1] - edge_start[1]

    def inside(p: Point2D) -> bool:
        return ex * (p[1] - edge_start[1]) - ey * (p[0] - edge_start[0]) >= -1e-9

    def intersect(p1: Point2D, p2: Point2D) -> Point2D:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        denom = ex * dy - ey * dx
        if abs(denom) < 1e-12:
            return p2
        t = ((edge_start[0] - p1[0]) * ey - (edge_start[1] - p1[1]) * ex) / (-denom)
        t = max(0.0, min(1.0, t))
        return (p1[0] + t * dx, p1[1] + t * dy)

    output: list[Point2D] = []
    prev = subject[-1]
    prev_in = inside(prev)
    for curr in subject:
        curr_in = inside(curr)
        if curr_in:
            if not prev_in:
                output.append(intersect(prev, curr))
            output.append(curr)
        elif prev_in:
            output.append(intersect(prev, curr))
        prev = curr
        prev_in = curr_in
    return output


def _rasterize_half_open_mask(
    poly: Sequence[Point2D],
    min_x: float,
    min_y: float,
    w: int,
    h: int,
    scale: float,
) -> np.ndarray:
    """Vectorized half-open pixel-center point-in-polygon rasterizer on a shared supersampled grid."""
    xs = min_x + (np.arange(w, dtype=np.float64) + 0.5) / scale
    ys = min_y + (np.arange(h, dtype=np.float64) + 0.5) / scale
    gx, gy = np.meshgrid(xs, ys)
    inside = np.zeros((h, w), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = float(poly[i][0]), float(poly[i][1])
        x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        cond = (y1 > gy) != (y2 > gy)
        if not np.any(cond):
            continue
        x_int = x1 + (gy[cond] - y1) * (x2 - x1) / (y2 - y1)
        inside[cond] ^= gx[cond] < x_int
    return inside


def _raster_pair_areas(
    poly_a: Sequence[Point2D],
    poly_b: Sequence[Point2D],
) -> tuple[float, float, float]:
    """Computes `(area_a, area_b, inter_area)` on an identical supersampled half-open grid.

    Guarantees `0.0 <= inter_area <= min(area_a, area_b)` even for arbitrary concave polygons.
    """
    xs = [p[0] for p in poly_a] + [p[0] for p in poly_b]
    ys = [p[1] for p in poly_a] + [p[1] for p in poly_b]
    min_x = float(math.floor(min(xs)))
    min_y = float(math.floor(min(ys)))
    max_x = float(math.ceil(max(xs)))
    max_y = float(math.ceil(max(ys)))
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)
    scale = 4.0
    if max(span_x, span_y) * scale > 512.0:
        scale = 512.0 / max(span_x, span_y)
    w = max(1, int(math.ceil(span_x * scale)))
    h = max(1, int(math.ceil(span_y * scale)))

    ma = _rasterize_half_open_mask(poly_a, min_x, min_y, w, h, scale)
    mb = _rasterize_half_open_mask(poly_b, min_x, min_y, w, h, scale)
    cell_area = 1.0 / (scale * scale)
    area_a = float(ma.sum()) * cell_area
    area_b = float(mb.sum()) * cell_area
    inter = float(np.logical_and(ma, mb).sum()) * cell_area
    return area_a, area_b, inter


def _raster_intersection_area(poly_a: Sequence[Point2D], poly_b: Sequence[Point2D]) -> float:
    """Fallback supersampled half-open raster intersection for arbitrary concave polygons."""
    _, _, inter = _raster_pair_areas(poly_a, poly_b)
    return min(inter, polygon_area(poly_a), polygon_area(poly_b))


def _bbox(poly: Sequence[Point2D]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_intersection_area(poly_a: Sequence[Point2D], poly_b: Sequence[Point2D]) -> float:
    """Computes intersection area between two 2D polygons.

    Uses exact Sutherland–Hodgman clipping when both polygons are convex, and falls
    back cleanly to supersampled half-open raster intersection for concave polygons.
    """
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0
    ax0, ay0, ax1, ay1 = _bbox(poly_a)
    bx0, by0, bx1, by1 = _bbox(poly_b)
    if ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0:
        return 0.0

    if is_convex_polygon(poly_a) and is_convex_polygon(poly_b):
        clipped = _ensure_ccw(poly_a)
        clipper = _ensure_ccw(poly_b)
        for i in range(len(clipper)):
            clipped = _clip_polygon_against_edge(
                clipped, clipper[i], clipper[(i + 1) % len(clipper)]
            )
            if len(clipped) < 3:
                return 0.0
        return polygon_area(clipped)
    return _raster_intersection_area(poly_a, poly_b)


def _polygon_pair_areas(
    poly_a: Sequence[Point2D], poly_b: Sequence[Point2D]
) -> tuple[float, float, float]:
    """Computes consistent `(area_a, area_b, inter_area)` for both convex and concave polygon pairs.

    Uses exact analytical areas + Sutherland–Hodgman clipping for convex pairs, and shared-grid
    `_raster_pair_areas` when either polygon is concave so IoU and overlap ratios stay unified.
    """
    if len(poly_a) < 3 or len(poly_b) < 3:
        return (0.0, 0.0, 0.0)
    ax0, ay0, ax1, ay1 = _bbox(poly_a)
    bx0, by0, bx1, by1 = _bbox(poly_b)
    if ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0:
        return (polygon_area(poly_a), polygon_area(poly_b), 0.0)
    if is_convex_polygon(poly_a) and is_convex_polygon(poly_b):
        area_a = polygon_area(poly_a)
        area_b = polygon_area(poly_b)
        if area_a <= 0.0 or area_b <= 0.0:
            return (area_a, area_b, 0.0)
        inter = polygon_intersection_area(poly_a, poly_b)
        return (area_a, area_b, min(inter, area_a, area_b))
    return _raster_pair_areas(poly_a, poly_b)


def polygon_iou(poly_a: Sequence[Point2D], poly_b: Sequence[Point2D]) -> float:
    """Computes Intersection-over-Union (IoU) in `[0.0, 1.0]` for two 2D polygons."""
    area_a, area_b, inter = _polygon_pair_areas(poly_a, poly_b)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return max(0.0, min(1.0, inter / union))


@dataclass(frozen=True, slots=True)
class BlockMatch:
    gt_index: int
    pred_index: int
    gt_id: str
    pred_id: str
    iou: float


@dataclass(frozen=True, slots=True)
class DetectionMetrics:
    gt_count: int
    pred_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    missed_text_rate: float
    split_error_count: int
    merge_error_count: int
    split_error_rate: float
    merge_error_rate: float
    reading_order_pairwise_accuracy: float | None
    reading_order_kendall_tau: float | None
    protected_region_violations: int
    protected_region_violation_rate: float
    matches: list[BlockMatch] = field(default_factory=list)


def compute_reading_order_metrics(
    gt_orders: Sequence[int], pred_orders: Sequence[int]
) -> tuple[float | None, float | None]:
    """Computes pairwise reading-order agreement `[0, 1]` and Kendall's tau `[-1, 1]`.

    Returns `(None, None)` when fewer than two blocks are matched or no strictly ordered
    reference pairs exist, matching `manga-ocr-bench` semantics so single-block pages do
    not artificially inflate macro reading-order averages.
    """
    n = len(gt_orders)
    if n < 2:
        return (None, None)
    concordant = 0
    discordant = 0
    comparable = 0
    for i in range(n):
        for j in range(i + 1, n):
            dg = gt_orders[i] - gt_orders[j]
            dp = pred_orders[i] - pred_orders[j]
            if dg == 0 or dp == 0:
                continue
            comparable += 1
            if dg * dp > 0:
                concordant += 1
            else:
                discordant += 1
    if comparable == 0:
        return (None, None)
    pairwise = concordant / comparable
    tau = (concordant - discordant) / comparable
    return (pairwise, tau)


def evaluate_detection_blocks(
    gt_blocks: Sequence[DocumentBlock],
    pred_blocks: Sequence[DocumentBlock],
    *,
    protected_regions: Sequence[ProtectedRegion] = (),
    iou_threshold: float = 0.5,
    overlap_split_merge_threshold: float = 0.2,
    protected_overlap_threshold: float = 0.05,
) -> DetectionMetrics:
    """Runs 1:1 maximum-weight bipartite matching and layout/protected-region audit."""
    n_gt = len(gt_blocks)
    n_pred = len(pred_blocks)

    gt_polys: list[Polygon] = [b.geometry.as_polygon_tuples() for b in gt_blocks]
    pred_polys: list[Polygon] = [b.geometry.as_polygon_tuples() for b in pred_blocks]

    iou_mat = np.zeros((n_gt, n_pred), dtype=np.float64)
    overlap_mat = np.zeros((n_gt, n_pred), dtype=np.float64)

    for i, gp in enumerate(gt_polys):
        for j, pp in enumerate(pred_polys):
            area_a, area_b, inter = _polygon_pair_areas(gp, pp)
            if area_a <= 0.0 or area_b <= 0.0:
                continue
            union = area_a + area_b - inter
            if union > 0.0:
                iou_mat[i, j] = max(0.0, min(1.0, inter / union))
            min_area = min(area_a, area_b)
            if min_area > 0.0:
                overlap_mat[i, j] = max(0.0, min(1.0, inter / min_area))

    matches: list[BlockMatch] = []
    if n_gt > 0 and n_pred > 0:
        # Maximize valid (>= iou_threshold) 1:1 match cardinality first, then sum of IoU.
        # Sub-threshold pairs receive a large finite penalty so they never displace valid matches.
        cost = np.where(iou_mat >= iou_threshold, 1.0 - iou_mat, 1e6)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind, strict=True):
            score = float(iou_mat[r, c])
            if score >= iou_threshold:
                matches.append(
                    BlockMatch(
                        gt_index=int(r),
                        pred_index=int(c),
                        gt_id=gt_blocks[int(r)].id,
                        pred_id=pred_blocks[int(c)].id,
                        iou=score,
                    )
                )

    tp = len(matches)
    fp = n_pred - tp
    fn = n_gt - tp
    precision = (tp / n_pred) if n_pred > 0 else (1.0 if n_gt == 0 else 0.0)
    recall = (tp / n_gt) if n_gt > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    missed_rate = (fn / n_gt) if n_gt > 0 else 0.0

    # Split error: a single GT block significantly overlapped by >=2 distinct predictions.
    split_count = 0
    for i in range(n_gt):
        covering_preds = [
            j for j in range(n_pred) if overlap_mat[i, j] >= overlap_split_merge_threshold
        ]
        if len(covering_preds) >= 2:
            split_count += 1

    # Merge error: a single predicted block significantly overlapping >=2 distinct GT blocks.
    merge_count = 0
    for j in range(n_pred):
        covered_gts = [
            i for i in range(n_gt) if overlap_mat[i, j] >= overlap_split_merge_threshold
        ]
        if len(covered_gts) >= 2:
            merge_count += 1

    split_rate = (split_count / n_gt) if n_gt > 0 else 0.0
    merge_rate = (merge_count / n_pred) if n_pred > 0 else 0.0

    # Reading-order agreement over matched blocks
    gt_ord = [gt_blocks[m.gt_index].reading_order for m in matches]
    pred_ord = [pred_blocks[m.pred_index].reading_order for m in matches]
    ro_pair, ro_tau = compute_reading_order_metrics(gt_ord, pred_ord)

    # Protected-region violation check: any predicted inpaint polygon intruding into protected art
    violations = 0
    if protected_regions and pred_blocks:
        prot_polys = [pr.as_polygon_tuples() for pr in protected_regions]
        prot_areas = [polygon_area(p) for p in prot_polys]
        for pr_poly, pr_area in zip(prot_polys, prot_areas, strict=True):
            if pr_area <= 0.0:
                continue
            violated = False
            for pb in pred_blocks:
                for inp_poly in pb.geometry.effective_inpaint_polygons():
                    inter = polygon_intersection_area(pr_poly, inp_poly)
                    if (inter / pr_area) >= protected_overlap_threshold:
                        violated = True
                        break
                if violated:
                    break
            if violated:
                violations += 1
    prot_rate = (violations / len(protected_regions)) if protected_regions else 0.0

    return DetectionMetrics(
        gt_count=n_gt,
        pred_count=n_pred,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        missed_text_rate=missed_rate,
        split_error_count=split_count,
        merge_error_count=merge_count,
        split_error_rate=split_rate,
        merge_error_rate=merge_rate,
        reading_order_pairwise_accuracy=ro_pair,
        reading_order_kendall_tau=ro_tau,
        protected_region_violations=violations,
        protected_region_violation_rate=prot_rate,
        matches=matches,
    )


def evaluate_detection_page(
    gt_doc: DocumentV5,
    pred_doc: DocumentV5,
    *,
    iou_threshold: float = 0.5,
) -> DetectionMetrics:
    """Evaluates detection, reading order, and protected-region compliance for a Document v5 pair."""
    return evaluate_detection_blocks(
        gt_doc.blocks,
        pred_doc.blocks,
        protected_regions=gt_doc.protected_regions,
        iou_threshold=iou_threshold,
    )
