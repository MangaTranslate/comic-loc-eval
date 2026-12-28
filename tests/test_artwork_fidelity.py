"""Tests for dual raw-vs-composited unmasked artwork fidelity and lossless bit-exact integrity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from comic_loc_eval.artwork import (
    build_text_and_ring_masks,
    compute_cielab_delta_e,
    evaluate_artwork_fidelity,
    evaluate_dual_artwork_fidelity,
)
from comic_loc_eval.docv5 import validate_document_v5


def test_bit_exact_lossless_compositing_yields_zero_unmasked_delta(
    sample_docv5_dict: dict[str, Any],
    synthetic_plate_rgb: np.ndarray,
) -> None:
    doc = validate_document_v5(sample_docv5_dict)
    # Modify pixels ONLY strictly inside blk_001's inpaint polygon ([22..78, 22..68])
    composited = synthetic_plate_rgb.copy()
    composited[24:66, 24:76] = np.array([255, 255, 255], dtype=np.uint8)
    composited[35:45, 30:70] = np.array([15, 15, 15], dtype=np.uint8)

    # Simulate raw diffusion output with subtle background drift outside masks
    raw_drift = composited.copy()
    raw_drift[110:150, 110:150] = np.clip(
        raw_drift[110:150, 110:150].astype(np.int32) - 45, 0, 255
    ).astype(np.uint8)

    dual = evaluate_dual_artwork_fidelity(
        synthetic_plate_rgb,
        composited,
        doc=doc,
        raw_rgb=raw_drift,
        lpips_scorer=lambda a, b: float(np.mean(np.abs(a.astype(float) - b.astype(float))) / 255.0),
    )

    assert dual.composited.is_bit_exact
    assert dual.composited.bit_exact_ratio == 1.0
    assert dual.composited.changed_pixel_ratio == 0.0
    assert dual.composited.max_delta_e == pytest.approx(0.0, abs=1e-6)
    assert dual.composited.ssim == pytest.approx(1.0, abs=1e-6)
    assert dual.composited.ring_lpips == pytest.approx(0.0, abs=1e-6)

    # Raw output MUST catch the background drift!
    assert dual.raw is not None
    assert not dual.raw.is_bit_exact
    assert dual.raw.changed_pixel_ratio > 0.05
    assert dual.raw.max_delta_e > 10.0
    assert dual.raw.ssim < 0.99


def test_ring_halo_artifact_detected_in_ring_metrics(
    sample_docv5_dict: dict[str, Any],
    synthetic_plate_rgb: np.ndarray,
) -> None:
    doc = validate_document_v5(sample_docv5_dict)
    text_mask, ring_mask = build_text_and_ring_masks(doc, mask_dilation_px=2, ring_width_px=8)
    assert text_mask.any() and ring_mask.any()

    halo = synthetic_plate_rgb.copy()
    halo[ring_mask] = np.array([255, 0, 0], dtype=np.uint8)

    res = evaluate_artwork_fidelity(
        synthetic_plate_rgb,
        halo,
        text_mask=text_mask,
        ring_mask=ring_mask,
    )
    assert not res.is_bit_exact
    assert res.ring_mean_delta_e > 30.0
    assert res.psnr_db < 30.0
    assert compute_cielab_delta_e(synthetic_plate_rgb, synthetic_plate_rgb).max() == 0.0


def test_artwork_edge_cases_and_shape_guards(synthetic_plate_rgb: np.ndarray) -> None:
    full_mask = np.ones(synthetic_plate_rgb.shape[:2], dtype=bool)
    res_full = evaluate_artwork_fidelity(
        synthetic_plate_rgb,
        synthetic_plate_rgb,
        text_mask=full_mask,
        lpips_scorer=lambda a, b: 0.0,
    )
    assert res_full.unmasked_pixel_count == 0
    assert res_full.is_bit_exact
    assert res_full.ring_lpips == 0.0

    empty_mask = np.zeros(synthetic_plate_rgb.shape[:2], dtype=bool)
    res_empty = evaluate_artwork_fidelity(
        synthetic_plate_rgb,
        synthetic_plate_rgb,
        text_mask=empty_mask,
        ring_mask=empty_mask,
        lpips_scorer=lambda a, b: 0.123,
    )
    assert res_empty.ring_pixel_count == 0
    assert res_empty.ring_lpips == 0.0

    with pytest.raises(ValueError, match="identical"):
        evaluate_artwork_fidelity(
            synthetic_plate_rgb,
            np.zeros((10, 10, 3), dtype=np.uint8),
            text_mask=empty_mask,
        )
    with pytest.raises(ValueError, match="text_mask shape"):
        evaluate_artwork_fidelity(
            synthetic_plate_rgb,
            synthetic_plate_rgb,
            text_mask=np.zeros((10, 10), dtype=bool),
        )


def test_masked_ssim_erodes_interior_to_eliminate_gaussian_bleed_and_srgb_clips() -> None:
    """Bit-exact unedited regions right next to heavy edited masks must yield SSIM == 1.0."""
    from comic_loc_eval.artwork import compute_masked_ssim, srgb_to_cielab

    # Negative float sRGB must clip cleanly without producing NaN
    lab = srgb_to_cielab(np.array([[[-5.0, 260.0, 128.0]]], dtype=np.float64))
    assert np.all(np.isfinite(lab))

    orig = np.full((64, 64, 3), 240, dtype=np.uint8)
    cand = orig.copy()
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:44, 20:44] = True
    cand[mask] = 0  # maximal contrast jump right up to the mask boundary

    ssim = compute_masked_ssim(orig, cand, ~mask)
    assert ssim == pytest.approx(1.0, abs=1e-9)

    # Tiny LPIPS ring padding must use constant zeros (not edge-replication amplifying 1px diffs)
    from comic_loc_eval.artwork import _pad_min_size

    tiny = np.full((3, 3, 3), 200, dtype=np.uint8)
    padded = _pad_min_size(tiny, min_dim=32)
    assert padded.shape == (32, 32, 3)
    assert np.all(padded[:3, :3] == 200)
    assert np.all(padded[3:, :] == 0) and np.all(padded[:, 3:] == 0)
