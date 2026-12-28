"""Dual raw-vs-composited unmasked artwork fidelity (CIELAB delta-E, bit-exact PNG, PSNR, SSIM, LPIPS)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

from comic_loc_eval.docv5 import DocumentV5, Polygon

LpipsScorer = Callable[[np.ndarray, np.ndarray], float]


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Loads an image file into a uint8 RGB `(H, W, 3)` NumPy array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def rasterize_polygons(
    polygons: Sequence[Polygon],
    width: int,
    height: int,
    *,
    dilation_px: int = 0,
) -> np.ndarray:
    """Rasterizes a sequence of polygons into a `(H, W)` boolean mask with optional dilation."""
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in polygons:
        if len(poly) >= 3:
            draw.polygon([(float(x), float(y)) for x, y in poly], fill=1)
    mask = np.asarray(canvas, dtype=bool)
    if dilation_px > 0 and mask.any():
        radius = int(dilation_px)
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        struct = (xx * xx + yy * yy) <= (radius * radius)
        mask = binary_dilation(mask, structure=struct)
    return mask


def build_text_and_ring_masks(
    doc: DocumentV5,
    *,
    mask_dilation_px: int = 4,
    ring_width_px: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Derives the dilated union of text `inpaint_polygons` and its adjacent unmasked ring band."""
    all_polys: list[Polygon] = []
    for blk in doc.blocks:
        all_polys.extend(blk.geometry.effective_inpaint_polygons())
    text_mask = rasterize_polygons(
        all_polys,
        doc.canvas.width,
        doc.canvas.height,
        dilation_px=mask_dilation_px,
    )
    if not text_mask.any() or ring_width_px <= 0:
        return text_mask, np.zeros_like(text_mask, dtype=bool)
    outer = rasterize_polygons(
        all_polys,
        doc.canvas.width,
        doc.canvas.height,
        dilation_px=mask_dilation_px + ring_width_px,
    )
    ring_mask = np.logical_and(outer, ~text_mask)
    return text_mask, ring_mask


def srgb_to_cielab(rgb: np.ndarray) -> np.ndarray:
    """Converts sRGB uint8/float `[0, 255]` array `(H, W, 3)` to CIE L*a*b* (D65 illuminant)."""
    arr = np.clip(np.asarray(rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
    linear = np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4))

    # sRGB to CIE XYZ (D65)
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1)


def compute_cielab_delta_e(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    """Computes per-pixel CIE76 CIELAB Euclidean delta-E."""
    lab_a = srgb_to_cielab(rgb_a)
    lab_b = srgb_to_cielab(rgb_b)
    diff = lab_a - lab_b
    return np.sqrt(np.sum(diff * diff, axis=-1))


def compute_masked_psnr(rgb_a: np.ndarray, rgb_b: np.ndarray, region_mask: np.ndarray) -> float:
    """Computes Peak Signal-to-Noise Ratio (dB) restricted to `region_mask == True`."""
    if not region_mask.any():
        return float("inf")
    diff = rgb_a[region_mask].astype(np.float64) - rgb_b[region_mask].astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_masked_ssim(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    region_mask: np.ndarray,
    *,
    sigma: float = 1.5,
    erode_interior: bool = True,
) -> float:
    """Computes Gaussian-windowed RGB 3-channel mean SSIM (Wang et al., 2004) over `region_mask`.

    When `erode_interior=True`, erodes `region_mask` inward by `int(round(3.5 * sigma))`
    (5 px at default `sigma=1.5`) so Gaussian filter support never bleeds edited text pixels
    into untouched background pixels (safely falling back to `region_mask` if erosion empties it).
    """
    if not region_mask.any():
        return 1.0
    eval_mask = np.asarray(region_mask, dtype=bool)
    if erode_interior:
        win_rad = max(1, int(round(3.5 * sigma)))
        struct = np.ones((2 * win_rad + 1, 2 * win_rad + 1), dtype=bool)
        eroded = binary_erosion(eval_mask, structure=struct, border_value=True)
        if eroded.any():
            eval_mask = eroded
    a = np.asarray(rgb_a, dtype=np.float64)
    b = np.asarray(rgb_b, dtype=np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    channel_scores: list[float] = []
    channels = a.shape[2] if a.ndim == 3 else 1
    for ch in range(channels):
        xa = a[..., ch] if a.ndim == 3 else a
        xb = b[..., ch] if b.ndim == 3 else b
        mu_a = gaussian_filter(xa, sigma=sigma, truncate=3.5)
        mu_b = gaussian_filter(xb, sigma=sigma, truncate=3.5)
        mu_a2 = mu_a * mu_a
        mu_b2 = mu_b * mu_b
        mu_ab = mu_a * mu_b

        sig_a2 = np.maximum(0.0, gaussian_filter(xa * xa, sigma=sigma, truncate=3.5) - mu_a2)
        sig_b2 = np.maximum(0.0, gaussian_filter(xb * xb, sigma=sigma, truncate=3.5) - mu_b2)
        sig_ab = gaussian_filter(xa * xb, sigma=sigma, truncate=3.5) - mu_ab

        num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
        den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
        ssim_map = num / np.maximum(den, 1e-12)
        channel_scores.append(float(np.mean(ssim_map[eval_mask])))
    return float(np.mean(channel_scores))


@lru_cache(maxsize=1)
def _get_cached_lpips_model() -> object:
    import lpips as lpips_pkg  # type: ignore[import-not-found]

    return lpips_pkg.LPIPS(net="alex", verbose=False)


def _pad_min_size(arr: np.ndarray, min_dim: int = 32) -> np.ndarray:
    h, w = arr.shape[:2]
    pad_h = max(0, min_dim - h)
    pad_w = max(0, min_dim - w)
    if pad_h == 0 and pad_w == 0:
        return arr
    # Constant zero padding keeps out-of-crop regions identical without amplifying 1px edge diffs.
    return np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)


def _default_optional_lpips(
    orig_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    ring_mask: np.ndarray,
) -> float | None:
    """Computes ring-LPIPS if optional `[lpips]` (`torch` + `lpips`) extra is installed."""
    if not ring_mask.any():
        return 0.0
    try:
        import torch  # type: ignore[import-not-found]

        loss_fn: Any = _get_cached_lpips_model()
    except ImportError:
        return None

    ys, xs = np.where(ring_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_a = orig_rgb[y0:y1, x0:x1].copy()
    crop_b = cand_rgb[y0:y1, x0:x1].copy()
    local_mask = ring_mask[y0:y1, x0:x1]
    # Copy original pixels into non-ring region so perceptual drift is isolated strictly to the ring.
    crop_b[~local_mask] = crop_a[~local_mask]
    crop_a = _pad_min_size(crop_a, min_dim=32)
    crop_b = _pad_min_size(crop_b, min_dim=32)

    def _to_tensor(arr: np.ndarray) -> object:
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        return t

    with torch.no_grad():
        val = loss_fn(_to_tensor(crop_a), _to_tensor(crop_b))
    return float(val.item())


@dataclass(frozen=True, slots=True)
class ArtworkFidelityMetrics:
    unmasked_pixel_count: int
    ring_pixel_count: int
    bit_exact_ratio: float
    is_bit_exact: bool
    changed_pixel_ratio: float
    mean_delta_e: float
    max_delta_e: float
    psnr_db: float
    ssim: float
    ring_mean_delta_e: float
    ring_lpips: float | None


@dataclass(frozen=True, slots=True)
class DualArtworkFidelityMetrics:
    composited: ArtworkFidelityMetrics
    raw: ArtworkFidelityMetrics | None = None


def evaluate_artwork_fidelity(
    original_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    *,
    text_mask: np.ndarray,
    ring_mask: np.ndarray | None = None,
    delta_e_threshold: float = 2.0,
    lpips_scorer: LpipsScorer | None = None,
    enable_optional_lpips: bool = False,
) -> ArtworkFidelityMetrics:
    """Evaluates unmasked artwork fidelity and lossless bit-exact integrity outside `text_mask`."""
    orig = np.asarray(original_rgb, dtype=np.uint8)
    cand = np.asarray(candidate_rgb, dtype=np.uint8)
    if orig.shape != cand.shape or orig.ndim != 3 or orig.shape[2] != 3:
        raise ValueError("original_rgb and candidate_rgb must be identical (H, W, 3) RGB arrays")

    tmask = np.asarray(text_mask, dtype=bool)
    if tmask.shape != orig.shape[:2]:
        raise ValueError("text_mask shape must match image (H, W)")

    unmasked = ~tmask
    unmasked_count = int(unmasked.sum())
    if unmasked_count == 0:
        return ArtworkFidelityMetrics(
            unmasked_pixel_count=0,
            ring_pixel_count=0,
            bit_exact_ratio=1.0,
            is_bit_exact=True,
            changed_pixel_ratio=0.0,
            mean_delta_e=0.0,
            max_delta_e=0.0,
            psnr_db=float("inf"),
            ssim=1.0,
            ring_mean_delta_e=0.0,
            ring_lpips=0.0 if (lpips_scorer is not None or enable_optional_lpips) else None,
        )

    exact_pixels = np.all(orig[unmasked] == cand[unmasked], axis=-1)
    bit_exact_ratio = float(exact_pixels.mean())
    is_bit_exact = bool(np.all(exact_pixels))

    delta_e = compute_cielab_delta_e(orig, cand)
    unmasked_de = delta_e[unmasked]
    changed_ratio = float(np.mean(unmasked_de > delta_e_threshold))
    mean_de = float(np.mean(unmasked_de))
    max_de = float(np.max(unmasked_de))

    psnr = compute_masked_psnr(orig, cand, unmasked)
    ssim = compute_masked_ssim(orig, cand, unmasked)

    rmask = np.asarray(ring_mask, dtype=bool) if ring_mask is not None else np.zeros_like(tmask)
    ring_count = int(rmask.sum())
    ring_mean_de = float(np.mean(delta_e[rmask])) if ring_count > 0 else 0.0

    ring_lpips: float | None = None
    if lpips_scorer is not None:
        if ring_count > 0:
            ys, xs = np.where(rmask)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            crop_a = orig[y0:y1, x0:x1].copy()
            crop_b = cand[y0:y1, x0:x1].copy()
            local_mask = rmask[y0:y1, x0:x1]
            crop_b[~local_mask] = crop_a[~local_mask]
            ring_lpips = float(lpips_scorer(crop_a, crop_b))
        else:
            ring_lpips = 0.0
    elif enable_optional_lpips:
        ring_lpips = _default_optional_lpips(orig, cand, rmask)

    return ArtworkFidelityMetrics(
        unmasked_pixel_count=unmasked_count,
        ring_pixel_count=ring_count,
        bit_exact_ratio=bit_exact_ratio,
        is_bit_exact=is_bit_exact,
        changed_pixel_ratio=changed_ratio,
        mean_delta_e=mean_de,
        max_delta_e=max_de,
        psnr_db=psnr,
        ssim=ssim,
        ring_mean_delta_e=ring_mean_de,
        ring_lpips=ring_lpips,
    )


def evaluate_dual_artwork_fidelity(
    original_rgb: np.ndarray,
    composited_rgb: np.ndarray,
    *,
    doc: DocumentV5,
    raw_rgb: np.ndarray | None = None,
    mask_dilation_px: int = 4,
    ring_width_px: int = 12,
    delta_e_threshold: float = 2.0,
    lpips_scorer: LpipsScorer | None = None,
    enable_optional_lpips: bool = False,
) -> DualArtworkFidelityMetrics:
    """Computes unmasked fidelity on both final composited output and optional raw model output."""
    text_mask, ring_mask = build_text_and_ring_masks(
        doc,
        mask_dilation_px=mask_dilation_px,
        ring_width_px=ring_width_px,
    )
    comp = evaluate_artwork_fidelity(
        original_rgb,
        composited_rgb,
        text_mask=text_mask,
        ring_mask=ring_mask,
        delta_e_threshold=delta_e_threshold,
        lpips_scorer=lpips_scorer,
        enable_optional_lpips=enable_optional_lpips,
    )
    raw = (
        evaluate_artwork_fidelity(
            original_rgb,
            raw_rgb,
            text_mask=text_mask,
            ring_mask=ring_mask,
            delta_e_threshold=delta_e_threshold,
            lpips_scorer=lpips_scorer,
            enable_optional_lpips=enable_optional_lpips,
        )
        if raw_rgb is not None
        else None
    )
    return DualArtworkFidelityMetrics(composited=comp, raw=raw)
