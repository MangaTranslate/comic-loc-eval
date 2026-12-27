"""Shared synthetic Document v5 JSON and raster image fixtures (100% synthetic, zero copyrights)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest


def make_synthetic_manga_page(width: int = 160, height: int = 160) -> np.ndarray:
    """Creates a synthetic grayscale-like RGB comic plate with halftone-style checkerboard texture."""
    yy, xx = np.mgrid[0:height, 0:width]
    base = np.full((height, width, 3), 230, dtype=np.uint8)
    # Halftone dot grid pattern across background
    dots = ((xx % 4 == 0) & (yy % 4 == 0))
    base[dots] = np.array([140, 140, 150], dtype=np.uint8)
    # White speech bubble interior in [20..80, 20..70]
    base[20:70, 20:80] = np.array([255, 255, 255], dtype=np.uint8)
    # Synthetic dark vertical source text strokes inside bubble
    base[28:62, 46:52] = np.array([20, 20, 20], dtype=np.uint8)
    return base


def make_sample_docv5_dict(
    *,
    page_id: str = "synthetic_plate_01",
    work_id: str = "work_alpha",
    translated_1: str = "The Forgotten Gate opens.",
    translated_2: str = "OK!",
) -> dict[str, Any]:
    return {
        "schema_version": 5,
        "page_id": page_id,
        "work_id": work_id,
        "source_lang": "ja-JP",
        "target_lang": "en-US",
        "canvas": {"width": 160, "height": 160},
        "layer_order": ["original_image", "inpainted_base", "blk_001", "blk_002"],
        "glossary": [
            {"source": "忘れられた門", "target": "Forgotten Gate", "category": "location"},
        ],
        "protected_regions": [
            {
                "id": "prot_face",
                "label": "character_face",
                "polygon": [[100, 100], [150, 100], [150, 150], [100, 150]],
            }
        ],
        "blocks": [
            {
                "id": "blk_001",
                "reading_order": 0,
                "kind": "speech_bubble",
                "direction": "vertical-rl",
                "geometry": {
                    "polygon": [[20, 20], [80, 20], [80, 70], [20, 70]],
                    "inpaint_polygons": [[[22, 22], [78, 22], [78, 68], [22, 68]]],
                },
                "text": {
                    "source": "忘れられた門が開く",
                    "translated": translated_1,
                    "reference_en": "The Forgotten Gate opens.",
                    "runs": [{"start": 0, "end": min(18, len(translated_1)), "font_weight": 700}],
                },
                "style": {
                    "transform": {
                        "warp": {"quad": [[20, 20], [80, 20], [80, 70], [20, 70]]}
                    }
                },
            },
            {
                "id": "blk_002",
                "reading_order": 1,
                "kind": "dialogue",
                "direction": "horizontal-tb",
                "geometry": {
                    "polygon": [[20, 90], [75, 90], [75, 130], [20, 130]],
                },
                "text": {
                    "source": "OK!",
                    "translated": translated_2,
                    "reference_en": "OK!",
                },
            },
        ],
    }


@pytest.fixture()
def sample_docv5_dict() -> dict[str, Any]:
    return make_sample_docv5_dict()


@pytest.fixture()
def synthetic_plate_rgb() -> np.ndarray:
    return make_synthetic_manga_page()
