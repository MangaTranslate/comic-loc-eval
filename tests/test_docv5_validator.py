"""Tests for Document v5 schema validator, grapheme cluster boundaries, and convex quad math."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from comic_loc_eval.docv5 import (
    extended_grapheme_boundaries,
    is_strictly_convex_quad,
    validate_document_v5,
    validate_document_v5_file,
    validate_document_v5_path,
)


def test_valid_document_v5_passes(sample_docv5_dict: dict[str, Any]) -> None:
    doc = validate_document_v5(sample_docv5_dict)
    assert doc.schema_version == 5
    assert doc.page_id == "synthetic_plate_01"
    assert len(doc.blocks) == 2


def test_grapheme_boundaries_reject_combining_and_zwj_splits(sample_docv5_dict: dict[str, Any]) -> None:
    # 'e' + combining acute accent (U+0301) is 1 grapheme cluster across 2 codepoints
    combining_text = "Cafe\u0301!"
    bounds = extended_grapheme_boundaries(combining_text)
    assert 4 not in bounds  # splitting between 'e' and '\u0301' is forbidden
    assert 5 in bounds

    # Japanese combining voiced sound mark (ka + U+3099)
    jp_comb = "か\u3099"
    assert 1 not in extended_grapheme_boundaries(jp_comb)

    # Family emoji joined with ZWJ
    zwj = "👨\u200d👩\u200d👧"
    zwj_bounds = extended_grapheme_boundaries(zwj)
    assert 1 not in zwj_bounds and 2 not in zwj_bounds

    # Hangul Jamo L + V + T sequence
    jamo = "\u1100\u1161\u11A8"
    assert extended_grapheme_boundaries(jamo) == {0, 3}

    # Regional Indicator flag pair (JP)
    flag = "🇯🇵"
    assert extended_grapheme_boundaries(flag) == {0, 2}

    bad = copy.deepcopy(sample_docv5_dict)
    bad["blocks"][0]["text"]["translated"] = combining_text
    bad["blocks"][0]["text"]["runs"] = [{"start": 0, "end": 4, "font_weight": 700}]
    with pytest.raises(ValidationError, match="Extended Grapheme Cluster"):
        validate_document_v5(bad)

    good = copy.deepcopy(sample_docv5_dict)
    good["blocks"][0]["text"]["translated"] = combining_text
    good["blocks"][0]["text"]["runs"] = [{"start": 0, "end": 5, "font_weight": 700}]
    assert validate_document_v5(good).blocks[0].text.runs[0].end == 5


def test_convex_quad_validation_rejects_concave_bowtie_and_collinear(
    sample_docv5_dict: dict[str, Any],
) -> None:
    assert is_strictly_convex_quad([[0, 0], [10, 0], [12, 10], [2, 10]])
    # Concave dart quad
    assert not is_strictly_convex_quad([[0, 0], [10, 0], [3, 3], [0, 10]])
    # Self-intersecting bowtie quad
    assert not is_strictly_convex_quad([[0, 0], [10, 10], [10, 0], [0, 10]])
    # Collinear 3 points
    assert not is_strictly_convex_quad([[0, 0], [5, 0], [10, 0], [10, 10]])

    bad = copy.deepcopy(sample_docv5_dict)
    bad["blocks"][0]["style"]["transform"]["warp"]["quad"] = [
        [20, 20],
        [80, 20],
        [35, 35],
        [20, 70],
    ]
    with pytest.raises(ValidationError, match="strictly convex"):
        validate_document_v5(bad)


def test_layer_order_singleton_and_block_sync_invariants(sample_docv5_dict: dict[str, Any]) -> None:
    # Inverted base layer order
    inv = copy.deepcopy(sample_docv5_dict)
    inv["layer_order"] = ["inpainted_base", "original_image", "blk_001", "blk_002"]
    with pytest.raises(ValidationError, match="precede"):
        validate_document_v5(inv)

    # Missing block in layer_order
    missing = copy.deepcopy(sample_docv5_dict)
    missing["layer_order"] = ["original_image", "inpainted_base", "blk_001"]
    with pytest.raises(ValidationError, match="missing from layer_order"):
        validate_document_v5(missing)

    # Unknown layer ID
    unknown = copy.deepcopy(sample_docv5_dict)
    unknown["layer_order"].append("ghost_layer")
    with pytest.raises(ValidationError, match="unknown layer IDs"):
        validate_document_v5(unknown)

    # Out-of-canvas polygon coordinate
    oob = copy.deepcopy(sample_docv5_dict)
    oob["blocks"][0]["geometry"]["polygon"] = [[20, 20], [500, 20], [500, 70], [20, 70]]
    with pytest.raises(ValidationError, match="outside canvas"):
        validate_document_v5(oob)


def test_validate_file_and_directory(tmp_path: Path, sample_docv5_dict: dict[str, Any]) -> None:
    good_file = tmp_path / "good.json"
    good_file.write_text(json.dumps(sample_docv5_dict), encoding="utf-8")
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{invalid json", encoding="utf-8")

    rep_good = validate_document_v5_file(good_file)
    assert rep_good.valid and rep_good.block_count == 2

    rep_bad = validate_document_v5_file(bad_file)
    assert not rep_bad.valid and rep_bad.errors

    dir_reps = validate_document_v5_path(tmp_path)
    assert len(dir_reps) == 2
    assert sum(1 for r in dir_reps if r.valid) == 1
    assert not validate_document_v5_path(tmp_path / "nonexistent.json")[0].valid
