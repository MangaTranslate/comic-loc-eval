"""End-to-end offline tests for `eval-dir`, `validate-docv5`, and `bootstrap-compare` CLI."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
from click.testing import CliRunner
from PIL import Image

from comic_loc_eval.cli import main
from comic_loc_eval.runners.local_dir import evaluate_directory
from tests.conftest import make_sample_docv5_dict, make_synthetic_manga_page


def _write_png(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_offline_eval_dir_and_cli_roundtrip(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_a_dir = tmp_path / "pred_a"
    pred_b_dir = tmp_path / "pred_b"
    gt_img_dir = tmp_path / "gt_img"
    pred_a_img_dir = tmp_path / "pred_a_img"
    pred_b_img_dir = tmp_path / "pred_b_img"
    for d in (gt_dir, pred_a_dir, pred_b_dir, gt_img_dir, pred_a_img_dir, pred_b_img_dir):
        d.mkdir()

    plate = make_synthetic_manga_page()
    clean_comp = plate.copy()
    clean_comp[24:66, 24:76] = np.array([255, 255, 255], dtype=np.uint8)

    for idx in range(6):
        pid = f"page_{idx:02d}"
        wid = f"work_{idx // 2}"
        gt_doc = make_sample_docv5_dict(page_id=pid, work_id=wid)
        (gt_dir / f"{pid}.json").write_text(json.dumps(gt_doc), encoding="utf-8")
        _write_png(gt_img_dir / f"{pid}.png", plate)

        # System B: clean localized output (zero-edit accept on all 6 pages)
        (pred_b_dir / f"{pid}.json").write_text(json.dumps(gt_doc), encoding="utf-8")
        _write_png(pred_b_img_dir / f"{pid}.png", clean_comp)

        # System A: leaks Japanese hiragana ghost on 4 of 6 pages -> lower Zero-Edit Accept
        pred_a_doc: dict[str, Any] = copy.deepcopy(gt_doc)
        if idx < 4:
            pred_a_doc["blocks"][0]["text"]["translated"] = "The Forgotten が開く"
            pred_a_doc["blocks"][0]["text"]["runs"] = []
        (pred_a_dir / f"{pid}.json").write_text(json.dumps(pred_a_doc), encoding="utf-8")
        _write_png(pred_a_img_dir / f"{pid}.png", clean_comp)

    rep_b = evaluate_directory(
        gt_dir, pred_b_dir, gt_images_dir=gt_img_dir, pred_images_dir=pred_b_img_dir
    )
    assert rep_b.total_pages == 6
    assert rep_b.summary["zero_edit_acceptance_rate"] == 1.0
    assert rep_b.summary["mean_unmasked_bit_exact_ratio"] == 1.0

    runner = CliRunner()
    v_res = runner.invoke(main, ["validate-docv5", str(gt_dir), "--json-output"])
    assert v_res.exit_code == 0, v_res.output
    assert json.loads(v_res.output)["valid"] == 6

    out_a = tmp_path / "report_a.json"
    out_b = tmp_path / "report_b.json"
    e_a = runner.invoke(
        main,
        [
            "eval-dir",
            "--gt",
            str(gt_dir),
            "--pred",
            str(pred_a_dir),
            "--gt-images",
            str(gt_img_dir),
            "--pred-images",
            str(pred_a_img_dir),
            "--out",
            str(out_a),
        ],
    )
    assert e_a.exit_code == 0, e_a.output
    e_b = runner.invoke(
        main,
        [
            "eval-dir",
            "--gt",
            str(gt_dir),
            "--pred",
            str(pred_b_dir),
            "--gt-images",
            str(gt_img_dir),
            "--pred-images",
            str(pred_b_img_dir),
            "--out",
            str(out_b),
        ],
    )
    assert e_b.exit_code == 0, e_b.output

    boot = runner.invoke(
        main,
        [
            "bootstrap-compare",
            "--system-a",
            str(out_a),
            "--system-b",
            str(out_b),
            "--metric",
            "zero_edit_accept",
            "--resamples",
            "1000",
            "--seed",
            "42",
        ],
    )
    assert boot.exit_code == 0, boot.output
    boot_data = json.loads(boot.output)
    assert boot_data["n_pages"] == 6
    assert boot_data["n_clusters"] == 3
    assert boot_data["mean_b"] == 1.0
    assert boot_data["mean_a"] < 1.0
    assert boot_data["mean_diff"] > 0.0

    # Cover CLI text validation mode, failure exit code, stdout eval-dir, and all bootstrap metrics
    bad_json = tmp_path / "bad_doc.json"
    bad_json.write_text('{"schema_version": 5}', encoding="utf-8")
    v_text_ok = runner.invoke(main, ["validate-docv5", str(gt_dir)])
    assert v_text_ok.exit_code == 0 and "OK" in v_text_ok.output
    v_text_fail = runner.invoke(main, ["validate-docv5", str(bad_json)])
    assert v_text_fail.exit_code != 0

    for metric_name in ("recall", "render_cer", "ghost_rate", "unmasked_ssim"):
        m_res = runner.invoke(
            main,
            [
                "bootstrap-compare",
                "--system-a",
                str(out_a),
                "--system-b",
                str(out_b),
                "--metric",
                metric_name,
                "--resamples",
                "200",
                "--seed",
                "7",
                "--out",
                str(tmp_path / f"boot_{metric_name}.json"),
            ],
        )
        assert m_res.exit_code == 0, m_res.output


def test_local_dir_missing_invalid_raw_and_failure_branches(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    gt_img_dir = tmp_path / "gt_img"
    pred_img_dir = tmp_path / "pred_img"
    pred_raw_dir = tmp_path / "pred_raw"
    for d in (gt_dir, pred_dir, gt_img_dir, pred_img_dir, pred_raw_dir):
        d.mkdir()

    plate = make_synthetic_manga_page()
    drifted = np.clip(plate.astype(np.int32) - 80, 0, 255).astype(np.uint8)

    # 1) Missing prediction -> status='missing', FailureCode.O
    g_miss = make_sample_docv5_dict(page_id="p_miss", work_id="w1")
    (gt_dir / "p_miss.json").write_text(json.dumps(g_miss), encoding="utf-8")

    # 2) Invalid prediction JSON -> status='invalid_prediction', FailureCode.O
    g_inv = make_sample_docv5_dict(page_id="p_inv", work_id="w1")
    (gt_dir / "p_inv.json").write_text(json.dumps(g_inv), encoding="utf-8")
    (pred_dir / "p_inv.json").write_text('{"schema_version": 99}', encoding="utf-8")

    # 3) Glossary miss (T3) + raw drift image attached
    g_t3 = make_sample_docv5_dict(page_id="p_t3", work_id="w2")
    p_t3 = make_sample_docv5_dict(
        page_id="p_t3", work_id="w2", translated_1="The old door opens."
    )
    (gt_dir / "p_t3.json").write_text(json.dumps(g_t3), encoding="utf-8")
    (pred_dir / "p_t3.json").write_text(json.dumps(p_t3), encoding="utf-8")
    _write_png(gt_img_dir / "p_t3.png", plate)
    _write_png(pred_img_dir / "p_t3.png", plate)
    _write_png(pred_raw_dir / "p_t3.png", drifted)

    # 4) Severe composited artwork corruption (E2)
    g_e2 = make_sample_docv5_dict(page_id="p_e2", work_id="w2")
    (gt_dir / "p_e2.json").write_text(json.dumps(g_e2), encoding="utf-8")
    (pred_dir / "p_e2.json").write_text(json.dumps(g_e2), encoding="utf-8")
    _write_png(gt_img_dir / "p_e2.png", plate)
    _write_png(pred_img_dir / "p_e2.png", drifted)

    rep = evaluate_directory(
        gt_dir,
        pred_dir,
        gt_images_dir=gt_img_dir,
        pred_images_dir=pred_img_dir,
        pred_raw_images_dir=pred_raw_dir,
    )
    assert rep.total_pages == 4
    by_id = {p.page_id: p for p in rep.pages}
    assert by_id["p_miss"].status == "missing" and by_id["p_miss"].primary_failure_code == "O"
    assert by_id["p_inv"].status == "invalid_prediction"
    assert by_id["p_t3"].primary_failure_code == "T3"
    assert by_id["p_t3"].artwork is not None and by_id["p_t3"].artwork["raw"] is not None
    assert by_id["p_e2"].primary_failure_code == "E2"

    # CLI eval-dir stdout output (no --out)
    runner = CliRunner()
    res = runner.invoke(main, ["eval-dir", "--gt", str(gt_dir), "--pred", str(pred_dir)])
    assert res.exit_code == 0
    assert json.loads(res.output)["total_pages"] == 4


def test_local_dir_missing_image_gt_target_lang_and_cli_none_filtering(tmp_path: Path) -> None:
    """Verify missing_image status, gt_doc.target_lang, ring_pixel_count, and None filtering."""
    from comic_loc_eval.cli import _extract_metric_series

    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    gt_img_dir = tmp_path / "gt_img"
    pred_img_dir = tmp_path / "pred_img"
    for d in (gt_dir, pred_dir, gt_img_dir, pred_img_dir):
        d.mkdir()

    plate = make_synthetic_manga_page()
    # Page 1: GT has image + target_lang='en'; prediction lies target_lang='ja' & leaks kana, and lacks image!
    gt_doc = make_sample_docv5_dict(page_id="p_guard", work_id="w1")
    gt_doc["target_lang"] = "en"
    gt_doc["blocks"][0]["text"]["references"] = {"en": "The Forgotten Gate opens."}
    pred_doc = copy.deepcopy(gt_doc)
    pred_doc["target_lang"] = "ja"  # malicious/wrong pred target_lang must NOT disable Rule-1!
    pred_doc["blocks"][0]["text"]["translated"] = "The Forgotten が開く"
    pred_doc["blocks"][0]["text"]["runs"] = []
    (gt_dir / "p_guard.json").write_text(json.dumps(gt_doc), encoding="utf-8")
    (pred_dir / "p_guard.json").write_text(json.dumps(pred_doc), encoding="utf-8")
    _write_png(gt_img_dir / "p_guard.png", plate)

    rep = evaluate_directory(
        gt_dir, pred_dir, gt_images_dir=gt_img_dir, pred_images_dir=pred_img_dir
    )
    p = rep.pages[0]
    assert p.status == "missing_image"
    assert not p.zero_edit_accept
    assert p.ocr_and_ghost is not None and p.ocr_and_ghost["ghost_count"] >= 1

    scores, _ = _extract_metric_series(rep.to_dict(), "unmasked_ssim")
    assert scores["p_guard"] is None
