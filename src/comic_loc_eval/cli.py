"""Command-line interface for `comic-loc-eval` (validate-docv5, eval-dir, bootstrap-compare, run-mcp)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import click

from comic_loc_eval.docv5 import validate_document_v5_path
from comic_loc_eval.metrics import paired_cluster_bootstrap
from comic_loc_eval.runners.local_dir import evaluate_backend, evaluate_directory
from comic_loc_eval.runners.mcp_streamable import McpStreamableBackend, McpStreamableClient


def _extract_metric_series(
    report: dict[str, Any], metric_name: str
) -> tuple[dict[str, float | None], dict[str, str]]:
    """Extracts per-page numeric metric scores and work cluster IDs from an evaluation report JSON.

    Returns `None` for optional metrics (e.g., `unmasked_ssim`) when absent on a page rather
    than silently substituting `0.0`. `zero_edit_accept` preserves strict all-page denominators.
    """
    pages = report.get("pages")
    if not isinstance(pages, list) or not pages:
        raise click.ClickException("Report JSON must contain a non-empty 'pages' array")

    scores: dict[str, float | None] = {}
    clusters: dict[str, str] = {}
    for p in pages:
        pid = str(p["page_id"])
        clusters[pid] = str(p.get("work_id") or pid)
        if metric_name == "zero_edit_accept":
            scores[pid] = 1.0 if bool(p.get("zero_edit_accept", False)) else 0.0
        elif metric_name == "recall":
            val = (p.get("detection") or {}).get("recall")
            scores[pid] = float(val) if val is not None else None
        elif metric_name == "render_cer":
            val = (p.get("ocr_and_ghost") or {}).get("render_cer")
            scores[pid] = float(val) if val is not None else None
        elif metric_name == "ghost_rate":
            val = (p.get("ocr_and_ghost") or {}).get("ghost_rate")
            scores[pid] = float(val) if val is not None else None
        elif metric_name == "unmasked_ssim":
            val = ((p.get("artwork") or {}).get("composited") or {}).get("ssim")
            scores[pid] = float(val) if val is not None else None
        elif metric_name in ("psnr", "psnr_db", "unmasked_psnr"):
            val = ((p.get("artwork") or {}).get("composited") or {}).get("psnr_db")
            scores[pid] = float(val) if val is not None else None
        elif metric_name in p:
            scores[pid] = float(p[metric_name]) if p[metric_name] is not None else None
        else:
            raise click.ClickException(f"Unsupported metric '{metric_name}' on page '{pid}'")
    return scores, clusters


@click.group(help="Standalone MIT evaluation and Document v5 validation toolkit for comic localization.")
@click.version_option(version="0.1.0", prog_name="comic-loc-eval")
def main() -> None:
    pass


@main.command("validate-docv5", help="Validate Document v5 JSON files or directories.")
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--json-output", is_flag=True, help="Emit structured JSON validation summary.")
def cmd_validate_docv5(paths: tuple[str, ...], json_output: bool) -> None:
    reports = []
    for path in paths:
        reports.extend(validate_document_v5_path(path))
    if not reports:
        raise click.ClickException("No JSON files found to validate")

    invalid = [r for r in reports if not r.valid]
    if json_output:
        click.echo(
            json.dumps(
                {
                    "total": len(reports),
                    "valid": len(reports) - len(invalid),
                    "invalid": len(invalid),
                    "results": [
                        {
                            "path": r.path,
                            "valid": r.valid,
                            "page_id": r.page_id,
                            "block_count": r.block_count,
                            "errors": r.errors,
                        }
                        for r in reports
                    ],
                },
                indent=2,
            )
        )
    else:
        for r in reports:
            if r.valid:
                click.echo(f"OK   {r.path} (page_id={r.page_id}, blocks={r.block_count})")
            else:
                click.echo(f"FAIL {r.path}: {'; '.join(r.errors)}", err=True)

    if invalid:
        raise click.ClickException(f"{len(invalid)} of {len(reports)} Document v5 file(s) failed validation")


@main.command("eval-dir", help="Run 100% offline evaluation over local ground-truth and prediction directories.")
@click.option("--gt", "gt_dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--pred", "pred_dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--gt-images", type=click.Path(exists=True, file_okay=False), default=None)
@click.option("--pred-images", type=click.Path(exists=True, file_okay=False), default=None)
@click.option("--pred-raw-images", type=click.Path(exists=True, file_okay=False), default=None)
@click.option("--target-lang", type=str, default=None, help="Optional authoritative target language override.")
@click.option("--iou-threshold", type=float, default=0.5, show_default=True)
@click.option("--delta-e-threshold", type=float, default=2.0, show_default=True)
@click.option("--out", "out_path", type=click.Path(dir_okay=False), default=None)
def cmd_eval_dir(
    gt_dir: str,
    pred_dir: str,
    gt_images: str | None,
    pred_images: str | None,
    pred_raw_images: str | None,
    target_lang: str | None,
    iou_threshold: float,
    delta_e_threshold: float,
    out_path: str | None,
) -> None:
    report = evaluate_directory(
        gt_dir,
        pred_dir,
        gt_images_dir=gt_images,
        pred_images_dir=pred_images,
        pred_raw_images_dir=pred_raw_images,
        target_lang=target_lang,
        iou_threshold=iou_threshold,
        delta_e_threshold=delta_e_threshold,
    )
    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    if out_path:
        Path(out_path).write_text(payload + "\n", encoding="utf-8")
        click.echo(f"Wrote evaluation report ({report.total_pages} pages) to {out_path}")
    else:
        click.echo(payload)


@main.command("bootstrap-compare", help="Run work-clustered paired bootstrap comparison between two reports.")
@click.option("--system-a", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--system-b", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--metric", default="zero_edit_accept", show_default=True)
@click.option("--resamples", type=int, default=10_000, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--alpha", type=float, default=0.05, show_default=True)
@click.option(
    "--non-finite-policy",
    type=click.Choice(["error", "skip", "cap"], case_sensitive=False),
    default="error",
    show_default=True,
    help="How to handle NaN/Inf values (e.g. lossless PSNR=inf): error, skip, or cap.",
)
@click.option(
    "--cap-value",
    type=float,
    default=None,
    help="Finite cap value required when --non-finite-policy=cap (replaces +/-Inf).",
)
@click.option("--out", "out_path", type=click.Path(dir_okay=False), default=None)
def cmd_bootstrap_compare(
    system_a: str,
    system_b: str,
    metric: str,
    resamples: int,
    seed: int,
    alpha: float,
    non_finite_policy: str,
    cap_value: float | None,
    out_path: str | None,
) -> None:
    policy = non_finite_policy.lower()
    if policy == "cap" and (cap_value is None or not math.isfinite(cap_value) or cap_value <= 0.0):
        raise click.ClickException(
            "--cap-value must be provided as a finite float > 0 when --non-finite-policy=cap"
        )

    rep_a = json.loads(Path(system_a).read_text(encoding="utf-8"))
    rep_b = json.loads(Path(system_b).read_text(encoding="utf-8"))
    scores_a_map, clusters_a = _extract_metric_series(rep_a, metric)
    scores_b_map, _ = _extract_metric_series(rep_b, metric)

    common_ids = sorted(set(scores_a_map.keys()) & set(scores_b_map.keys()))
    if not common_ids:
        raise click.ClickException("No overlapping page_id values between system-a and system-b")
    if set(scores_a_map.keys()) != set(scores_b_map.keys()):
        raise click.ClickException(
            "system-a and system-b must cover identical page sets to preserve strict paired denominators"
        )

    paired_a: list[float] = []
    paired_b: list[float] = []
    paired_clusters: list[str] = []
    for pid in common_ids:
        va = scores_a_map[pid]
        vb = scores_b_map[pid]
        if va is None or vb is None:
            continue
        fa, fb = float(va), float(vb)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            if policy == "error":
                raise click.ClickException(
                    f"Non-finite '{metric}' value on page '{pid}' (a={fa}, b={fb}); "
                    "pass --non-finite-policy skip or --non-finite-policy cap --cap-value <float>"
                )
            if policy == "skip":
                continue
            if math.isnan(fa) or math.isnan(fb):
                raise click.ClickException(
                    f"NaN '{metric}' value on page '{pid}' cannot be capped; use --non-finite-policy skip"
                )
            assert cap_value is not None
            fa = math.copysign(cap_value, fa) if math.isinf(fa) else fa
            fb = math.copysign(cap_value, fb) if math.isinf(fb) else fb
        paired_a.append(fa)
        paired_b.append(fb)
        paired_clusters.append(clusters_a[pid])

    if not paired_a:
        raise click.ClickException(
            f"No valid finite '{metric}' pairs remaining between system-a and system-b"
        )

    try:
        res = paired_cluster_bootstrap(
            paired_a,
            paired_b,
            cluster_ids=paired_clusters,
            metric_name=metric,
            resamples=resamples,
            seed=seed,
            alpha=alpha,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    payload = json.dumps(res.to_dict(), indent=2)
    if out_path:
        Path(out_path).write_text(payload + "\n", encoding="utf-8")
        click.echo(f"Wrote paired bootstrap report to {out_path}")
    else:
        click.echo(payload)


@main.command("run-mcp", help="Evaluate any standards-compliant MCP (2025-11-25) Document v5 endpoint.")
@click.option("--gt", "gt_dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--mcp-url", required=True, type=str)
@click.option("--gt-images", type=click.Path(exists=True, file_okay=False), default=None)
@click.option("--target-lang", default="en", show_default=True)
@click.option("--api-key-env", default="COMIC_LOC_MCP_API_KEY", show_default=True)
@click.option("--timeout", type=float, default=60.0, show_default=True)
@click.option("--out", "out_path", type=click.Path(dir_okay=False), default=None)
def cmd_run_mcp(
    gt_dir: str,
    mcp_url: str,
    gt_images: str | None,
    target_lang: str,
    api_key_env: str,
    timeout: float,
    out_path: str | None,
) -> None:
    api_key = os.environ.get(api_key_env)
    with McpStreamableClient(mcp_url, api_key=api_key, timeout_seconds=timeout) as client:
        client.initialize()
        backend = McpStreamableBackend(client, target_lang=target_lang)
        report = evaluate_backend(
            gt_dir, backend, gt_images_dir=gt_images, target_lang=target_lang
        )

    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    if out_path:
        Path(out_path).write_text(payload + "\n", encoding="utf-8")
        click.echo(f"Wrote MCP evaluation report ({report.total_pages} pages) to {out_path}")
    else:
        click.echo(payload)
