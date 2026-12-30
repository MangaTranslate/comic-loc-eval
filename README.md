# `comic-loc-eval`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/comic-loc-eval.svg)](https://pypi.org/project/comic-loc-eval/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25723376.svg)](https://doi.org/10.5281/zenodo.25723376)
[![Benchmark License: CC0-1.0](https://img.shields.io/badge/Benchmark-CC0--1.0-lightgrey.svg)](docs/metrics_specification.md)

`comic-loc-eval` is a **100% standalone, offline-first, MIT-licensed Python toolkit** for rigorous validation and reproducible evaluation of end-to-end comic, manga, and vertical webtoon localization pipelines.

It requires **zero proprietary API keys, zero accounts, and zero network access** to install, validate Document v5 annotations, or score any local model outputs. It also includes an optional standards-compliant **Model Context Protocol (MCP `2025-11-25`)** Streamable HTTP runner for black-box evaluation of any Document v5 MCP server.

---

## Core Capabilities

1. **Document v5 Layered Schema & Geometry Validator (`comic_loc_eval.docv5`)**:
   - Validates `schema_version = 5` layered JSON annotations (`original_image` / `inpainted_base` singleton invariants in `layer_order`, synchronized block IDs, glossary items, and canvas bounds).
   - Verifies strict **Unicode Extended Grapheme Cluster** boundary alignment for `blocks[].text.runs[]` `[start, end)` codepoint intervals (CJK, Hangul, combining diacritics, ZWJ emoji).
   - Verifies **strict convexity** of four-point perspective quads (`blocks[].style.transform.warp.quad`, `[TL, TR, BR, BL]`) via signed cross-products.
2. **Bipartite Detection, Reading-Order & Protected-Region Audit (`comic_loc_eval.detection`)**:
   - Exact polygon intersection/IoU (Sutherland–Hodgman clipping) and 1:1 maximum-weight bipartite matching via `scipy.optimize.linear_sum_assignment`.
   - Computes Precision, Recall, F1, Missed-Text Rate, Split/Merge Error Rates, Reading-Order Kendall-$\tau$ & pairwise agreement, and Protected-Region Violation Rate.
3. **Vertical-CJK-Aware OCR & Three-Rule Residual Source-Text Ghost Detector (`comic_loc_eval.ocr_ghost`)**:
   - Unicode NFC normalized Character Error Rate (CER) and Word Error Rate (WER) with an explicit `VerticalOcrGuard` preventing horizontal-only OCR misconfiguration on `vertical-rl` / `vertical-lr` blocks.
   - **Three-Rule Ghost Classifier**: (i) source-exclusive Unicode script leakage (Hiragana, Katakana incl. half-width, Hangul, and CJK Han incl. Compatibility & Ext B–I), (ii) asymmetric source-vs-target similarity dominance gated by `norm(s) != norm(t)` so cross-lingual cognates like `"OK!"` are never falsely penalized, and (iii) optional uncovered source-mask stroke-residue pixel correlation (Python API hook).
4. **Dual Raw & Composited Unmasked Artwork Fidelity (`comic_loc_eval.artwork`)**:
   - Exact rasterization of `inpaint_polygons` into `4 px`-dilated text masks, unmasked background regions, and `12 px` mask-adjacent ring bands.
   - Computes **Bit-Exact Unmasked Pixel Integrity** under lossless PNG/RGBA export, CIELAB $\Delta E^*_{ab}$ (D65 CIE76, default $\tau = 2.0$) changed-pixel ratio and max drift, PSNR, eroded-interior Gaussian-windowed RGB 3-channel mean SSIM (Wang et al., 2004), and optional local ring-LPIPS across *both* raw and final composited outputs.
5. **Translation Adequacy, 12-Code Taxonomy & Work-Clustered Paired Bootstrap (`comic_loc_eval.metrics`)**:
   - Glossary consistency scoring, optional COMET integration hook, mutually exclusive 12-code root-cause failure taxonomy (`D1`, `D2`, `R1`, `T1`–`T3`, `E1`–`E2`, `S1`, `L1`, `P1`, `O`), strict all-page Zero-Edit Acceptance Rate (counting crashes/timeouts as `0`), and deterministic seeded **work-level clustered paired bootstrap** (`B = 10,000` default in CLI, 95% CI + two-sided paired $p$-value).
6. **Offline Directory & Optional Generic MCP Runners (`comic_loc_eval.runners`)**:
   - `eval-dir`: primary 100% offline evaluator pairing ground-truth Document v5 JSON + source rasters against predicted Document v5 JSON + localized PNG/JPEG outputs.
   - `run-mcp`: optional generic MCP `2025-11-25` Streamable HTTP client targeting any standards-compliant Document v5 server.

---

## Installation

Install from [PyPI (`comic-loc-eval`)](https://pypi.org/project/comic-loc-eval/):

```bash
pip install comic-loc-eval
```

For local development with tests and linters:

```bash
pip install -e ".[dev,docs]"
```

Optional neural metric extras (`lpips`, `comet`):

```bash
pip install "comic-loc-eval[lpips,comet]"
```

---

## Offline Quickstart (Zero Network / Zero API Keys)

### 1. Validate Document v5 Annotations

```bash
comic-loc-eval validate-docv5 ./gt_docv5/
```

### 2. Evaluate Local Pre-Rendered Outputs Offline

```bash
comic-loc-eval eval-dir \
  --gt ./gt_docv5 \
  --pred ./pred_docv5 \
  --gt-images ./gt_images \
  --pred-images ./pred_images \
  --out ./eval_report.json
```

### 3. Run Work-Clustered Paired Bootstrap Significance Comparison

```bash
comic-loc-eval bootstrap-compare \
  --system-a ./report_baseline.json \
  --system-b ./report_candidate.json \
  --metric zero_edit_accept \
  --resamples 10000 \
  --seed 42
```

### 4. Optional: Benchmark a Single-Step MCP `2025-11-25` Document v5 Reference Server

> **Protocol Scope Note:** The built-in `run-mcp` CLI adapter implements a simplified single-step JSON-RPC 2.0 Streamable HTTP reference flow (passing `image_base64` directly to `submit_translation`, supporting both JSON and `text/event-stream` SSE responses). To benchmark hosted two-step presigned-object-storage endpoints such as `https://www.mangatranslate.com/api/v3/mcp` (`prepare_uploads` → direct `PUT` → `submit_translation`), use a `prepare_uploads`-capable MCP client or the companion `manga-ocr-bench/benchmarks/run_mangatranslate_api.py` runner and evaluate outputs offline via `eval-dir`.

```bash
comic-loc-eval run-mcp \
  --gt ./gt_docv5 \
  --gt-images ./gt_images \
  --mcp-url https://your-mcp-reference-server.example/mcp \
  --target-lang en \
  --out ./mcp_report.json
```

---

## Running Tests

```bash
ruff check src tests
pytest --cov=comic_loc_eval --cov-report=term-missing
```

---

## License & Citation

- **Software License:** MIT (`LICENSE`)
- **Author & Maintainer:** Ethan Lin ([ORCID `0009-0006-2028-2289`](https://orcid.org/0009-0006-2028-2289)) — Principal Systems Engineer, Ficory LLC (MangaTranslate Research) (`hello@mangatranslate.com`)
- **Software DOI (v0.1.0):** [`10.5281/zenodo.25723376`](https://doi.org/10.5281/zenodo.25723376) (Concept DOI — all versions: [`10.5281/zenodo.25723375`](https://doi.org/10.5281/zenodo.25723375))
- **Companion Preprint (*ComicTrans-Open* v1.0.0):** [Preprints.org (`202612.3312/v1`)](https://www.preprints.org/manuscript/202612.3312/v1) · DOI [`10.20944/preprints202612.3312.v1`](https://doi.org/10.20944/preprints202612.3312.v1) · Zenodo Archive [`10.5281/zenodo.25724001`](https://doi.org/10.5281/zenodo.25724001) (Concept DOI: [`10.5281/zenodo.25724000`](https://doi.org/10.5281/zenodo.25724000))
- **Companion Benchmark Dataset (`Manga-OCR-Bench` v3.3.0):** [`MangaTranslate/manga-ocr-bench`](https://github.com/MangaTranslate/manga-ocr-bench) · [`10.5281/zenodo.25723340`](https://doi.org/10.5281/zenodo.25723340) (Concept DOI: [`10.5281/zenodo.25723339`](https://doi.org/10.5281/zenodo.25723339))
- **Repository:** [https://github.com/MangaTranslate/comic-loc-eval](https://github.com/MangaTranslate/comic-loc-eval)
- **Citation Metadata:** See [`CITATION.cff`](CITATION.cff) and [`paper/paper.md`](paper/paper.md).

```bibtex
@software{lin_comic_loc_eval_2026,
  title     = {comic-loc-eval: A Standalone Evaluation and Validation Toolkit for Multimodal Comic and Manga Localization},
  author    = {Lin, Ethan},
  year      = {2026},
  version   = {0.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25723376},
  url       = {https://doi.org/10.5281/zenodo.25723376}
}
```
