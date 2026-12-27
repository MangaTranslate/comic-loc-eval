# comic-loc-eval Documentation

`comic-loc-eval` is a standalone, MIT-licensed Python toolkit for evaluating end-to-end comic, manga, and vertical webtoon localization pipelines completely offline.

## Quickstart

```bash
pip install comic-loc-eval

# Validate layered Document v5 JSON annotations
comic-loc-eval validate-docv5 ./gt_docv5/

# Score pre-rendered local predictions offline (zero API keys)
comic-loc-eval eval-dir --gt ./gt_docv5 --pred ./pred_docv5 --gt-images ./gt_img --pred-images ./pred_img --out ./report.json

# Work-clustered paired bootstrap comparison (10,000 resamples)
comic-loc-eval bootstrap-compare --system-a ./baseline.json --system-b ./candidate.json --resamples 10000 --seed 42
```

## Module Map

- **`comic_loc_eval.docv5`**: Document v5 (`schema_version = 5`) validator, grapheme cluster run alignment, convex quad geometry.
- **`comic_loc_eval.detection`**: Sutherland–Hodgman polygon IoU, 1:1 Hungarian matching, split/merge rates, Kendall-$\tau$ reading order, protected-region audit.
- **`comic_loc_eval.ocr_ghost`**: Vertical-CJK-aware Unicode NFC CER/WER, `VerticalOcrGuard`, three-rule Residual Source-Text Ghost detector.
- **`comic_loc_eval.artwork`**: Dual raw & composited unmasked CIELAB $\Delta E$, lossless PNG bit-exact integrity, PSNR, Gaussian-windowed SSIM, optional ring-LPIPS.
- **`comic_loc_eval.metrics`**: Glossary adherence, 12-code failure taxonomy, strict all-page Zero-Edit Acceptance Rate, work-clustered paired bootstrap 95% CI & $p$-value.
- **`comic_loc_eval.runners`**: Offline directory evaluator (`local_dir`) and optional generic MCP `2025-11-25` Streamable HTTP runner (`mcp_streamable`).
