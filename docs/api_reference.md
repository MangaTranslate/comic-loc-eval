# Python & CLI API Reference

## CLI Entrypoints

- `comic-loc-eval validate-docv5 <path>...` — Validate one or more Document v5 JSON files or directories.
- `comic-loc-eval eval-dir --gt <dir> --pred <dir> [--gt-images <dir>] [--pred-images <dir>] [--pred-raw-images <dir>] [--out <file>]` — Run deterministic offline evaluation across paired ground-truth and predicted pages.
- `comic-loc-eval bootstrap-compare --system-a <report.json> --system-b <report.json> [--metric zero_edit_accept] [--resamples 10000] [--seed 42]` — Run work-level clustered paired bootstrap comparison.
- `comic-loc-eval run-mcp --gt <dir> --mcp-url <url> [--gt-images <dir>] [--target-lang en] [--out <file>]` — Evaluate a standards-compliant MCP (`2025-11-25`) Document v5 server.

## Core Python API

```python
from comic_loc_eval import (
    DocumentV5,
    validate_document_v5,
    evaluate_detection_page,
    evaluate_three_rule_ghost,
    evaluate_artwork_fidelity,
    paired_cluster_bootstrap,
    evaluate_directory,
)
```
