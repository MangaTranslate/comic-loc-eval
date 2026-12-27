# Contributing to `comic-loc-eval`

Thank you for your interest in contributing to `comic-loc-eval`! This project is an open-source, MIT-licensed research toolkit maintained by Ficory LLC (MangaTranslate Research) for reproducible comic, manga, and webtoon localization benchmarking.

## Core Principles

1. **100% Standalone & Offline-First:** Every evaluation metric, schema validator, and statistical test MUST run locally on CPU with zero proprietary API keys or network dependencies.
2. **Zero Copyrighted Media in Fixtures:** Test fixtures under `tests/` MUST use synthetic rasters or verified `CC0-1.0` public-domain assets only. Never commit copyrighted manga or comic scans.
3. **Deterministic Reproducibility:** Statistical routines (such as clustered paired bootstrap) must accept explicit integer seeds and produce deterministic outputs across platforms.
4. **High Code & Test Quality:** Maintain strict typing, `ruff check` compliance, and `>= 85%` test coverage.

## Local Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,docs]"
ruff check src tests
pytest --cov=comic_loc_eval --cov-report=term-missing
```

## Pull Request Checklist

- [ ] Added or updated unit tests covering new behavior and edge cases.
- [ ] `ruff check src tests` passes with zero warnings.
- [ ] `pytest --cov=comic_loc_eval` passes with `>= 85%` coverage.
- [ ] Updated `docs/` and `README.md` if CLI flags, schema fields, or metric definitions changed.
- [ ] All contributions are licensed under the MIT License (`LICENSE`).

## Reporting Bugs & Suggesting Metrics

Please open a GitHub Issue or contact `hello@mangatranslate.com` with a minimal reproducible Document v5 JSON snippet or synthetic test case.
