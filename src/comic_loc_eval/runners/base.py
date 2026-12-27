"""Abstract evaluation backend protocol and structured benchmark report models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from comic_loc_eval.docv5 import DocumentV5


@dataclass(slots=True)
class PagePrediction:
    """Output produced by any local pipeline, pre-rendered directory, or MCP endpoint."""

    page_id: str
    status: str = "ok"
    pred_doc: DocumentV5 | None = None
    composited_rgb: np.ndarray | None = None
    raw_rgb: np.ndarray | None = None
    error_message: str | None = None


@runtime_checkable
class EvaluationBackend(Protocol):
    """Pluggable evaluation backend protocol (offline directory, Python callable, or MCP server)."""

    @property
    def backend_name(self) -> str: ...

    def predict_page(
        self,
        gt_doc: DocumentV5,
        source_image_path: Path | None,
    ) -> PagePrediction: ...


@dataclass(slots=True)
class PageEvaluationResult:
    page_id: str
    work_id: str
    status: str
    zero_edit_accept: bool
    primary_failure_code: str | None
    detection: dict[str, Any] | None = None
    ocr_and_ghost: dict[str, Any] | None = None
    glossary: dict[str, Any] | None = None
    artwork: dict[str, Any] | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BenchmarkReport:
    backend_name: str
    total_pages: int
    evaluated_pages: int
    failed_pages: int
    summary: dict[str, Any]
    pages: list[PageEvaluationResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_name": self.backend_name,
            "total_pages": self.total_pages,
            "evaluated_pages": self.evaluated_pages,
            "failed_pages": self.failed_pages,
            "summary": self.summary,
            "pages": [p.to_dict() for p in self.pages],
        }
