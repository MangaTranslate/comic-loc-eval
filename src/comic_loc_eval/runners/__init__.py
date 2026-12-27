"""Evaluation runners: 100% offline directory evaluator and optional generic MCP 2025-11-25 client."""

from comic_loc_eval.runners.base import (
    BenchmarkReport,
    EvaluationBackend,
    PageEvaluationResult,
    PagePrediction,
)
from comic_loc_eval.runners.local_dir import LocalDirectoryBackend, evaluate_directory
from comic_loc_eval.runners.mcp_streamable import McpStreamableBackend, McpStreamableClient

__all__ = [
    "BenchmarkReport",
    "EvaluationBackend",
    "LocalDirectoryBackend",
    "McpStreamableBackend",
    "McpStreamableClient",
    "PageEvaluationResult",
    "PagePrediction",
    "evaluate_directory",
]
