"""Optional generic Streamable HTTP MCP (2025-11-25) runner for Document v5 localization servers."""

from __future__ import annotations

import base64
import json
import time
from io import BytesIO
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from PIL import Image

from comic_loc_eval.docv5 import DocumentV5, validate_document_v5
from comic_loc_eval.runners.base import PagePrediction

MCP_PROTOCOL_VERSION = "2025-11-25"
MAX_MCP_RESPONSE_BYTES = 20 * 1024 * 1024  # 20 MiB bounded JSON/image cap


class McpClientError(RuntimeError):
    """Raised on MCP transport, protocol, or server-side JSON-RPC errors."""


def _validate_mcp_url(url: str) -> str:
    cleaned = (url or "").strip()
    parsed = urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("mcp_url must be a valid http(s):// URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("mcp_url must not contain embedded userinfo credentials")
    return cleaned


class McpStreamableClient:
    """Stateless JSON-RPC 2.0 Streamable HTTP client implementing MCP revision `2025-11-25`.

    Works with any standards-compliant Document v5 MCP endpoint (zero vendor lock-in).
    """

    def __init__(
        self,
        mcp_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.mcp_url = _validate_mcp_url(mcp_url)
        self._api_key = (api_key or "").strip() or None
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=False)
        self._rpc_id = 0

    def __repr__(self) -> str:
        return (
            f"McpStreamableClient(mcp_url={self.mcp_url!r}, "
            f"authenticated={self._api_key is not None})"
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> McpStreamableClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    def _headers(self) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        }
        if self._api_key is not None:
            hdrs["Authorization"] = f"Bearer {self._api_key}"
        return hdrs

    def rpc_call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params or {},
        }
        try:
            resp = self._client.post(self.mcp_url, headers=self._headers(), json=payload)
        except httpx.HTTPError as exc:
            raise McpClientError(f"MCP transport error on '{method}': {type(exc).__name__}") from exc

        if resp.status_code >= 400:
            raise McpClientError(f"MCP server returned HTTP {resp.status_code} for '{method}'")
        if len(resp.content) > MAX_MCP_RESPONSE_BYTES:
            raise McpClientError("MCP response exceeded maximum allowed byte size")

        try:
            body = resp.json()
        except ValueError as exc:
            raise McpClientError(f"MCP server returned non-JSON body for '{method}'") from exc
        if not isinstance(body, dict):
            raise McpClientError("MCP JSON-RPC response must be a JSON object")
        if "error" in body and body["error"] is not None:
            err = body["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise McpClientError(f"MCP JSON-RPC error on '{method}': {msg}")
        result = body.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def initialize(self) -> dict[str, Any]:
        return self.rpc_call(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "comic-loc-eval", "version": "0.1.0"},
            },
        )

    def list_tools(self) -> list[str]:
        res = self.rpc_call("tools/list", {})
        tools = res.get("tools", [])
        if not isinstance(tools, list):
            return []
        return [str(t["name"]) for t in tools if isinstance(t, dict) and "name" in t]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = self.rpc_call("tools/call", {"name": name, "arguments": arguments})
        if res.get("isError"):
            raise McpClientError(f"MCP tool '{name}' returned error: {res.get('content')}")
        sc = res.get("structuredContent")
        if isinstance(sc, dict):
            return sc
        content = res.get("content")
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and isinstance(first.get("text"), str):
                try:
                    parsed = json.loads(first["text"])
                    if isinstance(parsed, dict):
                        return parsed
                except ValueError:
                    return {"text": first["text"]}
        return res


class McpStreamableBackend:
    """EvaluationBackend adapter evaluating any Document v5 MCP (`2025-11-25`) server."""

    def __init__(
        self,
        client: McpStreamableClient,
        *,
        target_lang: str = "en",
        poll_interval_seconds: float = 1.0,
        max_poll_attempts: int = 120,
    ) -> None:
        self._client = client
        self._target_lang = target_lang
        self._poll_interval = poll_interval_seconds
        self._max_poll_attempts = max_poll_attempts

    @property
    def backend_name(self) -> str:
        return f"mcp:{self._client.mcp_url}"

    def predict_page(
        self,
        gt_doc: DocumentV5,
        source_image_path: Any | None,
    ) -> PagePrediction:
        try:
            submit_args: dict[str, Any] = {
                "page_id": gt_doc.page_id,
                "source_lang": gt_doc.source_lang,
                "target_lang": self._target_lang,
            }
            if gt_doc.glossary:
                submit_args["glossary"] = [g.model_dump() for g in gt_doc.glossary]
            if source_image_path is not None and hasattr(source_image_path, "read_bytes"):
                raw_bytes = source_image_path.read_bytes()
                submit_args["image_base64"] = base64.b64encode(raw_bytes).decode("ascii")

            submitted = self._client.call_tool("submit_translation", submit_args)
            task_id = str(submitted.get("task_id") or "")
            if not task_id:
                return PagePrediction(
                    page_id=gt_doc.page_id,
                    status="mcp_error",
                    error_message="submit_translation response omitted task_id",
                )

            image_id = str(submitted.get("image_id") or gt_doc.page_id)
            task_status = str(submitted.get("status") or "pending").lower()
            attempts = 0
            while task_status not in ("completed", "succeeded", "failed", "error"):
                if attempts >= self._max_poll_attempts:
                    return PagePrediction(
                        page_id=gt_doc.page_id,
                        status="timeout",
                        error_message=f"MCP task '{task_id}' timed out after {attempts} polls",
                    )
                if self._poll_interval > 0:
                    time.sleep(self._poll_interval)
                task = self._client.call_tool("get_task", {"task_id": task_id})
                task_status = str(task.get("status") or "").lower()
                if task.get("image_id"):
                    image_id = str(task["image_id"])
                attempts += 1

            if task_status not in ("completed", "succeeded"):
                return PagePrediction(
                    page_id=gt_doc.page_id,
                    status="failed",
                    error_message=f"MCP task '{task_id}' settled with status='{task_status}'",
                )

            doc_payload = self._client.call_tool(
                "get_page_document", {"task_id": task_id, "image_id": image_id}
            )
            doc_obj = doc_payload.get("document", doc_payload)
            pred_doc = validate_document_v5(doc_obj)

            comp_rgb: np.ndarray | None = None
            asset = self._client.call_tool(
                "get_image_asset",
                {"task_id": task_id, "image_id": image_id, "variant": "translated"},
            )
            b64_img = asset.get("image_base64")
            if isinstance(b64_img, str) and b64_img:
                decoded = base64.b64decode(b64_img)
                with Image.open(BytesIO(decoded)) as img:
                    comp_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)

            return PagePrediction(
                page_id=gt_doc.page_id,
                status="ok",
                pred_doc=pred_doc,
                composited_rgb=comp_rgb,
            )
        except Exception as exc:
            return PagePrediction(
                page_id=gt_doc.page_id,
                status="mcp_error",
                error_message=str(exc),
            )
