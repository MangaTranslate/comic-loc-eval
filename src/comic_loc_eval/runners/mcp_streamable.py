"""Optional generic Streamable HTTP MCP (2025-11-25) runner for Document v5 localization servers."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import time
import uuid
from io import BytesIO
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from PIL import Image

from comic_loc_eval.docv5 import DocumentV5, validate_document_v5
from comic_loc_eval.runners.base import PagePrediction

MCP_PROTOCOL_VERSION = "2025-11-25"
MAX_MCP_RESPONSE_BYTES = 17 * 1024 * 1024  # 17 MiB bounded JSON/image cap matching /api/v3/mcp
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
_TERMINAL_TASK_STATUSES: frozenset[str] = frozenset(
    {
        "completed",
        "succeeded",
        "failed",
        "error",
        "partial",
        "partially_completed",
        "cancelled",
        "canceled",
    }
)


class McpClientError(RuntimeError):
    """Raised on MCP transport, protocol, or server-side JSON-RPC errors."""


def _parse_sse_jsonrpc(raw_bytes: bytes, *, expected_id: int) -> dict[str, Any]:
    """Parses a `text/event-stream` response body for a matching JSON-RPC 2.0 response object."""
    text = raw_bytes.decode("utf-8", errors="replace")
    last_obj: dict[str, Any] | None = None
    data_lines: list[str] = []

    def _flush() -> dict[str, Any] | None:
        if not data_lines:
            return None
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return None
        try:
            obj = json.loads(payload)
        except ValueError:
            return None
        return obj if isinstance(obj, dict) else None

    for line in text.splitlines():
        if line.startswith("data:"):
            # WHATWG SSE spec: strip at most ONE leading U+0020 space after "data:"
            after = line[5:]
            data_lines.append(after[1:] if after.startswith(" ") else after)
        elif not line.strip():
            obj = _flush()
            if obj is not None:
                if obj.get("id") == expected_id:
                    return obj
                last_obj = obj
    obj = _flush()
    if obj is not None:
        if obj.get("id") == expected_id:
            return obj
        last_obj = obj
    if last_obj is None:
        raise McpClientError("MCP text/event-stream response contained no JSON-RPC payload")
    return last_obj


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
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.05,
        client: httpx.Client | None = None,
    ) -> None:
        self.mcp_url = _validate_mcp_url(mcp_url)
        self._api_key = (api_key or "").strip() or None
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff = max(0.0, float(retry_backoff_seconds))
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

    def _post_bounded(self, payload: dict[str, Any], *, method: str) -> tuple[int, str, bytes]:
        """Executes a bounded streaming POST with transient retry on 429/502/503/504."""
        last_status = 0
        for attempt in range(self._max_retries + 1):
            try:
                with self._client.stream(
                    "POST", self.mcp_url, headers=self._headers(), json=payload
                ) as resp:
                    status = resp.status_code
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if status in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                        last_status = status
                        if self._retry_backoff > 0:
                            time.sleep(self._retry_backoff * (2**attempt))
                        continue
                    if status >= 400:
                        raise McpClientError(f"MCP server returned HTTP {status} for '{method}'")
                    buf = bytearray()
                    for chunk in resp.iter_bytes():
                        buf.extend(chunk)
                        if len(buf) > MAX_MCP_RESPONSE_BYTES:
                            raise McpClientError(
                                "MCP response exceeded maximum allowed byte size"
                            )
                    return status, ctype, bytes(buf)
            except McpClientError:
                raise
            except httpx.HTTPError as exc:
                if attempt < self._max_retries:
                    if self._retry_backoff > 0:
                        time.sleep(self._retry_backoff * (2**attempt))
                    continue
                raise McpClientError(
                    f"MCP transport error on '{method}': {type(exc).__name__}"
                ) from exc
        raise McpClientError(f"MCP server returned HTTP {last_status} for '{method}'")

    def put_presigned(
        self,
        url: str,
        *,
        data: bytes,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Uploads raw bytes directly to a presigned object-storage URL without any Authorization header."""
        cleaned_url = _validate_mcp_url(url)
        safe_headers = {
            k: v for k, v in (headers or {}).items() if k.lower() != "authorization"
        }
        req = self._client.build_request("PUT", cleaned_url, content=data, headers=safe_headers)
        req.headers.pop("authorization", None)
        try:
            resp = self._client.send(req, follow_redirects=False)
        except httpx.HTTPError as exc:
            raise McpClientError(
                f"Presigned PUT transport error: {type(exc).__name__}"
            ) from exc
        if resp.status_code >= 300:
            raise McpClientError(f"Presigned PUT returned HTTP {resp.status_code}")

    def get_presigned(self, url: str) -> bytes:
        """Downloads bounded bytes from a presigned download URL without any Authorization header."""
        cleaned_url = _validate_mcp_url(url)
        req = self._client.build_request("GET", cleaned_url)
        req.headers.pop("authorization", None)
        try:
            resp = self._client.send(req, stream=True, follow_redirects=False)
            try:
                if resp.status_code >= 300:
                    raise McpClientError(f"Presigned GET returned HTTP {resp.status_code}")
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > MAX_MCP_RESPONSE_BYTES:
                        raise McpClientError("Presigned GET exceeded maximum allowed byte size")
                return bytes(buf)
            finally:
                resp.close()
        except McpClientError:
            raise
        except httpx.HTTPError as exc:
            raise McpClientError(
                f"Presigned GET transport error: {type(exc).__name__}"
            ) from exc

    def send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Sends a JSON-RPC 2.0 notification (no `id` field, e.g., `notifications/initialized`)."""
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._post_bounded(payload, method=method)

    def rpc_call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id()
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        }
        _, ctype, raw_bytes = self._post_bounded(payload, method=method)
        if ctype.startswith("text/event-stream"):
            body = _parse_sse_jsonrpc(raw_bytes, expected_id=req_id)
        else:
            try:
                body = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise McpClientError(f"MCP server returned non-JSON body for '{method}'") from exc

        if not isinstance(body, dict):
            raise McpClientError("MCP JSON-RPC response must be a JSON object")
        if "error" in body and body["error"] is not None:
            err = body["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise McpClientError(f"MCP JSON-RPC error on '{method}': {msg}")
        if "id" not in body or body["id"] != req_id:
            raise McpClientError(
                f"MCP JSON-RPC id mismatch on '{method}': expected {req_id}, got {body.get('id')!r}"
            )
        result = body.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def initialize(self) -> dict[str, Any]:
        res = self.rpc_call(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "comic-loc-eval", "version": "0.1.0"},
            },
        )
        # Complete MCP 2025-11-25 handshake with notifications/initialized
        with contextlib.suppress(McpClientError):
            self.send_notification("notifications/initialized")
        return res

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


def _unwrap_data(payload: dict[str, Any]) -> dict[str, Any]:
    """Unwraps MCP `/api/v3/mcp` `{status, data: {...}}` envelopes while accepting flat dicts."""
    data = payload.get("data")
    return data if isinstance(data, dict) else payload


def _guess_content_type(path: Any) -> str:
    suffix = str(getattr(path, "suffix", ".png") or ".png").lower()
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


class McpStreamableBackend:
    """EvaluationBackend adapter evaluating any Document v5 MCP (`2025-11-25`) server.

    Implements the real `/api/v3/mcp` presigned direct-upload contract:
    `prepare_uploads` -> direct `PUT` to object storage (never sending Bearer PAT) ->
    `submit_translation` -> poll `get_task` -> `get_page_document` + `get_image_asset`.
    """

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

    def _decode_image_asset(self, asset: dict[str, Any]) -> np.ndarray | None:
        img_bytes: bytes | None = None
        content = asset.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("data"), str) and block["data"]:
                    img_bytes = base64.b64decode(block["data"])
                    break
        if img_bytes is None:
            data = _unwrap_data(asset)
            b64_img = data.get("image_base64")
            if isinstance(b64_img, str) and b64_img:
                img_bytes = base64.b64decode(b64_img)
            elif isinstance(data.get("download_url"), str) and data["download_url"]:
                img_bytes = self._client.get_presigned(data["download_url"])
        if img_bytes is None:
            return None
        with Image.open(BytesIO(img_bytes)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def predict_page(
        self,
        gt_doc: DocumentV5,
        source_image_path: Any | None,
    ) -> PagePrediction:
        try:
            submit_args: dict[str, Any] = {
                "target_language": self._target_lang,
                "translator": "auto",
                "text_direction": "auto",
            }
            if source_image_path is not None and hasattr(source_image_path, "read_bytes"):
                raw_bytes = source_image_path.read_bytes()
                filename = str(getattr(source_image_path, "name", f"{gt_doc.page_id}.png"))
                content_type = _guess_content_type(source_image_path)
                sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

                prep_raw = self._client.call_tool(
                    "prepare_uploads",
                    {
                        "idempotency_key": str(uuid.uuid4()),
                        "files": [
                            {
                                "filename": filename,
                                "content_type": content_type,
                                "size": len(raw_bytes),
                                "content_sha256": sha256_hex,
                            }
                        ],
                    },
                )
                prep = _unwrap_data(prep_raw)
                upload_id = str(prep.get("upload_id") or "")
                prep_files = prep.get("files")
                if not upload_id or not isinstance(prep_files, list) or not prep_files:
                    return PagePrediction(
                        page_id=gt_doc.page_id,
                        status="mcp_error",
                        error_message="prepare_uploads response omitted upload_id or files",
                    )
                file0 = prep_files[0]
                upload_intent = str(file0.get("upload_intent") or "")
                upload_info = file0.get("upload") or {}
                upload_url = str(upload_info.get("url") or "")
                upload_headers = dict(upload_info.get("headers") or {})
                if not upload_intent or not upload_url:
                    return PagePrediction(
                        page_id=gt_doc.page_id,
                        status="mcp_error",
                        error_message="prepare_uploads file entry omitted upload_intent or upload.url",
                    )
                self._client.put_presigned(upload_url, data=raw_bytes, headers=upload_headers)
                submit_args["upload_id"] = upload_id
                submit_args["files"] = [{"index": 0, "upload_intent": upload_intent}]
            else:
                submit_args["page_id"] = gt_doc.page_id

            if gt_doc.glossary:
                glossary_lines = [f"{g.source} => {g.target}" for g in gt_doc.glossary]
                submit_args["custom_prompt"] = "Glossary:\n" + "\n".join(glossary_lines)

            submitted_raw = self._client.call_tool("submit_translation", submit_args)
            submitted = _unwrap_data(submitted_raw)
            task_id = str(submitted.get("task_id") or "")
            if not task_id:
                return PagePrediction(
                    page_id=gt_doc.page_id,
                    status="mcp_error",
                    error_message="submit_translation response omitted task_id",
                )

            batch_id = str(submitted.get("batch_id") or "")
            image_id = str(submitted.get("image_id") or gt_doc.page_id)
            task_status = str(submitted.get("status") or "pending").lower()
            item_status: str | None = None
            attempts = 0
            while task_status not in _TERMINAL_TASK_STATUSES:
                if attempts >= self._max_poll_attempts:
                    return PagePrediction(
                        page_id=gt_doc.page_id,
                        status="timeout",
                        error_message=f"MCP task '{task_id}' timed out after {attempts} polls",
                    )
                if self._poll_interval > 0:
                    time.sleep(self._poll_interval)
                task_raw = self._client.call_tool("get_task", {"task_id": task_id})
                task = _unwrap_data(task_raw)
                task_status = str(task.get("status") or "").lower()
                items = task.get("items") or task.get("images")
                if isinstance(items, list) and items and isinstance(items[0], dict):
                    first_item = items[0]
                    if first_item.get("image_id"):
                        image_id = str(first_item["image_id"])
                    if first_item.get("batch_id"):
                        batch_id = str(first_item["batch_id"])
                    if first_item.get("status"):
                        item_status = str(first_item["status"]).lower()
                elif task.get("image_id"):
                    image_id = str(task["image_id"])
                if task.get("batch_id") and not batch_id:
                    batch_id = str(task["batch_id"])
                attempts += 1

            if task_status not in ("completed", "succeeded") or item_status in ("failed", "error"):
                return PagePrediction(
                    page_id=gt_doc.page_id,
                    status="failed",
                    error_message=(
                        f"MCP task '{task_id}' settled with status='{task_status}'"
                        + (f", item_status='{item_status}'" if item_status else "")
                    ),
                )

            doc_task_id = batch_id or task_id
            doc_raw = self._client.call_tool(
                "get_page_document", {"task_id": doc_task_id, "image_id": image_id}
            )
            doc_data = _unwrap_data(doc_raw)
            doc_obj = doc_data.get("document", doc_data)
            pred_doc = validate_document_v5(doc_obj)

            asset_raw = self._client.call_tool(
                "get_image_asset",
                {"task_id": doc_task_id, "image_id": image_id, "role": "translated"},
            )
            comp_rgb = self._decode_image_asset(asset_raw)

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
