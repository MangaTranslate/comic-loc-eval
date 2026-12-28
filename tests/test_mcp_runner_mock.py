"""Offline mocked JSON-RPC 2.0 Streamable HTTP MCP (2025-11-25) runner tests (zero network)."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from comic_loc_eval.runners.local_dir import evaluate_backend
from comic_loc_eval.runners.mcp_streamable import (
    MCP_PROTOCOL_VERSION,
    McpClientError,
    McpStreamableBackend,
    McpStreamableClient,
)
from tests.conftest import make_sample_docv5_dict, make_synthetic_manga_page


def _encode_png_b64(arr: np.ndarray) -> str:
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_mcp_streamable_client_and_backend_mock_roundtrip(tmp_path: Path) -> None:
    plate = make_synthetic_manga_page()
    comp = plate.copy()
    comp[24:66, 24:76] = np.array([255, 255, 255], dtype=np.uint8)
    gt_doc = make_sample_docv5_dict(page_id="mcp_plate_01", work_id="work_mcp")

    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    (gt_dir / "mcp_plate_01.json").write_text(json.dumps(gt_doc), encoding="utf-8")
    Image.fromarray(plate, mode="RGB").save(gt_dir / "mcp_plate_01.png", format="PNG")

    poll_counter = {"n": 0}
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        body = json.loads(request.content.decode("utf-8"))
        req_id = body.get("id")
        method = body["method"]
        params = body.get("params", {})

        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "initialize":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"protocolVersion": MCP_PROTOCOL_VERSION},
                },
            )
        if method == "tools/list":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {"name": "submit_translation"},
                            {"name": "get_task"},
                            {"name": "get_page_document"},
                            {"name": "get_image_asset"},
                        ]
                    },
                },
            )
        if method == "tools/call":
            tname = params["name"]
            if tname == "submit_translation":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "structuredContent": {
                                "task_id": "tsk_mock_01",
                                "image_id": "img_mock_01",
                                "status": "processing",
                            }
                        },
                    },
                )
            if tname == "get_task":
                poll_counter["n"] += 1
                status = "completed" if poll_counter["n"] >= 2 else "processing"
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "structuredContent": {
                                "task_id": "tsk_mock_01",
                                "image_id": "img_mock_01",
                                "status": status,
                            }
                        },
                    },
                )
            if tname == "get_page_document":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"structuredContent": {"document": gt_doc}},
                    },
                )
            if tname == "get_image_asset":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "structuredContent": {"image_base64": _encode_png_b64(comp)}
                        },
                    },
                )
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "not found"}},
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    with McpStreamableClient(
        "https://mcp.example.test/api/v3/mcp",
        api_key="test_secret_api_key_never_logged",
        client=mock_http,
    ) as client:
        assert "test_secret_api_key_never_logged" not in repr(client)
        init = client.initialize()
        assert init["protocolVersion"] == MCP_PROTOCOL_VERSION
        tools = client.list_tools()
        assert "submit_translation" in tools

        backend = McpStreamableBackend(client, target_lang="en", poll_interval_seconds=0.0)
        report = evaluate_backend(gt_dir, backend, gt_images_dir=gt_dir)

    assert report.total_pages == 1
    assert report.evaluated_pages == 1
    assert report.summary["zero_edit_acceptance_rate"] == 1.0
    assert report.summary["mean_unmasked_bit_exact_ratio"] == 1.0
    assert all(h.get("mcp-protocol-version") == MCP_PROTOCOL_VERSION for h in seen_headers)


def test_mcp_client_handles_errors_and_invalid_url() -> None:
    with pytest.raises(ValueError, match="http"):
        McpStreamableClient("ftp://invalid.example/mcp")
    with pytest.raises(ValueError, match="userinfo"):
        McpStreamableClient("https://user:secret@mcp.example.test/api/v3/mcp")

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    with (
        McpStreamableClient(
            "https://mcp.example.test/api/v3/mcp",
            client=httpx.Client(transport=httpx.MockTransport(err_handler)),
        ) as client,
        pytest.raises(McpClientError, match="HTTP 503"),
    ):
        client.initialize()

    # Tool error, JSON-RPC error, text-JSON fallback, and timeout / failed task settlement
    def edge_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        req_id = body["id"]
        method = body["method"]
        params = body.get("params", {})
        if method == "tools/call":
            tname = params["name"]
            if tname == "text_json_tool":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": '{"ok": true}'}]},
                    },
                )
            if tname == "err_tool":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"isError": True, "content": [{"text": "boom"}]},
                    },
                )
            if tname == "submit_translation":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"structuredContent": {"task_id": "tsk_fail", "status": "failed"}},
                    },
                )
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "rpc fail"}},
        )

    with McpStreamableClient(
        "https://mcp.example.test/api/v3/mcp",
        client=httpx.Client(transport=httpx.MockTransport(edge_handler)),
    ) as client:
        assert client.call_tool("text_json_tool", {}) == {"ok": True}
        with pytest.raises(McpClientError, match="returned error"):
            client.call_tool("err_tool", {})
        with pytest.raises(McpClientError, match="rpc fail"):
            client.rpc_call("unknown/method", {})

        backend = McpStreamableBackend(client, poll_interval_seconds=0.0, max_poll_attempts=1)
        from comic_loc_eval.docv5 import validate_document_v5

        gt = validate_document_v5(make_sample_docv5_dict(page_id="p_fail"))
        pred = backend.predict_page(gt, None)
        assert pred.status == "failed"


def test_mcp_client_sse_parsing_retry_and_id_validation() -> None:
    calls = {"n": 0}

    def sse_and_retry_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body["method"]
        req_id = body.get("id")
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "initialize":
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503, text="retry me")
            sse_payload = (
                f'event: message\ndata: {{"jsonrpc":"2.0","id":{req_id},'
                f'"result":{{"protocolVersion":"{MCP_PROTOCOL_VERSION}"}}}}\n\n'
            )
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=sse_payload)
        if method == "bad_id":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 9999, "result": {}})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}})

    with McpStreamableClient(
        "https://mcp.example.test/api/v3/mcp",
        max_retries=2,
        retry_backoff_seconds=0.0,
        client=httpx.Client(transport=httpx.MockTransport(sse_and_retry_handler)),
    ) as client:
        res = client.initialize()
        assert res["protocolVersion"] == MCP_PROTOCOL_VERSION
        assert calls["n"] == 2
        with pytest.raises(McpClientError, match="id mismatch"):
            client.rpc_call("bad_id")
