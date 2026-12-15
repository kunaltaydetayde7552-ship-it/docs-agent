"""Tests for MCP smoke helper (SSE parsing)."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

MCP_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
sys.path.insert(0, str(MCP_DIR))

import smoke_tools  # noqa: E402


def test_parse_sse_json_from_data_lines():
    body = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"ok"}]}}\n\n'
    data = smoke_tools._parse_sse_json(body)
    assert data["result"]["content"][0]["text"] == "ok"


def test_parse_plain_json_body():
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})
    data = smoke_tools._parse_sse_json(body)
    assert data["result"]["ok"] is True


def _response_with_text(text: str) -> Mock:
    response = Mock()
    response.raise_for_status.return_value = None
    response.text = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "result": {"content": [{"type": "text", "text": text}]},
        }
    )
    return response


def test_tools_call_raises_on_search_failed_response():
    with patch.object(
        smoke_tools.requests,
        "post",
        return_value=_response_with_text("Search failed: Milvus unavailable"),
    ):
        with pytest.raises(RuntimeError, match="Search failed: Milvus unavailable"):
            smoke_tools.tools_call({}, "search_kubeflow_docs", {})


def test_tools_call_raises_on_search_rejected_response():
    with patch.object(
        smoke_tools.requests,
        "post",
        return_value=_response_with_text("Search rejected: query is too long"),
    ):
        with pytest.raises(RuntimeError, match="Search rejected: query is too long"):
            smoke_tools.tools_call({}, "search_kubeflow_docs", {})
