"""Tests for Composio toolset."""

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any

import pytest


pytest.importorskip("composio")

from composio.core.models import _telemetry

from agentpool_toolsets.composio_toolset import ComposioTools


_SAMPLE_TOOL: dict[str, Any] = {
    "slug": "GITHUB_CREATE_ISSUE",
    "name": "Create issue",
    "description": "Create an issue",
    "human_description": "",
    "toolkit": {"slug": "github", "name": "GitHub", "logo": ""},
    "input_parameters": {
        "type": "object",
        "title": "R",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
    },
    "output_parameters": {"type": "object", "properties": {}},
    "no_auth": False,
    "tags": [],
    "scopes": [],
    "version": "20251027_00",
    "available_versions": ["20251027_00"],
    "is_deprecated": False,
    "deprecated": {},
}


@pytest.fixture
def composio_api(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Start a local HTTP stand-in for Composio's REST API."""
    state: dict[str, Any] = {
        "executed": [],
        "fail_listing": False,
        "fail_execute": False,
        "listing_time": 0,
    }

    class Handler(BaseHTTPRequestHandler):
        def reply(self) -> None:
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length).decode() if length else ""
            status = 200
            out: dict[str, Any]
            if "/execute/" in self.path:
                if state["fail_execute"]:
                    status = 500
                    out = {"error": {"message": "upstream boom"}}
                else:
                    state["executed"].append(json.loads(body))
                    out = {"data": {"number": 1}, "successful": True, "error": None, "log_id": "l"}
            elif self.path.split("?")[0].endswith("/GITHUB_CREATE_ISSUE"):
                out = _SAMPLE_TOOL
            elif state["fail_listing"]:
                time.sleep(state["listing_time"])
                status = 400
                out = {"error": {"message": "temporary listing error"}}
            else:
                out = {
                    "items": [_SAMPLE_TOOL],
                    "next_cursor": None,
                    "total_pages": 1,
                    "current_page": 1,
                    "total_items": 1,
                }
            data = json.dumps(out).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self.reply()

        def do_POST(self) -> None:
            self.reply()

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("COMPOSIO_BASE_URL", url)
    monkeypatch.delenv("COMPOSIO_TOOLKIT_VERSION_GITHUB", raising=False)
    monkeypatch.setattr(_telemetry, "METRIC_ENDPOINT", url)
    monkeypatch.setattr(_telemetry, "ERROR_ENDPOINT", url)
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()


async def test_execute_succeeds_without_toolkit_version_env(composio_api: dict[str, Any]) -> None:
    toolset = ComposioTools(user_id="user@example.com", toolsets=["github"], api_key="fake")
    tools = await toolset.get_tools()
    assert [t.name for t in tools] == ["GITHUB_CREATE_ISSUE"]

    result = tools[0].get_callable()(title="Bug")
    assert result["successful"] is True
    assert result["data"] == {"number": 1}
    assert len(composio_api["executed"]) == 1
    assert composio_api["executed"][0]["arguments"] == {"title": "Bug"}


async def test_execute_error_includes_exception_detail(composio_api: dict[str, Any]) -> None:
    composio_api["fail_execute"] = True
    toolset = ComposioTools(user_id="user@example.com", toolsets=["github"], api_key="fake")
    tools = await toolset.get_tools()

    result = tools[0].get_callable()(title="Bug")
    assert "error" in result
    assert "GITHUB_CREATE_ISSUE" in result["error"]
    assert result["error"] != "Failed to execute tool GITHUB_CREATE_ISSUE"


async def test_failed_listing_is_not_cached(composio_api: dict[str, Any]) -> None:
    composio_api["fail_listing"] = True
    toolset = ComposioTools(user_id="user@example.com", toolsets=["github"], api_key="fake")
    assert await toolset.get_tools() == []

    composio_api["fail_listing"] = False
    tools = await toolset.get_tools()
    assert [t.name for t in tools] == ["GITHUB_CREATE_ISSUE"]


async def test_listing_does_not_block_the_event_loop(composio_api: dict[str, Any]) -> None:
    """A failed listing is tried again with every call: others go on meanwhile."""
    composio_api.update(fail_listing=True, listing_time=0.5)
    toolset = ComposioTools(user_id="user@example.com", toolsets=["github"], api_key="fake")
    listing = asyncio.create_task(toolset.get_tools())
    await asyncio.sleep(0.05)
    assert not listing.done()
    assert await listing == []
