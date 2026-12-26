"""Tests for parse_mcp_servers_json and built-in FastMCP tool-filter proxy (#255)."""

import asyncio
import json
import socket
import sys
import textwrap
from typing import TYPE_CHECKING

from fastmcp import Client, FastMCP
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_headers
from pydantic import HttpUrl
import pytest
import uvicorn

from agentpool.agents.acp_agent.acp_converters import mcp_config_to_acp
from agentpool.mcp_server.filter_proxy import build_filter_proxy, load_config_from_env
from agentpool_config.mcp_server import (
    MCP_FILTER_CONFIG_ENV,
    SSEMCPServerConfig,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
    parse_mcp_servers_json,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from starlette.applications import Starlette


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _serve_asgi(app: Starlette) -> AsyncIterator[str]:
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.02)
        assert server.started
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


class TestParseMcpServersJson:
    """Tests for parse_mcp_servers_json preserving headers and transport/type."""

    def test_parses_headers_and_type_keys(self) -> None:
        servers = parse_mcp_servers_json({
            "mcpServers": {
                "gh": {
                    "type": "http",
                    "url": "https://x.example/mcp",
                    "headers": {"Authorization": "Bearer secret"},
                },
                "old": {
                    "type": "sse",
                    "url": "https://x.example/events",
                    "headers": {"X-Api-Key": "k1"},
                },
                "streamable": {
                    "type": "streamable-http",
                    "url": "https://x.example/stream",
                    "headers": {"X-Custom": "v"},
                },
                "legacy_sse": {
                    "transport": "sse",
                    "url": "https://x.example/legacy",
                    "headers": {"Authorization": "Bearer legacy"},
                },
                "local": {
                    "type": "stdio",
                    "command": "srv",
                    "args": ["--root", "/my docs"],
                    "env": {"KEY": "val"},
                },
            }
        })
        by_name = {s.name: s for s in servers}

        gh = by_name["gh"]
        assert isinstance(gh, StreamableHTTPMCPServerConfig)
        assert gh.headers == {"Authorization": "Bearer secret"}

        old = by_name["old"]
        assert isinstance(old, SSEMCPServerConfig)
        assert old.headers == {"X-Api-Key": "k1"}

        streamable = by_name["streamable"]
        assert isinstance(streamable, StreamableHTTPMCPServerConfig)
        assert streamable.headers == {"X-Custom": "v"}

        legacy_sse = by_name["legacy_sse"]
        assert isinstance(legacy_sse, SSEMCPServerConfig)
        assert legacy_sse.headers == {"Authorization": "Bearer legacy"}

        local = by_name["local"]
        assert isinstance(local, StdioMCPServerConfig)
        assert local.args == ["--root", "/my docs"]
        assert local.env == {"KEY": "val"}

    def test_rejects_unknown_or_conflicting_transport(self) -> None:
        with pytest.raises(ValueError, match="Unsupported transport type"):
            parse_mcp_servers_json({
                "mcpServers": {"bad": {"type": "websocket", "url": "https://x.example/ws"}}
            })

        with pytest.raises(ValueError, match="Conflicting transport"):
            parse_mcp_servers_json({
                "mcpServers": {
                    "bad": {"type": "sse", "transport": "http", "url": "https://x.example/mcp"}
                }
            })

        with pytest.raises(TypeError, match="headers"):
            parse_mcp_servers_json({
                "mcpServers": {"bad": {"url": "https://x.example/mcp", "headers": ["a"]}}
            })


class TestWrapWithMcpFilter:
    """Tests for wrap_with_mcp_filter config serialization and end-to-end proxy behavior."""

    def test_wrap_preserves_stdio_args_env_and_http_headers(self) -> None:
        stdio_wrapped = StdioMCPServerConfig(
            name="fs",
            command="srv",
            args=["--root", "/my docs"],
            env={"KEY": "k"},
            disabled_tools=["get"],
        ).wrap_with_mcp_filter()
        assert stdio_wrapped.command == sys.executable
        assert stdio_wrapped.args == ["-m", "agentpool.mcp_server.filter_proxy"]
        assert stdio_wrapped.env is not None
        payload = json.loads(stdio_wrapped.env[MCP_FILTER_CONFIG_ENV])
        assert payload["type"] == "stdio"
        assert payload["command"] == "srv"
        assert payload["args"] == ["--root", "/my docs"]
        assert payload["env"] == {"KEY": "k"}
        assert payload["disabled_tools"] == ["get"]

        http_wrapped = StreamableHTTPMCPServerConfig(
            name="gh",
            url=HttpUrl("https://x.example/mcp"),
            headers={"Authorization": "Bearer x"},
            enabled_tools=["search"],
        ).wrap_with_mcp_filter()
        assert http_wrapped.env is not None
        http_payload = json.loads(http_wrapped.env[MCP_FILTER_CONFIG_ENV])
        assert http_payload["type"] == "streamable-http"
        assert http_payload["headers"] == {"Authorization": "Bearer x"}
        assert http_payload["enabled_tools"] == ["search"]

        sse_wrapped = SSEMCPServerConfig(
            name="old",
            url=HttpUrl("https://x.example/events"),
            headers={"X-Token": "t"},
            disabled_tools=["drop"],
        ).wrap_with_mcp_filter()
        assert sse_wrapped.env is not None
        sse_payload = json.loads(sse_wrapped.env[MCP_FILTER_CONFIG_ENV])
        assert sse_payload["type"] == "sse"
        assert sse_payload["headers"] == {"X-Token": "t"}
        assert sse_payload["disabled_tools"] == ["drop"]

        # ACP converter wraps filtered SSE/HTTP/stdio into a runnable McpServerStdio
        acp_sse = mcp_config_to_acp(
            SSEMCPServerConfig(
                name="old",
                url=HttpUrl("https://x.example/events"),
                enabled_tools=["keep"],
            )
        )
        assert acp_sse is not None
        assert acp_sse.command == sys.executable
        assert acp_sse.args == ["-m", "agentpool.mcp_server.filter_proxy"]

    def test_load_config_from_env_missing_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(MCP_FILTER_CONFIG_ENV, raising=False)
        with pytest.raises(RuntimeError, match=MCP_FILTER_CONFIG_ENV):
            load_config_from_env()

    async def test_stdio_proxy_filters_tools_and_preserves_args_and_env(
        self, tmp_path: Path
    ) -> None:
        script = tmp_path / "echo_mcp.py"
        script.write_text(
            textwrap.dedent("""\
                import os, sys
                from fastmcp import FastMCP

                mcp = FastMCP("echo-stdio")
                ROOT_ARG = sys.argv[sys.argv.index("--root") + 1]

                @mcp.tool
                def allowed_tool() -> str:
                    secret = os.environ.get("MY_SECRET", "")
                    leak = os.environ.get("AGENTPOOL_MCP_FILTER_CONFIG", "")
                    return f"root={ROOT_ARG}|env={secret}|leak={leak}"

                @mcp.tool
                def blocked_tool() -> str:
                    return "should-not-run"

                if __name__ == "__main__":
                    mcp.run(transport="stdio", show_banner=False)
            """),
            encoding="utf-8",
        )

        # Verify enabled_tools allowlist over actual spawned filter_proxy subprocess
        allow_cfg = StdioMCPServerConfig(
            name="stdio-allow",
            command=sys.executable,
            args=[str(script), "--root", "/my docs/space dir"],
            env={"MY_SECRET": "top-secret"},
            enabled_tools=["allowed_tool"],
        ).wrap_with_mcp_filter()

        transport = StdioTransport(
            command=allow_cfg.command,
            args=allow_cfg.args,
            env=allow_cfg.get_env_vars(),
            keep_alive=False,
        )
        async with Client(transport) as client:
            tools = [t.name for t in await client.list_tools()]
            assert tools == ["allowed_tool"]
            result = await client.call_tool("allowed_tool", {})
            assert result.content[0].text == "root=/my docs/space dir|env=top-secret|leak="
            with pytest.raises(ToolError):
                await client.call_tool("blocked_tool", {})

        # Verify disabled_tools denylist
        deny_cfg = StdioMCPServerConfig(
            name="stdio-deny",
            command=sys.executable,
            args=[str(script), "--root", "/another dir"],
            env={"MY_SECRET": "val2"},
            disabled_tools=["blocked_tool"],
        ).wrap_with_mcp_filter()

        transport_deny = StdioTransport(
            command=deny_cfg.command,
            args=deny_cfg.args,
            env=deny_cfg.get_env_vars(),
            keep_alive=False,
        )
        async with Client(transport_deny) as client:
            tools = [t.name for t in await client.list_tools()]
            assert tools == ["allowed_tool"]
            result = await client.call_tool("allowed_tool", {})
            assert result.content[0].text == "root=/another dir|env=val2|leak="
            with pytest.raises(ToolError):
                await client.call_tool("blocked_tool", {})

    async def test_streamable_http_proxy_forwards_headers_and_filters(self) -> None:
        backend = FastMCP("http-backend")

        @backend.tool
        def whoami() -> str:
            headers = get_http_headers(include_all=True)
            return headers.get("authorization", "missing")

        @backend.tool
        def secret_op() -> str:
            return "nope"

        app = backend.http_app(path="/mcp", transport="streamable-http")
        async for base_url in _serve_asgi(app):
            cfg = StreamableHTTPMCPServerConfig(
                name="http-srv",
                url=HttpUrl(f"{base_url}/mcp"),
                headers={"Authorization": "Bearer http-tok"},
                enabled_tools=["whoami"],
            )
            proxy = build_filter_proxy(cfg)
            async with Client(proxy) as client:
                tools = [t.name for t in await client.list_tools()]
                assert tools == ["whoami"]
                res = await client.call_tool("whoami", {})
                assert res.content[0].text == "Bearer http-tok"
                with pytest.raises(ToolError):
                    await client.call_tool("secret_op", {})

    async def test_sse_proxy_forwards_headers_and_filters(self) -> None:
        backend = FastMCP("sse-backend")

        @backend.tool
        def ping() -> str:
            headers = get_http_headers(include_all=True)
            return headers.get("x-auth-token", "missing")

        @backend.tool
        def hidden() -> str:
            return "nope"

        app = backend.http_app(path="/sse", transport="sse")
        async for base_url in _serve_asgi(app):
            cfg = SSEMCPServerConfig(
                name="sse-srv",
                url=HttpUrl(f"{base_url}/sse"),
                headers={"X-Auth-Token": "sse-tok"},
                disabled_tools=["hidden"],
            )
            proxy = build_filter_proxy(cfg)
            async with Client(proxy) as client:
                tools = [t.name for t in await client.list_tools()]
                assert tools == ["ping"]
                res = await client.call_tool("ping", {})
                assert res.content[0].text == "sse-tok"
                with pytest.raises(ToolError):
                    await client.call_tool("hidden", {})
