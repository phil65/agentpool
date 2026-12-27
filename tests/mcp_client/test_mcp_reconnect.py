"""A MCP server that fails or ends is asked, or started, again."""

import asyncio
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from fastmcp.exceptions import McpError
from mcp_types import METHOD_NOT_FOUND
import pytest

from agentpool.mcp_server.manager import MCPManager
from agentpool.resource_providers import mcp_provider
from agentpool.resource_providers.mcp_provider import MCPResourceProvider
from agentpool_config.mcp_server import StdioMCPServerConfig


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from agentpool.mcp_server.client import MCPClient

SERVER = Path(__file__).parent.parent / "mcp_server" / "crashing_server.py"
TIMEOUT = 60


@pytest.fixture
def broken(tmp_path: Path) -> Path:
    """While this file exists, the server doesn't start."""
    return tmp_path / "broken"


@pytest.fixture
def config(broken: Path) -> StdioMCPServerConfig:
    return StdioMCPServerConfig(name="x", command=sys.executable, args=[str(SERVER), str(broken)])


@pytest.fixture
async def provider(config: StdioMCPServerConfig) -> AsyncIterator[MCPResourceProvider]:
    async with asyncio.timeout(TIMEOUT), MCPResourceProvider(config, name="x") as provider:
        yield provider


async def _tools(provider: MCPResourceProvider) -> list[str]:
    return [tool.name for tool in await provider.get_tools()]


async def _crash(provider: MCPResourceProvider) -> None:
    with pytest.raises(RuntimeError, match="Connection closed"):
        await provider.client.call_tool("crash")


async def _until(provider: MCPResourceProvider, status: str) -> None:
    while provider.get_status().status != status:
        await asyncio.sleep(0.05)


def _fail(client: MCPClient, method: str, times: int) -> AsyncMock:
    """Let the first ``times`` requests of the client fail."""
    real = getattr(client._client, method)
    mock = AsyncMock(side_effect=[TimeoutError("too slow")] * times)

    async def request() -> Any:
        return await (mock() if mock.await_count < times else real())

    setattr(client._client, method, request)
    return mock


async def test_a_failed_list_is_asked_for_again(provider: MCPResourceProvider) -> None:
    _fail(provider.client, "list_tools", 1)
    assert await _tools(provider) == ["pid", "crash"]


async def test_a_list_that_keeps_failing_shows_in_the_status(provider: MCPResourceProvider) -> None:
    requests = _fail(provider.client, "list_tools", 2)
    _fail(provider.client, "list_prompts", 2)
    assert await _tools(provider) == []
    assert await provider.get_prompts() == []
    status = provider.get_status()
    assert (status.status, status.error) == ("failed", "Failed to list tools: too slow")
    assert await _tools(provider) == []
    assert requests.await_count == 2  # Not asked all the time

    for backoff in provider._listing.values():
        backoff.due = 0
    assert await _tools(provider) == ["pid", "crash"]
    assert [prompt.name for prompt in await provider.get_prompts()] == ["hello"]
    assert provider.get_status().status == "connected"


async def test_a_server_that_ends_is_started_again(provider: MCPResourceProvider) -> None:
    tools = await provider.get_tools()
    tools[1].enabled = False
    first = await provider.client.call_tool("pid")
    events: list[object] = []
    provider.tools_changed.connect(events.append)

    await _crash(provider)
    status = provider.get_status()
    assert (status.status, status.error) == ("failed", "Connection closed")

    assert [tool.enabled for tool in await provider.get_tools()] == [True, False]
    assert provider.get_status().status == "connected"
    assert await provider.client.call_tool("pid") != first
    assert events  # Who shows the tools to others gets the new ones, too


async def test_a_disabled_tool_stays_disabled(provider: MCPResourceProvider) -> None:
    """Also if nothing announced the change (a server without a change stream)."""
    tools = await provider.get_tools()
    tools[1].enabled = False
    await provider.refresh_tools_cache()
    assert [tool.enabled for tool in await provider.get_tools()] == [True, False]

    await provider.set_enabled(False)
    assert await _tools(provider) == []
    await provider.set_enabled(True)
    assert [tool.enabled for tool in await provider.get_tools()] == [True, False]


async def test_a_failing_subscriber_does_not_end_the_reconnecting(
    provider: MCPResourceProvider, broken: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(event: object) -> None:
        raise RuntimeError("the client is gone")

    monkeypatch.setattr(mcp_provider, "MAX_DELAY", 0.1)
    provider.tools_changed.connect(fail)
    broken.touch()
    await _crash(provider)
    assert await _tools(provider) == []
    broken.unlink()
    await _until(provider, "connected")
    assert await _tools(provider) == ["pid", "crash"]


async def test_connecting_again_goes_on_until_it_works(
    provider: MCPResourceProvider, broken: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_provider, "MAX_DELAY", 0.1)
    assert await _tools(provider) == ["pid", "crash"]
    broken.touch()
    await _crash(provider)
    assert await _tools(provider) == []
    assert provider.get_status().status == "failed"
    broken.unlink()
    await _until(provider, "connected")
    assert await _tools(provider) == ["pid", "crash"]


async def test_a_server_that_is_missing_at_the_start(
    config: StdioMCPServerConfig, broken: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_provider, "MAX_DELAY", 0.1)
    broken.touch()
    async with asyncio.timeout(TIMEOUT), MCPManager(servers=[config]) as manager:
        [provider] = manager.get_mcp_providers()
        assert provider.get_status().status == "failed"
        broken.unlink()
        await _until(provider, "connected")
        assert await _tools(provider) == ["pid", "crash"]


async def test_a_server_that_keeps_failing_is_tried_less_often(
    provider: MCPResourceProvider, broken: Path
) -> None:
    broken.touch()
    await _crash(provider)
    await provider.get_tools()
    backoff = provider._connecting
    delays = []
    for _ in range(12):
        backoff.failed(mcp_provider.time.monotonic())
        delays.append(backoff.delay)
    assert delays == sorted(delays)
    assert delays[-1] == mcp_provider.MAX_DELAY


@pytest.mark.parametrize("how", ["disable", "exit"])
async def test_nothing_is_started_after_the_end(
    config: StdioMCPServerConfig, broken: Path, how: str
) -> None:
    provider = MCPResourceProvider(config, name="x")
    async with asyncio.timeout(TIMEOUT), provider:
        broken.touch()
        await _crash(provider)
        assert await _tools(provider) == []
        recovery = provider._recovery
        assert recovery is not None
        if how == "disable":
            await provider.set_enabled(False)
            assert recovery.cancelled()
            assert await _tools(provider) == []
            assert provider._recovery is None
    assert recovery.cancelled()
    assert await _tools(provider) == []
    assert provider._recovery is None


async def test_a_list_the_server_does_not_have_is_empty(provider: MCPResourceProvider) -> None:
    error = McpError(code=METHOD_NOT_FOUND, message="Method not found")
    provider.client._client.list_prompts = requests = AsyncMock(side_effect=error)
    for _ in range(2):
        assert await provider.get_prompts() == []
    assert requests.await_count == 1
