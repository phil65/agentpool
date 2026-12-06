"""The registry client pages through the registry and looks servers up by name (#75)."""

import httpx2
import pytest

from agentpool.mcp_server.registries.official_registry_client import (
    NAME,
    MCPRegistryClient,
    MCPRegistryError,
)
from agentpool_toolsets.mcp_discovery.toolset import MCPDiscoveryToolset


def _wrapper(name: str) -> dict[str, object]:
    return {
        "server": {"name": name, "description": f"{name} server", "version": "1.0.0"},
        "_meta": {NAME: {"status": "active", "isLatest": True}},
    }


def _registry(requests: list[httpx2.Request]) -> httpx2.MockTransport:
    pages = {None: (["a.one/first"], "c1"), "c1": (["com.stripe/mcp"], None)}

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        path = request.url.raw_path.decode().partition("?")[0]  # Still percent-encoded
        if path == "/v0/servers":
            names, cursor = pages[request.url.params.get("cursor")]
            body = {"servers": [_wrapper(n) for n in names], "metadata": {"nextCursor": cursor}}
            return httpx2.Response(200, json=body)
        if path == "/v0/servers/com.stripe%2Fmcp/versions/latest":
            return httpx2.Response(200, json=_wrapper("com.stripe/mcp"))
        return httpx2.Response(404, json={"title": "Not Found"})

    return httpx2.MockTransport(handle)


def _client(requests: list[httpx2.Request]) -> MCPRegistryClient:
    client = MCPRegistryClient(base_url="https://registry.test")
    client.client = httpx2.AsyncClient(transport=_registry(requests))
    return client


async def test_listing_reads_every_page() -> None:
    """#75.3: servers past the first page are listed."""
    requests: list[httpx2.Request] = []
    async with _client(requests) as client:
        servers = await client.list_servers()
    assert [s.name for s in servers] == ["a.one/first", "com.stripe/mcp"]
    assert all(r.url.params.get("version") == "latest" for r in requests)


async def test_a_server_is_looked_up_by_name() -> None:
    """#75.3: a server on any page is found (one request, by its name)."""
    requests: list[httpx2.Request] = []
    async with _client(requests) as client:
        server = await client.get_server("com.stripe/mcp")
        with pytest.raises(MCPRegistryError, match="not found"):
            await client.get_server("no.such/server")
    assert server.name == "com.stripe/mcp"
    assert len(requests) == 2


async def test_discovery_connects_to_servers_past_the_first_page() -> None:
    """#75.3: discovery resolves a discovered server by name, not from page 1."""
    toolset = MCPDiscoveryToolset()
    toolset._registry = _client([])
    with pytest.raises(MCPRegistryError, match="remote"):  # Found; it has no remote endpoint
        await toolset._get_server_config("com.stripe/mcp")
    assert "com.stripe/mcp" in toolset._server_cache


def test_an_empty_allowlist_allows_no_server() -> None:
    """#75.8: ``allowed_servers=[]`` allows none instead of all."""
    toolset = MCPDiscoveryToolset(allowed_servers=[])
    assert not toolset._is_server_allowed("com.stripe/mcp")
    assert MCPDiscoveryToolset()._is_server_allowed("com.stripe/mcp")
