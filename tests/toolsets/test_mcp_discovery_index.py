"""Search over the MCP registry index (`agentpool_toolsets.mcp_discovery.index`)."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import numpy as np
import pytest

from agentpool.agents.context import AgentContext
from agentpool_toolsets.mcp_discovery.index import IndexedServer, ServerIndex
from agentpool_toolsets.mcp_discovery.toolset import MCPDiscoveryToolset


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray


# A toy embedding space: one axis per topic, a text points at the topics it mentions.
TOPICS = ["calendar", "database", "chat", "notes"]


class TopicEmbedder:
    """Embeds a text as the (unnormalized) count of the topic words it contains."""

    def encode(self, sentences: Sequence[str]) -> NDArray[np.float32]:
        return np.array(
            [[float(topic in text.lower()) for topic in TOPICS] for text in sentences],
            dtype=np.float32,
        )


def _server(name: str, description: str, remote: str = "streamable-http") -> IndexedServer:
    return IndexedServer(name, description, "1.0.0", remote)


SERVERS = [
    _server("io.example/gcal", "Manage calendar events"),
    _server("io.example/pg", "Query a database"),
    _server("io.example/notion-mcp", "Pages and a database for notes"),
    _server("io.example/slack", "Send chat messages", "sse"),
]


def _agent_ctx() -> AgentContext:
    agent_ctx = AsyncMock(spec=AgentContext)
    agent_ctx.events = AsyncMock()
    return agent_ctx


def _index(tmp_path: Path) -> ServerIndex:
    """Write SERVERS as an index file, the way the build script does, and load it."""
    path = tmp_path / "index.npz"
    np.savez_compressed(
        path,
        names=np.array([s.name for s in SERVERS]),
        descriptions=np.array([s.description for s in SERVERS]),
        versions=np.array([s.version for s in SERVERS]),
        remote_types=np.array([s.remote_types for s in SERVERS]),
        titles=np.array([s.title for s in SERVERS]),
    )
    return ServerIndex.load(path, embedder=TopicEmbedder())


def test_search_ranks_by_meaning(tmp_path: Path) -> None:
    results = list(_index(tmp_path).search("my calendar"))
    assert results[0] == SERVERS[0]
    assert len(results) == len(SERVERS)  # Everything, best first


def test_a_product_named_in_the_query_wins(tmp_path: Path) -> None:
    """The model knows nothing about `notion`: the name boost alone finds notion-mcp."""
    results = list(_index(tmp_path).search("notion"))
    assert results[0].name == "io.example/notion-mcp"


def test_the_name_boost_breaks_a_tie(tmp_path: Path) -> None:
    """Both servers mention a database; the one named in the query comes first."""
    index = _index(tmp_path)
    assert next(index.search("pg database")).name == "io.example/pg"


def test_index_round_trips_the_metadata(tmp_path: Path) -> None:
    assert next(_index(tmp_path).search("chat")) == SERVERS[3]


def test_a_vendor_namespace_counts_as_name() -> None:
    """`com.stripe/mcp` matches "stripe"; a namespace shared by most servers matches nothing."""
    filler = [_server(f"io.example/tool{i}", "Query a database") for i in range(300)]
    official = _server("com.stripe/mcp", "Query a database")
    index = ServerIndex.from_servers([*filler, official], TopicEmbedder())
    assert next(index.search("stripe")) == official
    assert next(index.search("example database")) == filler[0]  # No boost: ties keep order


def test_title_is_searched_too() -> None:
    server = IndexedServer("io.example/x", "Does things", "1.0.0", "sse", title="Team chat")
    index = ServerIndex.from_servers([*SERVERS[:3], server], TopicEmbedder())
    assert next(index.search("chat")) == server


def test_mismatched_rows_are_rejected() -> None:
    with pytest.raises(ValueError, match="4 servers but 1 vectors"):
        ServerIndex(SERVERS, np.zeros((1, len(TOPICS)), dtype=np.float32), TopicEmbedder())


def test_missing_index_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        ServerIndex.load(tmp_path / "missing.npz", embedder=TopicEmbedder())


def test_remote_cdn_load_with_int8_vectors_and_etag_cache(tmp_path: Path) -> None:
    """`ServerIndex.load()` fetches `mcp-registry-index` JSON + int8 vectors and caches via ETag."""
    entries = [
        {
            "name": "com.notion/mcp",
            "title": "Notion",
            "description": "Pages and a database for notes",
            "hasRemote": True,
            "remoteTypes": ["streamable-http"],
            "quality": 3.5,
            "server": {"version": "1.0.0"},
        },
        {
            "name": "io.example/local-only",
            "title": "Local",
            "description": "Stdio only",
            "hasRemote": False,
            "remoteTypes": [],
            "quality": 1.0,
            "server": {"version": "1.0.0"},
        },
        {
            "name": "io.example/gcal",
            "title": "Calendar",
            "description": "Manage calendar events",
            "hasRemote": True,
            "remoteTypes": ["sse"],
            "quality": 1.5,
            "server": {"version": "2.0.0"},
        },
    ]
    # 3 rows x 4 dims matching TopicEmbedder's TOPICS = ["calendar", "database", "chat", "notes"]
    vecs = np.array(
        [
            [0, 90, 0, 90],  # notion: database + notes
            [0, 0, 0, 0],  # local-only (filtered out)
            [127, 0, 0, 0],  # gcal: calendar
        ],
        dtype=np.int8,
    ).tobytes()
    meta = {
        "version": 1,
        "builtAt": "2026-12-06T16:00:00Z",
        "serversFile": "servers.json",
        "vectors": {
            "potion-256": {
                "file": "vectors-potion-256.i8.bin",
                "dimensions": 4,
                "dtype": "int8",
                "byteLength": len(vecs),
            }
        },
    }
    meta_bytes = json.dumps(meta).encode()
    servers_bytes = json.dumps({"version": 1, "entries": entries}).encode()
    hits = {"meta": 0, "servers": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/meta.json":
                hits["meta"] += 1
                if self.headers.get("If-None-Match") == '"v1"':
                    self.send_response(304)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("ETag", '"v1"')
                self.end_headers()
                self.wfile.write(meta_bytes)
            elif self.path == "/servers.json":
                hits["servers"] += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(servers_bytes)
            elif self.path == "/vectors-potion-256.i8.bin":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(vecs)
            else:
                self.send_response(404)
                self.end_headers()

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        cache_dir = tmp_path / "cache"
        idx = ServerIndex.load(
            embedder=TopicEmbedder(),
            base_url=f"http://127.0.0.1:{port}",
            cache_dir=cache_dir,
        )
        results = list(idx.search("calendar"))
        assert len(results) == 2  # local-only filtered out
        assert results[0].name == "io.example/gcal"
        assert hits == {"meta": 1, "servers": 1}

        # Second load uses local cache without hitting the server
        idx2 = ServerIndex.load(
            embedder=TopicEmbedder(),
            base_url=f"http://127.0.0.1:{port}",
            cache_dir=cache_dir,
        )
        assert next(idx2.search("notion")).name == "com.notion/mcp"
        assert hits == {"meta": 1, "servers": 1}
    finally:
        httpd.shutdown()
        httpd.server_close()


async def test_toolset_search_formats_and_filters(tmp_path: Path) -> None:
    toolset = MCPDiscoveryToolset(blocked_servers=["io.example/pg"])
    toolset._index = _index(tmp_path)
    result = await toolset.search_mcp_servers(_agent_ctx(), "database", max_results=2)

    assert "Found 2 MCP servers matching 'database'" in result
    assert "io.example/pg" not in result  # Blocked
    assert "**io.example/notion-mcp** (v1.0.0)" in result
    assert "Transports: streamable-http" in result


async def test_toolset_search_without_matches(tmp_path: Path) -> None:
    toolset = MCPDiscoveryToolset(allowed_servers=["io.example/unknown"])
    toolset._index = _index(tmp_path)
    result = await toolset.search_mcp_servers(_agent_ctx(), "calendar")
    assert result == "No MCP servers found matching 'calendar'"


@pytest.mark.integration
@pytest.mark.flaky(reruns=3, reruns_delay=10)  # downloads 85 MB
def test_remote_index_with_its_model() -> None:
    """The remote daily index loads with its model and finds things."""
    index = ServerIndex.load()
    top = [
        server.name
        for _, server in zip(range(5), index.search("send slack messages"), strict=False)
    ]
    assert any("slack" in name for name in top)
