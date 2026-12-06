"""Semantic search over the MCP registry, backed by `mcp-registry-index`.

By default `ServerIndex.load()` fetches and ETag-caches the daily curated snapshot
(`servers.json` + precomputed `int8` `potion-256` embeddings) from
`https://phil65.github.io/mcp-registry-index` into the local user cache directory,
falling back to the cached copy offline. Queries are embedded locally in <1 ms with
`model2vec` (`minishlab/potion-base-8M`), ranked by cosine similarity plus name-match
and registry quality boosts.
"""

from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import NDArray


DEFAULT_INDEX_BASE_URL = "https://phil65.github.io/mcp-registry-index"
"""Daily static CDN snapshot published by phil65/mcp-registry-index."""

DEFAULT_MAX_AGE_SECONDS = 24 * 60 * 60
"""How old the local cache may get before checking `meta.json` with `If-None-Match`."""

_HTTP_NOT_MODIFIED = 304

MODEL_ID = "minishlab/potion-base-8M"
"""The model2vec model matching `vectors-potion-256.i8.bin`."""

VECTOR_KEY = "potion-256"
"""Vector model key inside `meta.json`."""

NAME_MATCH_BOOST = 0.1
"""Added to a server's similarity for each query word found in its name."""

QUALITY_BOOST = 0.015
"""Small quality nudge (verified domain, icon, repo, title) for tie-breaking."""

NAMESPACE_WORD_MAX_SHARE = 0.005
"""Namespace words used by more servers than this share are hosting or publisher noise.

What remains is mostly the vendor of official servers (`com.stripe/mcp`, `com.notion/mcp`),
while `io`, `github`, `com` or a publisher with thousands of servers don't count as a match.
"""

_GENERIC_NAME_WORDS = frozenset({"mcp", "server"})
_QUERY_STOPWORDS = frozenset({
    "a",
    "an",
    "and",
    "for",
    "in",
    "mcp",
    "me",
    "my",
    "of",
    "on",
    "server",
    "the",
    "to",
    "with",
})


def default_cache_dir() -> Path:
    """Return the local cache directory for `mcp-registry-index` snapshots."""
    if env_dir := os.environ.get("AGENTPOOL_MCP_INDEX_DIR"):
        return Path(env_dir)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "agentpool" / "mcp-registry-index"


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _http_get(
    url: str,
    *,
    etag: str | None = None,
    timeout: float = 30.0,
) -> tuple[int, bytes, str | None]:
    headers = {"Accept": "application/json, application/octet-stream", "User-Agent": "agentpool"}
    if etag:
        headers["If-None-Match"] = etag
    req = Request(url, headers=headers)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read(), resp.headers.get("ETag")
    except HTTPError as err:
        if err.code == _HTTP_NOT_MODIFIED:
            return _HTTP_NOT_MODIFIED, b"", etag
        raise


def _sync_remote_snapshot(
    cache_dir: Path,
    base_url: str,
    *,
    max_age_seconds: float = DEFAULT_MAX_AGE_SECONDS,
    force: bool = False,
) -> tuple[Path, Path | None]:
    """Download/refresh `meta.json`, `servers.json`, and `vectors-potion-256.i8.bin` via ETag."""
    base = base_url.rstrip("/")
    meta_path = cache_dir / "meta.json"
    servers_path = cache_dir / "servers.json"
    etag_path = cache_dir / "meta.etag"
    checked_path = cache_dir / "checked_at"

    def _existing_vector_path() -> Path | None:
        if not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            vec_info = (meta.get("vectors") or {}).get(VECTOR_KEY)
            if vec_info and (vp := cache_dir / str(vec_info["file"])).exists():
                return vp
        except Exception:  # noqa: BLE001
            return None
        return None

    has_cache = meta_path.exists() and servers_path.exists()
    if has_cache and not force and checked_path.exists():
        try:
            age = time.time() - float(checked_path.read_text(encoding="utf-8").strip())
            if age < max_age_seconds:
                return servers_path, _existing_vector_path()
        except ValueError:
            pass

    etag = (
        etag_path.read_text(encoding="utf-8").strip() if etag_path.exists() and has_cache else None
    )
    try:
        status, meta_bytes, new_etag = _http_get(f"{base}/meta.json", etag=etag)
        if status == _HTTP_NOT_MODIFIED and has_cache:
            _atomic_write_bytes(checked_path, f"{time.time()}\n".encode())
            return servers_path, _existing_vector_path()

        meta = json.loads(meta_bytes.decode("utf-8"))
        servers_file = str(meta.get("serversFile") or "servers.json")
        _, servers_bytes, _ = _http_get(f"{base}/{servers_file}")

        vec_path: Path | None = None
        vec_info = (meta.get("vectors") or {}).get(VECTOR_KEY)
        if vec_info and vec_info.get("file"):
            vec_file = str(vec_info["file"])
            _, vec_bytes, _ = _http_get(f"{base}/{vec_file}")
            vec_path = cache_dir / vec_file
            _atomic_write_bytes(vec_path, vec_bytes)

        _atomic_write_bytes(servers_path, servers_bytes)
        _atomic_write_bytes(meta_path, meta_bytes)
        if new_etag:
            _atomic_write_bytes(etag_path, f"{new_etag}\n".encode())
        _atomic_write_bytes(checked_path, f"{time.time()}\n".encode())
    except OSError, URLError, HTTPError:
        if has_cache:
            return servers_path, _existing_vector_path()
        raise
    else:
        return servers_path, vec_path


class Embedder(Protocol):
    """What the index needs from an embedding model (model2vec's `StaticModel` is one)."""

    def encode(self, sentences: Sequence[str]) -> NDArray[np.float32]:
        """Embed sentences, one row per sentence."""
        ...


@dataclass(frozen=True, slots=True)
class IndexedServer:
    """A registry server as stored in the search index."""

    name: str
    description: str
    version: str
    remote_types: str
    """Comma-separated remote transports (`sse`, `streamable-http`, ...)."""

    title: str = ""
    quality: float = 0.0

    @property
    def search_text(self) -> str:
        """What is embedded: name, description and title."""
        return " ".join(part for part in (self.name, self.description, self.title) if part)


class ServerIndex:
    """Ranks registry servers by how well they match a query."""

    def __init__(
        self,
        servers: Sequence[IndexedServer],
        vectors: NDArray[np.float32],
        embedder: Embedder,
    ) -> None:
        """Create the index.

        Args:
            servers: The indexed servers
            vectors: Their normalized embeddings, one row per server
            embedder: The model the vectors were made with, to embed queries
        """
        if len(servers) != len(vectors):
            msg = f"{len(servers)} servers but {len(vectors)} vectors"
            raise ValueError(msg)
        self._servers = list(servers)
        self._vectors = vectors
        self._embedder = embedder
        self._qualities = np.array([s.quality for s in self._servers], dtype=np.float32)
        if self._servers:
            namespaces, _, ids = zip(*(s.name.rpartition("/") for s in servers), strict=True)
            namespace_words = [_words(namespace) for namespace in namespaces]
            counts = Counter(word for words in namespace_words for word in words)
            limit = NAMESPACE_WORD_MAX_SHARE * len(servers)
            common = {word for word, count in counts.items() if count > limit}
            self._name_words = [
                (_words(id_) - _GENERIC_NAME_WORDS) | (words - common)
                for id_, words in zip(ids, namespace_words, strict=True)
            ]
        else:
            self._name_words = []

    @classmethod
    def from_servers(cls, servers: Sequence[IndexedServer], embedder: Embedder) -> ServerIndex:
        """Index servers by embedding them.

        Args:
            servers: The servers to index
            embedder: The model embedding servers and queries
        """
        if not servers:
            return cls([], np.zeros((0, 1), dtype=np.float32), embedder)
        vectors = embedder.encode([server.search_text for server in servers]).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return cls(servers, vectors / np.where(norms == 0, 1, norms), embedder)

    @classmethod
    def _load_json_snapshot(
        cls,
        servers_path: Path,
        vectors_path: Path | None,
        embedder: Embedder,
        *,
        remote_only: bool = True,
    ) -> ServerIndex:
        payload: dict[str, Any] = json.loads(servers_path.read_text(encoding="utf-8"))
        entries = payload.get("entries", [])

        selected_indices: list[int] = []
        servers: list[IndexedServer] = []
        for idx, entry in enumerate(entries):
            if remote_only and not entry.get("hasRemote"):
                continue
            raw_server = entry.get("server") or {}
            remote_types = ",".join(entry.get("remoteTypes") or [])
            selected_indices.append(idx)
            servers.append(
                IndexedServer(
                    name=str(entry.get("name", "")),
                    description=str(entry.get("description", "")),
                    version=str(raw_server.get("version") or ""),
                    remote_types=remote_types,
                    title=str(entry.get("title") or ""),
                    quality=float(entry.get("quality") or 0.0),
                )
            )

        if vectors_path and vectors_path.exists() and entries:
            raw_bytes = vectors_path.read_bytes()
            dims = len(raw_bytes) // len(entries)
            if dims > 0 and dims * len(entries) == len(raw_bytes):
                full_mat = np.frombuffer(raw_bytes, dtype=np.int8).reshape(len(entries), dims)
                subset = full_mat[selected_indices].astype(np.float32) / np.float32(127.0)
                return cls(servers, subset, embedder)

        return cls.from_servers(servers, embedder)

    @classmethod
    def load(
        cls,
        path: Path | None = None,
        embedder: Embedder | None = None,
        *,
        base_url: str | None = None,
        cache_dir: Path | None = None,
        remote_only: bool = True,
    ) -> ServerIndex:
        """Load the MCP registry index.

        When `path` is omitted, downloads and ETag-caches the daily `mcp-registry-index`
        snapshot (with precomputed `potion-256` vectors) from GitHub Pages.
        When `path` is given, loads from that local `.json` or `.npz` file.

        Args:
            path: Optional local `.json` or `.npz` index file
            embedder: The embedding model; by default `MODEL_ID` is loaded
            base_url: Override remote `mcp-registry-index` base URL
            cache_dir: Override local cache directory
            remote_only: Keep only servers with connectable remote HTTP/SSE endpoints

        Raises:
            FileNotFoundError: When an explicit `path` does not exist
        """
        if embedder is None:
            from model2vec import StaticModel

            embedder = StaticModel.from_pretrained(MODEL_ID)

        if path is None:
            url = base_url or os.environ.get("AGENTPOOL_MCP_INDEX_URL") or DEFAULT_INDEX_BASE_URL
            cdir = cache_dir or default_cache_dir()
            servers_path, vec_path = _sync_remote_snapshot(cdir, url)
            return cls._load_json_snapshot(
                servers_path,
                vec_path,
                embedder,
                remote_only=remote_only,
            )

        if not path.exists():
            msg = f"MCP registry index not found at {path}"
            raise FileNotFoundError(msg)

        if path.suffix == ".json":
            sibling_vec = path.parent / "vectors-potion-256.i8.bin"
            return cls._load_json_snapshot(
                path,
                sibling_vec if sibling_vec.exists() else None,
                embedder,
                remote_only=remote_only,
            )

        with np.load(path) as data:
            servers = [
                IndexedServer(
                    name=str(name),
                    description=str(description),
                    version=str(version),
                    remote_types=str(remote_types),
                    title=str(title),
                )
                for name, description, version, remote_types, title in zip(
                    data["names"],
                    data["descriptions"],
                    data["versions"],
                    data["remote_types"],
                    data["titles"],
                    strict=True,
                )
            ]
        return cls.from_servers(servers, embedder)

    def search(self, query: str) -> Iterator[IndexedServer]:
        """All servers, best match first.

        Args:
            query: What the servers should do, in plain words or names
        """
        if not self._servers:
            return
        query_vector = self._embedder.encode([query])[0].astype(np.float32)
        if norm := float(np.linalg.norm(query_vector)):
            query_vector /= norm
        scores = self._vectors @ query_vector
        if query_words := _words(query) - _QUERY_STOPWORDS:
            scores = scores + np.array(
                [NAME_MATCH_BOOST * len(query_words & words) for words in self._name_words],
                dtype=np.float32,
            )
        if np.any(self._qualities):
            scores = scores + self._qualities * np.float32(QUALITY_BOOST)
        for i in np.argsort(-scores, kind="stable"):
            yield self._servers[int(i)]
