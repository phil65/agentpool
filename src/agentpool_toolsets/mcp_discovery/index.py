"""Semantic search over the MCP registry, with local static embeddings (model2vec).

The index (`data/mcp_servers.npz`, built by `scripts/build_mcp_registry_index.py`) holds the
metadata of every registry server the toolset can connect to (those with a remote endpoint).
Their names and descriptions are embedded when the index is loaded (static embeddings take a
fraction of a second for the whole registry), so the file ships no vectors and works with any
model. A query is ranked by cosine similarity, plus a small boost for query words that appear in
a server's name, so a product named in the query ("notion") finds its servers even when the
description is generic.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
from typing import TYPE_CHECKING, Protocol

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import NDArray


INDEX_PATH = Path(__file__).parent / "data" / "mcp_servers.npz"
"""The index shipped with the package."""

MODEL_ID = "minishlab/potion-base-8M"
"""The model2vec model that embeds servers and queries."""

NAME_MATCH_BOOST = 0.1
"""Added to a server's similarity for each query word found in its name."""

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


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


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
        namespaces, _, ids = zip(*(s.name.rpartition("/") for s in servers), strict=True)
        namespace_words = [_words(namespace) for namespace in namespaces]
        counts = Counter(word for words in namespace_words for word in words)
        limit = NAMESPACE_WORD_MAX_SHARE * len(servers)
        common = {word for word, count in counts.items() if count > limit}
        self._name_words = [
            (_words(id_) - _GENERIC_NAME_WORDS) | (words - common)
            for id_, words in zip(ids, namespace_words, strict=True)
        ]

    @classmethod
    def from_servers(cls, servers: Sequence[IndexedServer], embedder: Embedder) -> ServerIndex:
        """Index servers by embedding them.

        Args:
            servers: The servers to index
            embedder: The model embedding servers and queries
        """
        vectors = embedder.encode([server.search_text for server in servers]).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return cls(servers, vectors / np.where(norms == 0, 1, norms), embedder)

    @classmethod
    def load(cls, path: Path = INDEX_PATH, embedder: Embedder | None = None) -> ServerIndex:
        """Load an index file and embed its servers.

        Args:
            path: The `.npz` index
            embedder: The embedding model; by default `MODEL_ID` is loaded

        Raises:
            FileNotFoundError: The index file doesn't exist
        """
        if not path.exists():
            msg = f"MCP registry index not found at {path}. Run build_mcp_registry_index.py"
            raise FileNotFoundError(msg)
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
        if embedder is None:
            from model2vec import StaticModel

            embedder = StaticModel.from_pretrained(MODEL_ID)
        return cls.from_servers(servers, embedder)

    def search(self, query: str) -> Iterator[IndexedServer]:
        """All servers, best match first.

        Args:
            query: What the servers should do, in plain words or names
        """
        query_vector = self._embedder.encode([query])[0].astype(np.float32)
        if norm := float(np.linalg.norm(query_vector)):
            query_vector /= norm
        scores = self._vectors @ query_vector
        if query_words := _words(query) - _QUERY_STOPWORDS:
            scores = scores + np.array(
                [NAME_MATCH_BOOST * len(query_words & words) for words in self._name_words],
                dtype=np.float32,
            )
        for i in np.argsort(-scores, kind="stable"):
            yield self._servers[int(i)]
