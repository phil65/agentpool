"""Build the semantic search index of MCP registry servers for the MCP discovery toolset.

Fetches the latest version of every server from the official MCP registry and stores the
metadata of those the toolset can connect to (servers with a remote endpoint) in one `.npz`
file. No vectors: the index embeds the servers when it loads (see
`agentpool_toolsets.mcp_discovery.index`), which takes a fraction of a second.

Usage:
    uv run scripts/build_mcp_registry_index.py [--output PATH]
"""

import argparse
import asyncio
from pathlib import Path

import httpx2
import numpy as np
from pydantic import BaseModel

from agentpool_toolsets.mcp_discovery.index import INDEX_PATH, ServerIndex


REGISTRY_URL = "https://registry.modelcontextprotocol.io/v0/servers"
PAGE_ATTEMPTS = 5


class MCPServerRecord(BaseModel):
    """Record for a single MCP server in the index."""

    name: str
    description: str
    version: str
    title: str | None = None
    website_url: str | None = None
    has_remote: bool = False
    remote_types: list[str] = []
    package_types: list[str] = []
    repository_url: str | None = None


async def _get_page(client: httpx2.AsyncClient, params: dict[str, str]) -> dict:
    """Fetch one page, retrying dropped connections and server errors with backoff."""
    for attempt in range(PAGE_ATTEMPTS):
        try:
            response = await client.get(REGISTRY_URL, params=params)
            response.raise_for_status()
        except (httpx2.TransportError, httpx2.HTTPStatusError) as e:
            retryable = not isinstance(e, httpx2.HTTPStatusError) or e.response.status_code >= 500  # noqa: PLR2004
            if not retryable or attempt == PAGE_ATTEMPTS - 1:
                raise
            print(f"  Retrying page after {type(e).__name__} (attempt {attempt + 2})")
            await asyncio.sleep(2**attempt)
        else:
            return response.json()
    raise AssertionError  # unreachable: the last attempt returns or raises


async def fetch_all_servers(client: httpx2.AsyncClient) -> list[dict]:
    """Fetch all servers from registry with pagination."""
    all_servers = []
    cursor = None
    page = 0

    while True:
        # Only the latest version of each server, in the largest pages the registry allows
        params = {"limit": "100", "version": "latest"} | ({"cursor": cursor} if cursor else {})
        data = await _get_page(client, params)

        servers = data.get("servers", [])
        all_servers.extend(servers)

        page += 1
        print(f"  Page {page}: {len(servers)} servers (total: {len(all_servers)})")

        cursor = data.get("metadata", {}).get("nextCursor")
        if not cursor or not servers:
            break

    return all_servers


def parse_server(wrapper: dict) -> MCPServerRecord:
    """Parse a server wrapper into a record."""
    server = wrapper.get("server", {})

    # Extract remote types
    remotes = server.get("remotes", [])
    remote_types = [r.get("type", "") for r in remotes if r.get("type")]

    # Extract package types
    packages = server.get("packages", [])
    package_types = [p.get("registryType", "") for p in packages if p.get("registryType")]

    # Repository URL
    repo = server.get("repository", {})
    repo_url = repo.get("url") if repo else None

    return MCPServerRecord(
        name=server.get("name", ""),
        description=server.get("description", ""),
        version=server.get("version", ""),
        title=server.get("title"),
        website_url=server.get("websiteUrl"),
        has_remote=bool(remotes),
        remote_types=remote_types,
        package_types=package_types,
        repository_url=repo_url,
    )


async def main(output_path: Path) -> None:
    """Build the index."""
    print("Fetching MCP registry servers...")

    async with httpx2.AsyncClient(timeout=30.0) as client:
        raw_servers = await fetch_all_servers(client)

    print(f"\nParsing {len(raw_servers)} servers...")
    records = []
    seen_names = set()  # Deduplicate by name

    for wrapper in raw_servers:
        try:
            record = parse_server(wrapper)
            if record.name and record.name not in seen_names:
                seen_names.add(record.name)
                records.append(record)
        except Exception as e:  # noqa: BLE001
            print(f"  Warning: Failed to parse server: {e}")

    remote = [r for r in records if r.has_remote]
    print(f"Parsed {len(records)} unique servers, {len(remote)} with a remote endpoint")
    print("  (only those are indexed: the toolset can't run stdio servers)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        names=np.array([r.name for r in remote]),
        descriptions=np.array([r.description for r in remote]),
        versions=np.array([r.version for r in remote]),
        remote_types=np.array([",".join(r.remote_types) for r in remote]),
        titles=np.array([r.title or "" for r in remote]),
    )
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\nDone: {len(remote)} servers, {size_mb:.2f} MB")
    print(f"Written to {output_path}")

    print("\nTest search for 'github repository issues':")
    index = ServerIndex.load(output_path)
    for _, server in zip(range(3), index.search("github repository issues"), strict=False):
        print(f"  - {server.name}: {server.description[:60]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the MCP registry search index")
    parser.add_argument(
        "--output",
        type=Path,
        default=INDEX_PATH,
        help=f"Output path of the index (default: {INDEX_PATH})",
    )
    args = parser.parse_args()

    asyncio.run(main(args.output))
