"""URL dependencies count as changed only when their content changed (#78.2)."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from agentpool_sync.resources import ResourceRegistry


if TYPE_CHECKING:
    from pathlib import Path


URL = "https://example.com/spec.md"


async def test_an_unchanged_resource_is_not_changed_after_a_refresh(tmp_path: Path) -> None:
    registry = ResourceRegistry(registry_file=tmp_path / "resources.yml")
    assert len(await registry.refresh([URL], fetcher=lambda url: "same content")) == 1
    after_first = datetime.now(UTC)

    assert await registry.refresh([URL], fetcher=lambda url: "same content") == []
    assert not registry.has_changed_since(URL, after_first)
    # Reloaded from disk it remembers when the content changed
    assert not ResourceRegistry(tmp_path / "resources.yml").has_changed_since(URL, after_first)

    assert len(await registry.refresh([URL], fetcher=lambda url: "new content")) == 1
    assert registry.has_changed_since(URL, after_first)
