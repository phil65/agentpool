"""Zed IDE storage provider - reads from ~/.local/share/zed/threads format."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from tracestore import zed

from agentpool_config.storage import ZedStorageConfig
from agentpool_storage.trace_provider import TraceInfo, TraceStorageProvider, Used


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from datetime import datetime

    import tracestore


class ZedStorageProvider(TraceStorageProvider):
    """Reads the threads of Zed's agent, zstd-compressed JSON in a SQLite database.

    Zed doesn't store what a message used (only the sum of a thread), when it was written,
    or why it ended.
    """

    tool = "zed"

    def __init__(self, config: ZedStorageConfig | None = None) -> None:
        """Initialize Zed storage provider.

        Args:
            config: Configuration for the provider
        """
        config = config or ZedStorageConfig()
        super().__init__(config)
        self.db_path = Path(config.path).expanduser()
        if not self.db_path.name.endswith(".db"):
            # If path is directory, add default db location
            self.db_path = self.db_path / "threads" / "threads.db"

    @override
    def _list(self, since: datetime | None) -> list[TraceInfo]:
        return [
            TraceInfo(
                id=thread.id,
                key=thread.id,
                title=thread.title,
                started_at=thread.created_at or thread.updated_at,
            )
            for thread in zed.threads(self.db_path, since=since)
        ]

    @override
    def _load(self, keys: Sequence[str], filters: dict[str, Any]) -> tracestore.Batch:
        return zed.read_many(self.db_path, keys, **filters)

    @override
    def _find(
        self, message_id: str, session_id: str | None
    ) -> tuple[str, tracestore.Message] | None:
        return zed.find_message(self.db_path, message_id, thread=session_id)

    @override
    def _used(self, since: datetime | None) -> Iterable[Used]:
        for row in zed.usage(self.db_path, since=since):
            yield Used(row.updated_at, row.model, row.message_count, row.usage)

    @override
    def _count(self) -> tuple[int, int]:
        rows = self._usage()
        return len(rows), sum(row.messages for row in rows)
