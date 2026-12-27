"""OpenCode storage provider: reads the sessions of OpenCode 2 from its database."""

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from tracestore import opencode

from agentpool_config.storage import OpenCodeStorageConfig
from agentpool_storage.trace_provider import TraceInfo, TraceStorageProvider, Used


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import tracestore

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class OpenCodeStorageProvider(TraceStorageProvider):
    """Reads OpenCode's sessions from its SQLite database."""

    tool = "opencode"

    def __init__(self, config: OpenCodeStorageConfig | None = None) -> None:
        """Initialize OpenCode storage provider.

        Args:
            config: Configuration for the provider
        """
        config = config or OpenCodeStorageConfig()
        super().__init__(config)
        self.db_path = Path(config.path).expanduser()
        if self.db_path.suffix != ".db":
            self.db_path /= "opencode.db"

    @override
    def _list(self, since: datetime | None) -> list[TraceInfo]:
        return [
            TraceInfo(
                id=session.id,
                key=session.id,
                title=session.title,
                started_at=session.created_at,
                folders=(session.cwd,) if session.cwd else (),
            )
            for session in opencode.sessions(self.db_path, since=since)
        ]

    @override
    def _load(self, keys: Sequence[str], filters: dict[str, Any]) -> tracestore.Batch:
        return opencode.read_many(self.db_path, keys, **filters)

    @override
    def _find(
        self, message_id: str, session_id: str | None
    ) -> tuple[str, tracestore.Message] | None:
        found = opencode.find_message(self.db_path, message_id)
        return found if found and session_id in (None, found[0]) else None

    @override
    def _used(self, since: datetime | None) -> Iterable[Used]:
        for row in opencode.usage(self.db_path, since or EPOCH):
            hour = datetime.fromisoformat(f"{row.hour}:00:00+00:00")
            yield Used(hour, row.model, row.responses, row.usage)
