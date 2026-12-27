"""Codex storage provider: reads the threads in ~/.codex, without a running Codex."""

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from tracestore import codex

from agentpool_config.storage import CodexStorageConfig
from agentpool_storage.trace_provider import TraceInfo, TraceStorageProvider, Used


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import tracestore

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _thread_id(rollout: Path) -> str:
    """The thread's ID in ``rollout-<time>-<thread ID>[_<rollout ID>].jsonl[.zst]``."""
    return rollout.name[len("rollout-2026-12-01T10-00-00-") :].partition(".")[0].partition("_")[0]


class CodexStorageProvider(TraceStorageProvider):
    """Reads Codex' threads from their files (``sessions/**/rollout-*.jsonl``).

    A turn is a prompt and an answer, with the IDs that Codex' server gives them
    (``<turn>-user``, ``<turn>-assistant``).
    """

    tool = "codex"

    def __init__(self, config: CodexStorageConfig | None = None) -> None:
        """Initialize Codex storage provider.

        Args:
            config: Configuration for the provider
        """
        config = config or CodexStorageConfig()
        super().__init__(config)
        self.home = Path(config.path).expanduser()

    def _paths(self, session_id: str | None = None) -> list[Path]:
        paths = codex.rollouts(self.home)
        return paths if session_id is None else [p for p in paths if _thread_id(p) == session_id]

    @override
    def _key(self, session_id: str) -> str | None:
        try:
            paths = self._paths(session_id)
        except OSError:
            return None
        return str(paths[0]) if paths else None

    @override
    def _list(self, since: datetime | None) -> list[TraceInfo]:
        return [
            TraceInfo(
                id=thread.id,
                key=str(thread.path),
                title=thread.title,
                started_at=thread.started_at,
                folders=(thread.cwd,) if thread.cwd else (),
            )
            for thread in codex.thread_infos(self._paths())
            if since is None or thread.updated_at is None or thread.updated_at >= since
        ]

    @override
    def _load(self, keys: Sequence[str], filters: dict[str, Any]) -> tracestore.Batch:
        return codex.read_many(keys, **filters)

    @override
    def _find(
        self, message_id: str, session_id: str | None
    ) -> tuple[str, tracestore.Message] | None:
        found = codex.find_message(self._paths(session_id), message_id)
        if found is None:
            return None
        path, message = found
        return _thread_id(path), message

    @override
    def _used(self, since: datetime | None) -> Iterable[Used]:
        for row in codex.usage(self._paths(), since or EPOCH):
            hour = datetime.fromisoformat(f"{row.hour}:00:00+00:00")
            yield Used(hour, row.model, row.responses, row.usage)
