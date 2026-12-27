"""Antigravity storage provider: the conversations Antigravity keeps on disk, read-only."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

from tracestore import antigravity

from agentpool.log import get_logger
from agentpool.utils.time_utils import get_now
from agentpool_config.storage import AntigravityStorageConfig
from agentpool_storage.trace_provider import TraceInfo, TraceStorageProvider, Used


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import tracestore

    from agentpool.messaging import ChatMessage
    from agentpool.sessions import SessionData


logger = get_logger(__name__)


class AntigravityStorageProvider(TraceStorageProvider):
    """The conversations of the Antigravity desktop app and the ``agy`` CLI (read-only).

    Lists them from Antigravity's index and reads the transcripts written next to each
    conversation. Needs neither a running app nor the Antigravity SDK.

    A session's id is the conversation's id (also its ``sdk_session_id``), its ``cwd`` the
    first workspace folder. A subagent's conversation has its parent's id as ``parent_id``.
    ``metadata["message_count"]`` counts steps, as ``get_session_counts`` does: the requests
    to the model and each of its answers. A message has all answers up to the next request.

    Conversations without a transcript (ones without steps, and ones of old Antigravity
    versions) are listed, without messages.
    """

    def __init__(self, config: AntigravityStorageConfig | None = None) -> None:
        """Initialize the Antigravity storage provider.

        Args:
            config: Antigravity storage configuration
        """
        self.config: AntigravityStorageConfig = config or AntigravityStorageConfig()
        super().__init__(self.config)
        self.tool = self.config.agent_name
        self.roots = [Path(path).expanduser() for path in self.config.paths]

    # --- Reading (blocking helpers, run in a thread) ----------------------------------

    def _all(self) -> list[tracestore.ConversationInfo]:
        """Every conversation, the last updated first."""
        conversations, errors = antigravity.conversations(self.roots)
        for path, error in errors:
            logger.warning("Failed to read Antigravity's index", path=path, error=error)
        return conversations

    def _listed(self, cwd: str | None = None) -> list[tracestore.ConversationInfo]:
        """The conversations to list."""
        return [
            c
            for c in self._all()
            if (self.config.include_subagents or not c.is_subagent)
            and (cwd is None or any(Path(folder) == Path(cwd) for folder in c.folders))
        ]

    @override
    def _list(self, since: datetime | None) -> list[TraceInfo]:
        return [
            info
            for c in self._listed()
            if (since is None or (c.updated_at and c.updated_at >= since))
            and (info := _trace_info(c)) is not None
        ]

    @override
    def _named(self, name: str) -> list[TraceInfo]:
        # A subagent's by its ID, listed or not
        conversation = antigravity.conversation(self.roots, name)
        if conversation is None:
            return super()._named(name)
        return [info] if (info := _trace_info(conversation)) is not None else []

    @override
    def _key(self, session_id: str) -> str | None:
        conversation = antigravity.conversation(self.roots, session_id)
        return str(conversation.transcript) if conversation and conversation.transcript else None

    @override
    def _load(self, keys: Sequence[str], filters: dict[str, Any]) -> tracestore.Batch:
        return antigravity.read_many(keys, **filters)

    @override
    def _find(
        self, message_id: str, session_id: str | None
    ) -> tuple[str, tracestore.Message] | None:
        found = antigravity.find_message(self.roots, message_id)
        return found if found and session_id in (None, found[0]) else None

    @override
    def _used(self, since: datetime | None) -> Iterable[Used]:
        # Subagents' tokens count whether or not their conversations are listed
        paths = [path for c in self._all() if (path := _scanned(c)) is not None]
        for row in antigravity.usage(paths, since or datetime(1970, 1, 1, tzinfo=UTC)):
            hour = datetime.fromisoformat(f"{row.hour}:00:00+00:00")
            yield Used(hour, row.model, row.responses, row.usage)

    @override
    def _count(self) -> tuple[int, int]:
        paths = [path for c in self._listed() if (path := _scanned(c)) is not None]
        counts = [scan.messages for scan in antigravity.scan(paths) if scan and scan.messages]
        return len(counts), sum(counts)

    def _session_data(
        self, conversations: Sequence[tracestore.ConversationInfo]
    ) -> list[SessionData]:
        from agentpool.sessions import SessionData

        paths = [path for c in conversations if (path := _scanned(c)) is not None]
        scans = dict(zip(paths, antigravity.scan(paths), strict=True))
        result: list[SessionData] = []
        for c in conversations:
            scan = scans.get(path) if (path := _scanned(c)) else None
            last_active = c.updated_at or (scan.updated_at if scan else None) or get_now()
            created_at = (scan.started_at if scan else None) or last_active
            metadata: dict[str, Any] = {
                "message_count": scan.messages if scan else 0,
                "step_count": c.steps or (scan.steps if scan else 0),
            }
            if c.title:
                metadata["title"] = c.title
            if len(c.folders) > 1:
                metadata["workspaces"] = c.folders
            if c.subagent:
                metadata["subagent"] = c.subagent
            data = SessionData(
                session_id=c.id,
                agent_name=self.tool,
                parent_id=c.parent_id,
                cwd=c.folders[0] if c.folders else None,
                agent_type="antigravity",
                sdk_session_id=c.id,
                created_at=min(created_at, last_active),
                last_active=last_active,
                metadata=metadata,
            )
            result.append(data)
        return result

    # --- Sessions ---------------------------------------------------------------------

    @override
    async def list_session_ids(
        self,
        pool_id: str | None = None,
        agent_name: str | None = None,
    ) -> list[str]:
        """The conversations' ids, the last modified first."""
        if agent_name not in (None, self.tool):
            return []
        return [conversation.id for conversation in await asyncio.to_thread(self._listed)]

    @override
    async def list_sessions(
        self,
        *,
        agent_name: str | None = None,
        cwd: str | None = None,
        limit: int | None = None,
    ) -> list[SessionData]:
        """The conversations as session data, the last modified first.

        Args:
            agent_name: Only if it is this provider's agent name
            cwd: Only conversations with this workspace folder
            limit: At most this many
        """
        if agent_name not in (None, self.tool):
            return []
        return await asyncio.to_thread(lambda: self._session_data(self._listed(cwd)[:limit]))

    @override
    async def load_session(self, session_id: str) -> SessionData | None:
        """The conversation as session data (a subagent's too, listed or not)."""

        def load() -> SessionData | None:
            conversation = antigravity.conversation(self.roots, session_id)
            return self._session_data([conversation])[0] if conversation else None

        return await asyncio.to_thread(load)

    @override
    async def get_session_title(self, session_id: str) -> str | None:
        """The conversation's title, else the start of its first request."""
        conversation = await asyncio.to_thread(antigravity.conversation, self.roots, session_id)
        return conversation.title if conversation else None

    @override
    async def get_message_ancestry(
        self, message_id: str, *, session_id: str | None = None
    ) -> list[ChatMessage[str]]:
        """The conversation's messages up to and including the message, oldest first."""
        messages = await self.get_session_messages(session_id or message_id.rpartition(":")[0])
        for position, message in enumerate(messages):
            if message.message_id == message_id:
                return messages[: position + 1]
        return []


def _scanned(conversation: tracestore.ConversationInfo) -> Path | None:
    """The transcript to count in: the short one if there is one."""
    return conversation.short_transcript or conversation.transcript


def _trace_info(conversation: tracestore.ConversationInfo) -> TraceInfo | None:
    """A conversation that has a transcript, for reading its messages."""
    if conversation.transcript is None:
        return None
    return TraceInfo(
        id=conversation.id,
        key=str(conversation.transcript),
        title=conversation.title,
        started_at=None,
        folders=tuple(conversation.folders),
    )
