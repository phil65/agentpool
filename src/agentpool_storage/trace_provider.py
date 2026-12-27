"""Base for the histories of other tools that ``tracestore`` reads from disk."""

from abc import abstractmethod
import asyncio
from collections import defaultdict
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, override

from pydantic_ai import RunUsage

from agentpool.log import get_logger
from agentpool.messaging.spoken import mentions
from agentpool.utils.time_utils import get_now
from agentpool_storage.base import StorageProvider
from agentpool_storage.helpers import newest_messages
from agentpool_storage.models import ConversationData
from agentpool_storage.trace_messages import aware, run_usage, to_chat_message


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from datetime import datetime

    import tracestore

    from agentpool.messaging import ChatMessage
    from agentpool_config.session import SessionQuery
    from agentpool_storage.models import QueryFilters, StatsFilters

logger = get_logger(__name__)

SESSIONS_AT_ONCE = 32
"""Sessions read at once where a limit can end the search."""


@dataclass(frozen=True, kw_only=True)
class TraceInfo:
    """What a list of sessions says about one."""

    id: str
    key: str
    """What tracestore calls it: its file, or its ID in a database."""

    title: str | None
    started_at: datetime | None
    folders: tuple[str, ...] = ()
    """Where the tool worked, as far as it says."""

    def is_in(self, cwd: str) -> bool:
        """Whether this is one of its folders."""
        return any(Path(folder) == Path(cwd) for folder in self.folders)


class Used(NamedTuple):
    """Tokens used by a model."""

    time: datetime | None
    model: str | None
    messages: int
    usage: tracestore.Usage


class TraceStorageProvider(StorageProvider):
    """Reads another tool's sessions, without that tool. It can't write them.

    Subclasses say how to call tracestore. Their methods block and may raise ``OSError``.
    """

    can_load_history = True
    owns_data = False

    tool: str
    """The name of the tool, as that of the agent in its sessions."""

    @abstractmethod
    def _list(self, since: datetime | None) -> list[TraceInfo]:
        """The sessions, the last active first."""

    @abstractmethod
    def _load(self, keys: Sequence[str], filters: dict[str, Any]) -> tracestore.Batch:
        """The sessions that have (matching) messages."""

    @abstractmethod
    def _find(
        self, message_id: str, session_id: str | None
    ) -> tuple[str, tracestore.Message] | None:
        """A message, with its session's ID."""

    @abstractmethod
    def _used(self, since: datetime | None) -> Iterable[Used]:
        """What was used since a time."""

    def _key(self, session_id: str) -> str | None:
        """What tracestore calls a session."""
        return session_id

    def _infos(self, since: datetime | None = None) -> list[TraceInfo]:
        try:
            return self._list(aware(since) if since else None)
        except OSError as e:
            logger.warning("Failed to list sessions", tool=self.tool, error=str(e))
            return []

    def _named(self, name: str) -> list[TraceInfo]:
        """The sessions with this ID or title, the last active first."""
        return [info for info in self._infos() if name in (info.id, info.title)]

    def _read(self, keys: Sequence[str], **filters: Any) -> list[tracestore.Session]:
        """Load sessions; one that is broken doesn't hide others."""
        try:
            batch = self._load(keys, filters)
        except OSError as e:
            logger.warning("Failed to load sessions", tool=self.tool, error=str(e))
            return []
        for key, error in batch.errors:
            logger.warning("Failed to load session", tool=self.tool, session=key, error=error)
        return batch.sessions

    def _read_one(self, session_id: str) -> tracestore.Session | None:
        key = self._key(session_id)
        sessions = self._read([key]) if key is not None else []
        return sessions[0] if sessions else None

    def _chat_message(self, message: tracestore.Message, session_id: str) -> ChatMessage[str]:
        return to_chat_message(message, session_id, name=self.tool, model=message.model)

    def _chat_messages(
        self, session: tracestore.Session, session_id: str
    ) -> list[ChatMessage[str]]:
        if session.skipped:  # Broken, or of a kind this version doesn't know
            logger.warning(
                "Skipped messages", tool=self.tool, session=session_id, count=session.skipped
            )
        return [self._chat_message(message, session_id) for message in session.messages]

    @override
    async def filter_messages(self, query: SessionQuery) -> list[ChatMessage[str]]:
        """Filter messages based on query."""

        def read() -> list[ChatMessage[str]]:
            named = self._named(query.name) if query.name else self._infos()
            ids = {info.key: info.id for info in reversed(named)}  # The newest last
            sessions = self._read(
                list(ids),
                contains=query.contains,
                role=next(iter(query.roles)) if query.roles and len(query.roles) == 1 else None,
                since=query.get_time_cutoff(),
                until=aware(limit) if (limit := query.get_time_limit()) else None,
            )
            messages = [
                message
                for session in sessions
                for message in self._chat_messages(session, ids[session.key])
                if not query.agents or message.name in query.agents
            ]
            # Sessions overlap. Messages without a time have that of their conversion: they stay
            # in the order of their sessions.
            return sorted(messages, key=lambda message: message.timestamp)

        return newest_messages(await asyncio.to_thread(read), query.limit)

    @override
    async def log_message(self, *, message: ChatMessage[Any]) -> None:
        """Log a message - NOT SUPPORTED (read-only provider)."""
        logger.warning("Storage is read-only, cannot log messages", tool=self.tool)

    @override
    async def log_session(
        self,
        *,
        session_id: str,
        node_name: str,
        start_time: datetime | None = None,
        model: str | None = None,
        agent_type: str | None = None,
        definition_version: str | None = None,
        parent_id: str | None = None,
    ) -> None:
        """Log a conversation - NOT SUPPORTED (read-only provider)."""
        logger.warning("Storage is read-only, cannot log conversations", tool=self.tool)

    @override
    async def get_sessions(self, filters: QueryFilters) -> list[ConversationData]:
        """Get filtered conversations with their messages."""
        if filters.agent_name not in (None, self.tool):
            return []
        return await asyncio.to_thread(self._get_sessions, filters)

    def _get_sessions(self, filters: QueryFilters) -> list[ConversationData]:
        result: list[ConversationData] = []
        # A search may have to go through many to find a few
        size = min(filters.limit or SESSIONS_AT_ONCE, SESSIONS_AT_ONCE)
        size = SESSIONS_AT_ONCE if filters.query or filters.model else size
        listed = self._infos(filters.since)
        if filters.cwd is not None:  # Of Zed's threads it isn't known
            listed = [info for info in listed if info.is_in(filters.cwd)]
        for some in batched(listed, size, strict=False):
            infos = {info.key: info for info in some}
            for session in self._read(list(infos), mentions=filters.query):
                info = infos[session.key]
                messages = self._chat_messages(session, info.id)
                if not messages:
                    continue
                if filters.model and not any(
                    filters.model in (m.model_name or "") for m in messages
                ):
                    continue
                if filters.query and not any(mentions(m, filters.query) for m in messages):
                    continue
                started = info.started_at or session.started_at or session.updated_at or get_now()
                conversation = ConversationData(
                    id=info.id,
                    agent=self.tool,
                    title=info.title or session.title,
                    start_time=started.isoformat(),
                    messages=messages,
                    token_usage=run_usage(session.usage),
                )
                result.append(conversation)
                if filters.limit and len(result) >= filters.limit:
                    return result
        return result

    @override
    async def get_session_stats(self, filters: StatsFilters) -> dict[str, dict[str, Any]]:
        """Get session statistics."""
        if filters.agent_name not in (None, self.tool):
            return {}
        stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"usage": RunUsage(), "messages": 0, "models": set()}
        )
        for time, used, messages, usage in await asyncio.to_thread(self._usage, filters.cutoff):
            timestamp = time or get_now()
            model = used or "unknown"
            match filters.group_by:
                case "model":
                    key = model
                case "hour":
                    key = timestamp.strftime("%Y-%m-%d %H:00")
                case "day":
                    key = timestamp.strftime("%Y-%m-%d")
                case "agent":
                    key = self.tool
            stats[key]["messages"] += messages
            stats[key]["usage"] += run_usage(usage)
            stats[key]["models"].add(model)
        # Lists can be serialized to JSON
        return {key: {**entry, "models": sorted(entry["models"])} for key, entry in stats.items()}

    def _usage(self, since: datetime | None = None) -> list[Used]:
        try:
            return list(self._used(aware(since) if since else None))
        except OSError as e:
            logger.warning("Failed to read the usage", tool=self.tool, error=str(e))
            return []

    @override
    async def reset(self, *, agent_name: str | None = None, hard: bool = False) -> tuple[int, int]:
        """Reset storage - NOT SUPPORTED (read-only provider)."""
        logger.warning("Storage is read-only, cannot reset", tool=self.tool)
        return 0, 0

    @override
    async def get_session_counts(self, *, agent_name: str | None = None) -> tuple[int, int]:
        """Get counts of conversations and messages."""
        if agent_name not in (None, self.tool):
            return 0, 0
        return await asyncio.to_thread(self._count)

    def _count(self) -> tuple[int, int]:
        """The number of sessions and of their messages."""
        keys = [info.key for info in self._infos()]
        batches = batched(keys, SESSIONS_AT_ONCE, strict=False)
        return len(keys), sum(len(s.messages) for some in batches for s in self._read(some))

    @override
    async def get_session_title(self, session_id: str) -> str | None:
        """Get the title of a conversation."""
        session = await asyncio.to_thread(self._read_one, session_id)
        return session.title if session else None

    @override
    async def get_session_messages(
        self, session_id: str, *, include_ancestors: bool = False
    ) -> list[ChatMessage[str]]:
        """Get all messages for a session, the oldest first.

        Args:
            session_id: The session's ID
            include_ancestors: Without effect: a fork has the messages of its source itself
        """
        session = await asyncio.to_thread(self._read_one, session_id)
        return self._chat_messages(session, session_id) if session else []

    @override
    async def get_message(
        self, message_id: str, *, session_id: str | None = None
    ) -> ChatMessage[str] | None:
        """Get a single message by ID, from any session if none is given."""
        try:
            found = await asyncio.to_thread(self._find, message_id, session_id)
        except OSError as e:
            logger.warning("Failed to search sessions", tool=self.tool, error=str(e))
            return None
        return self._chat_message(found[1], found[0]) if found else None

    @override
    async def get_message_ancestry(
        self, message_id: str, *, session_id: str | None = None
    ) -> list[ChatMessage[str]]:
        """Get only the message itself: these tools don't link messages."""
        message = await self.get_message(message_id, session_id=session_id)
        return [message] if message else []

    @override
    async def fork_conversation(
        self,
        *,
        source_session_id: str,
        new_session_id: str,
        fork_from_message_id: str | None = None,
        new_agent_name: str | None = None,
    ) -> str | None:
        """Fork a conversation - NOT SUPPORTED (read-only provider)."""
        logger.warning("Storage is read-only, cannot fork", tool=self.tool)
        return None
