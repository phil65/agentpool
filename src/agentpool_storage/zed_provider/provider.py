"""Zed IDE storage provider - reads from ~/.local/share/zed/threads format."""

import asyncio
from collections import defaultdict
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunUsage
from tracestore import zed

from agentpool.log import get_logger
from agentpool.messaging.spoken import mentions
from agentpool.utils.time_utils import get_now
from agentpool_config.storage import ZedStorageConfig
from agentpool_storage.base import StorageProvider
from agentpool_storage.helpers import newest_messages
from agentpool_storage.models import ConversationData
from agentpool_storage.trace_messages import aware, run_usage, to_chat_message


if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    import tracestore

    from agentpool.messaging import ChatMessage
    from agentpool_config.session import SessionQuery
    from agentpool_storage.models import QueryFilters, StatsFilters

logger = get_logger(__name__)

THREADS_AT_ONCE = 32
"""Threads read at once where a limit can end the search."""


def _is_named(thread: tracestore.ThreadInfo, name: str | None) -> bool:
    """Whether a thread has this ID or title (any has without a name)."""
    return not name or name in (thread.id, thread.title)


def _chat_message(message: tracestore.Message, thread_id: str) -> ChatMessage[str]:
    return to_chat_message(message, thread_id, name="zed", model=message.model)


def _chat_messages(session: tracestore.Session) -> list[ChatMessage[str]]:
    if session.skipped:  # Of a kind this version doesn't know
        logger.warning("Skipped Zed messages", thread_id=session.key, count=session.skipped)
    return [_chat_message(message, session.key) for message in session.messages]


class ZedStorageProvider(StorageProvider):
    """Storage provider that reads Zed IDE's native thread format.

    Zed stores conversations as zstd-compressed JSON in:
    - ~/.local/share/zed/threads/threads.db (SQLite)

    This is a READ-ONLY provider - it cannot write back to Zed's format.

    ## Supported Zed content types:
    - Text → str / TextPart
    - Image → BinaryContent
    - Mention (File, Directory, Symbol, Selection) → formatted str
    - Thinking → ThinkingPart
    - ToolUse → ToolCallPart
    - tool_results → ToolReturnPart

    ## Fields NOT available in Zed format:
    - Per-message token costs (only cumulative per thread)
    - Response time
    - Parent message ID (flat structure)
    - Forwarded from chain
    - Finish reason
    """

    can_load_history = True
    owns_data = False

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

    def _threads(self, since: datetime | None = None) -> list[tracestore.ThreadInfo]:
        """The threads, the last updated first; none without a (readable) database."""
        try:
            return zed.threads(self.db_path, since=aware(since) if since else None)
        except OSError as e:
            logger.warning("Failed to list Zed threads", error=str(e))
            return []

    def _read(self, thread_ids: Sequence[str], **filters: Any) -> list[tracestore.Session]:
        """The threads that have (matching) messages; one that is broken doesn't hide others."""
        try:
            batch = zed.read_many(self.db_path, thread_ids, **filters)
        except OSError as e:
            logger.warning("Failed to load Zed threads", error=str(e))
            return []
        for thread_id, error in batch.errors:
            logger.warning("Failed to load Zed thread", thread_id=thread_id, error=error)
        return batch.sessions

    async def filter_messages(self, query: SessionQuery) -> list[ChatMessage[str]]:
        """Filter messages based on query."""

        def read() -> list[ChatMessage[str]]:
            threads = self._threads()
            sessions = self._read(
                [t.id for t in reversed(threads) if _is_named(t, query.name)],  # The newest last
                contains=query.contains,
                role=next(iter(query.roles)) if query.roles and len(query.roles) == 1 else None,
                since=query.get_time_cutoff(),
                until=aware(limit) if (limit := query.get_time_limit()) else None,
            )
            return [
                message
                for session in sessions
                for message in _chat_messages(session)
                if not query.agents or message.name in query.agents
            ]

        return newest_messages(await asyncio.to_thread(read), query.limit)

    async def log_message(self, *, message: ChatMessage[Any]) -> None:
        """Log a message - NOT SUPPORTED (read-only provider)."""
        logger.warning("ZedStorageProvider is read-only, cannot log messages")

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
        logger.warning("ZedStorageProvider is read-only, cannot log conversations")

    async def get_sessions(self, filters: QueryFilters) -> list[ConversationData]:
        """Get filtered conversations with their messages."""
        return await asyncio.to_thread(self._get_sessions, filters)

    def _get_sessions(self, filters: QueryFilters) -> list[ConversationData]:
        result: list[ConversationData] = []
        # A search may have to go through many to find a few
        size = (
            THREADS_AT_ONCE
            if filters.query
            else min(filters.limit or THREADS_AT_ONCE, THREADS_AT_ONCE)
        )
        for threads in batched(self._threads(since=filters.since), size, strict=False):
            infos = {thread.id: thread for thread in threads}
            for session in self._read(list(infos), mentions=filters.query):
                info = infos[session.key]
                messages = _chat_messages(session)
                if not messages:
                    continue
                if filters.agent_name and not any(m.name == filters.agent_name for m in messages):
                    continue
                if filters.query and not any(mentions(m, filters.query) for m in messages):
                    continue
                start_time = info.created_at or info.updated_at or get_now()
                conversation = ConversationData(
                    id=info.id,
                    agent="zed",
                    title=info.title or session.title,
                    start_time=start_time.isoformat(),
                    messages=messages,
                    token_usage=run_usage(session.usage),
                )
                result.append(conversation)
                if filters.limit and len(result) >= filters.limit:
                    return result
        return result

    async def get_session_stats(self, filters: StatsFilters) -> dict[str, dict[str, Any]]:
        """Get session statistics."""
        stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"usage": RunUsage(), "messages": 0, "models": set()}
        )
        for row in await asyncio.to_thread(self._usage, filters.cutoff):
            timestamp = row.updated_at or get_now()
            model = row.model or "unknown"
            # Group by specified criterion
            match filters.group_by:
                case "model":
                    key = model
                case "hour":
                    key = timestamp.strftime("%Y-%m-%d %H:00")
                case "day":
                    key = timestamp.strftime("%Y-%m-%d")
                case _:
                    key = "zed"  # Default agent grouping

            stats[key]["messages"] += row.message_count
            stats[key]["usage"] += run_usage(row.usage)
            stats[key]["models"].add(model)

        # Convert sets to lists for JSON serialization
        for value in stats.values():
            value["models"] = list(value["models"])

        return dict(stats)

    def _usage(self, since: datetime | None = None) -> list[tracestore.ThreadUsage]:
        try:
            return zed.usage(self.db_path, since=aware(since) if since else None)
        except OSError as e:
            logger.warning("Failed to read the usage of Zed threads", error=str(e))
            return []

    async def reset(self, *, agent_name: str | None = None, hard: bool = False) -> tuple[int, int]:
        """Reset storage - NOT SUPPORTED (read-only provider)."""
        logger.warning("ZedStorageProvider is read-only, cannot reset")
        return 0, 0

    async def get_session_counts(self, *, agent_name: str | None = None) -> tuple[int, int]:
        """Get counts of conversations and messages."""
        rows = await asyncio.to_thread(self._usage)
        return len(rows), sum(row.message_count for row in rows)

    async def get_session_title(self, session_id: str) -> str | None:
        """Get the title of a conversation."""
        sessions = await asyncio.to_thread(self._read, [session_id])
        return sessions[0].title if sessions else None

    async def get_session_messages(
        self,
        session_id: str,
        *,
        include_ancestors: bool = False,
    ) -> list[ChatMessage[str]]:
        """Get all messages for a session.

        Args:
            session_id: Thread ID (conversation ID in Zed format)
            include_ancestors: If True, traverse parent_id chain to include
                messages from ancestor conversations (not supported in Zed format)

        Returns:
            List of messages ordered by timestamp

        Note:
            Zed threads don't have parent_id chain, so include_ancestors has no effect.
        """
        sessions = await asyncio.to_thread(self._read, [session_id])
        return [message for session in sessions for message in _chat_messages(session)]

    async def get_message(
        self,
        message_id: str,
        *,
        session_id: str | None = None,
    ) -> ChatMessage[str] | None:
        """Get a single message by ID.

        Args:
            message_id: ID of the message
            session_id: Optional session ID (thread_id) hint for faster lookup

        Returns:
            The message if found, None otherwise

        Note:
            Zed doesn't store individual message IDs, so this searches threads.
        """
        try:
            found = await asyncio.to_thread(
                zed.find_message, self.db_path, message_id, thread=session_id
            )
        except OSError as e:
            logger.warning("Failed to search Zed threads", error=str(e))
            return None
        return _chat_message(found[1], found[0]) if found else None

    async def get_message_ancestry(
        self,
        message_id: str,
        *,
        session_id: str | None = None,
    ) -> list[ChatMessage[str]]:
        """Get the ancestry chain of a message.

        Args:
            message_id: ID of the message
            session_id: Optional session ID (thread_id) hint for faster lookup

        Returns:
            List of messages from oldest ancestor to the specified message

        Note:
            Zed threads don't support parent_id chains, so this only returns
            the single message if found.
        """
        msg = await self.get_message(message_id, session_id=session_id)
        return [msg] if msg else []

    async def fork_conversation(
        self,
        *,
        source_session_id: str,
        new_session_id: str,
        fork_from_message_id: str | None = None,
        new_agent_name: str | None = None,
    ) -> str | None:
        """Fork a conversation at a specific point.

        Args:
            source_session_id: Source thread ID
            new_session_id: New thread ID
            fork_from_message_id: Message ID to fork from (not used - Zed is read-only)
            new_agent_name: Not used in Zed format

        Returns:
            None, as Zed storage is read-only

        Note:
            This is a READ-ONLY provider. Forking creates no persistent state.
            Returns None to indicate no fork point is available.
        """
        msg = "Fork conversation not supported for Zed storage (read-only)"
        logger.warning(msg, source=source_session_id, new=new_session_id)
        return None


if __name__ == "__main__":
    import asyncio
    import datetime as dt

    from agentpool_storage.models import QueryFilters, StatsFilters

    async def main() -> None:
        provider = ZedStorageProvider()
        print(f"Database: {provider.db_path}")
        print(f"Exists: {provider.db_path.exists()}")
        # List conversations
        filters = QueryFilters()
        conversations = await provider.get_sessions(filters)
        print(f"\nFound {len(conversations)} conversations")
        for conv_data in conversations[:5]:
            print(f"  - {conv_data['id'][:8]}... | {conv_data['title'] or 'Untitled'}")
            print(f"    Messages: {len(conv_data['messages'])}, Updated: {conv_data['start_time']}")
        # Get counts
        conv_count, msg_count = await provider.get_session_counts()
        print(f"\nTotal: {conv_count} conversations, {msg_count} messages")
        # Get stats
        cutoff = dt.datetime.now(dt.UTC) - dt.timedelta(days=30)
        stats_filters = StatsFilters(cutoff=cutoff, group_by="day")
        stats = await provider.get_session_stats(stats_filters)
        print(f"\nStats: {stats}")

    asyncio.run(main())
