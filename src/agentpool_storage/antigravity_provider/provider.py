"""Antigravity storage provider: the conversations Antigravity keeps on disk, read-only."""

import asyncio
from contextlib import closing
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunUsage

from agentpool.log import get_logger
from agentpool.utils.thread_helpers import parallel_imap
from agentpool.utils.time_utils import get_now
from agentpool_config.storage import AntigravityStorageConfig
from agentpool_storage.antigravity_provider import transcript
from agentpool_storage.antigravity_provider.store import ConversationStore
from agentpool_storage.base import StorageProvider
from agentpool_storage.helpers import newest_messages
from agentpool_storage.models import ConversationData


if TYPE_CHECKING:
    from agentpool.messaging import ChatMessage
    from agentpool.sessions import SessionData
    from agentpool_config.session import SessionQuery
    from agentpool_storage.antigravity_provider.store import Conversation
    from agentpool_storage.antigravity_provider.transcript import TranscriptInfo
    from agentpool_storage.models import QueryFilters, StatsFilters


logger = get_logger(__name__)


def _aware(value: datetime | None) -> datetime | None:
    """``value`` in UTC (a time without a zone is local time)."""
    return value.astimezone(UTC) if value is not None else None


class AntigravityStorageProvider(StorageProvider):
    """The conversations of the Antigravity desktop app and the ``agy`` CLI (read-only).

    Lists them from Antigravity's index (``conversation_summaries.db``: title, workspaces,
    times, parent conversation) and reads their messages, token usage and text from the
    transcripts the harness writes next to each conversation (``transcript.jsonl``,
    ``transcript_full.jsonl``). Needs neither a running app nor the Antigravity SDK, and
    never writes: writes are no-ops, ``reset`` deletes nothing. (Reading the index while
    the app is closed makes SQLite create its empty ``-wal``/``-shm`` files: see ``store``.)

    A session's id is the conversation's id (also its ``sdk_session_id``), its ``cwd`` the
    first workspace folder. A subagent's conversation has its parent's id as ``parent_id``
    (one no index lists has none: it is known as a subagent's by its transcript, which has
    no user input). ``metadata["message_count"]`` counts steps, as ``get_session_counts``
    does: the requests to the model and each of its answers.

    ## What a transcript gives
    - User input (the user's text, without the harness's wrapper) → user message
    - Harness messages to the model, compaction summaries → user message
      (``metadata["step_type"]``; a summary's usage is what the compaction cost)
    - Model answers → ``ModelResponse`` with ``ThinkingPart``, ``TextPart``, tool calls and
      their results (``NativeToolCallPart`` / ``NativeToolReturnPart``), tokens per answer

    ## Not available
    - Tool call ids (results are matched to calls by order), files attached to tool results
    - Costs, response times
    - Messages of conversations without a transcript: ones without steps, and ones of old
      Antigravity versions (``conversations/<id>.pb``). They are listed, without messages.
    """

    can_load_history: bool = True
    owns_data = False

    def __init__(self, config: AntigravityStorageConfig | None = None) -> None:
        """Initialize the Antigravity storage provider.

        Args:
            config: Antigravity storage configuration
        """
        self.config: AntigravityStorageConfig = config or AntigravityStorageConfig()
        super().__init__(self.config)
        self.store = ConversationStore([Path(path).expanduser() for path in self.config.paths])
        self._index = transcript.TranscriptIndex()

    # --- Reading (blocking helpers, run in a thread) ----------------------------------

    def _lists(self, agent_name: str | None) -> bool:
        """Whether a query for ``agent_name`` (None: any) covers the conversations."""
        return agent_name is None or agent_name == self.config.agent_name

    def _listed(
        self, *, cwd: str | None = None, since: datetime | None = None
    ) -> list[Conversation]:
        """The conversations to list, the last modified first."""
        result: list[Conversation] = []
        for conversation in self.store.conversations():
            if conversation.is_subagent and not self.config.include_subagents:
                continue
            if cwd is not None and not conversation.in_folder(cwd):
                continue
            if since is not None and conversation.sort_time() < since:
                continue
            result.append(conversation)
        return result

    def _infos(self, conversations: list[Conversation]) -> dict[Path, TranscriptInfo]:
        return self._index.infos([p for c in conversations if (p := c.scan_path) is not None])

    def _load(self, conversation: Conversation) -> list[ChatMessage[str]]:
        """A conversation's messages; none if it has no transcript or it can't be read."""
        if (path := conversation.messages_path) is None:
            return []
        try:
            return transcript.load_messages(
                path, session_id=conversation.conversation_id, agent_name=self.config.agent_name
            )
        except OSError as e:
            logger.warning("Failed to read Antigravity transcript", path=str(path), error=str(e))
            return []

    def _candidates(self, conversations: list[Conversation], text: str) -> list[Conversation]:
        """The conversations whose transcript can have a message containing ``text``."""
        paths = [path for c in conversations if (path := c.messages_path) is not None]
        found = transcript.transcripts_containing(paths, text)
        if found is None:
            return conversations
        return [c for c in conversations if c.messages_path in found]

    def _session_data(self, conversation: Conversation, info: TranscriptInfo | None) -> SessionData:
        from agentpool.sessions import SessionData

        # An indexed conversation has its last modification, any other its transcript's
        last_active = conversation.last_modified or (info.last if info else None) or get_now()
        created_at = (info.first if info else None) or last_active
        metadata: dict[str, Any] = {
            "message_count": info.messages if info else 0,
            "step_count": conversation.step_count or (info.steps if info else 0),
        }
        if title := conversation.display_title:
            metadata["title"] = title
        if len(conversation.workspaces) > 1:
            metadata["workspaces"] = list(conversation.workspaces)
        if conversation.subagent:
            metadata["subagent"] = conversation.subagent
        return SessionData(
            session_id=conversation.conversation_id,
            agent_name=self.config.agent_name,
            parent_id=conversation.parent_id,
            cwd=conversation.cwd,
            agent_type="antigravity",
            sdk_session_id=conversation.conversation_id,
            created_at=min(created_at, last_active),
            last_active=last_active,
            metadata=metadata,
        )

    def _list_sessions(self, cwd: str | None, limit: int | None) -> list[SessionData]:
        conversations = self._listed(cwd=cwd)
        if limit is not None:
            conversations = conversations[:limit]
        infos = self._infos(conversations)
        return [
            self._session_data(c, infos.get(path) if (path := c.scan_path) else None)
            for c in conversations
        ]

    def _load_session(self, session_id: str) -> SessionData | None:
        if (conversation := self.store.conversation(session_id)) is None:
            return None
        info = self._infos([conversation]).get(path) if (path := conversation.scan_path) else None
        return self._session_data(conversation, info)

    def _get_sessions(self, filters: QueryFilters) -> list[ConversationData]:
        conversations = [
            c
            for c in self._listed(cwd=filters.cwd, since=_aware(filters.since))
            if c.messages_path is not None
        ]
        if filters.query:
            conversations = self._candidates(conversations, filters.query)
        if not conversations:
            return []
        result: list[ConversationData] = []
        # Read a few conversations ahead (in threads on free-threaded Python): a limit
        # may be reached long before the last one
        with closing(parallel_imap(self._load, conversations)) as loaded:
            for conversation, messages in zip(conversations, loaded, strict=True):
                if not messages:
                    continue
                if filters.query and not any(filters.query in m.content for m in messages):
                    continue
                if filters.model and not any(
                    filters.model in (m.model_name or "") for m in messages
                ):
                    continue
                usage = RunUsage()
                for message in messages:
                    usage.incr(message.usage)
                result.append(
                    ConversationData(
                        id=conversation.conversation_id,
                        agent=self.config.agent_name,
                        title=conversation.display_title,
                        start_time=messages[0].timestamp.isoformat(),
                        messages=list(messages),
                        token_usage=usage,
                    )
                )
                if filters.limit and len(result) >= filters.limit:
                    return result
        return result

    def _in_time_range(
        self, conversations: list[Conversation], cutoff: datetime | None, until: datetime | None
    ) -> list[Conversation]:
        """The conversations that can have a message from ``cutoff`` to ``until``.

        Not the ones last modified before ``cutoff``, nor the ones whose transcript starts
        after ``until``; a conversation without the time in question stays.
        """
        if cutoff is not None:
            conversations = [
                c for c in conversations if c.last_modified is None or c.last_modified >= cutoff
            ]
        if until is not None:
            infos = self._infos(conversations)
            conversations = [
                c
                for c in conversations
                if (path := c.scan_path) is None
                or (info := infos.get(path)) is None
                or info.first is None
                or info.first <= until
            ]
        return conversations

    def _filter_messages(self, query: SessionQuery) -> list[ChatMessage[str]]:
        if query.name:
            named = self.store.conversation(query.name)
            conversations = (
                [named]
                if named is not None
                else [c for c in self._listed() if c.display_title == query.name]
            )
        else:
            conversations = self._listed()
        conversations = [c for c in conversations if c.messages_path is not None]
        cutoff = query.get_time_cutoff()
        until = _aware(query.get_time_limit())
        conversations = self._in_time_range(conversations, cutoff, until)
        if query.contains:
            conversations = self._candidates(conversations, query.contains)
        result: list[ChatMessage[str]] = []
        with closing(parallel_imap(self._load, conversations)) as loaded:
            for message in chain.from_iterable(loaded):
                if query.agents and message.name not in query.agents:
                    continue
                if cutoff and message.timestamp < cutoff:
                    continue
                if until and message.timestamp > until:
                    continue
                if query.contains and query.contains not in message.content:
                    continue
                if query.roles and message.role not in query.roles:
                    continue
                result.append(message)
        if len(conversations) > 1:
            result.sort(key=lambda message: message.timestamp)
        return newest_messages(result, query.limit)

    def _session_counts(self) -> tuple[int, int]:
        infos = self._infos(self._listed())
        counts = [info.messages for info in infos.values() if info.messages]
        return len(counts), sum(counts)

    def _stats(self, filters: StatsFilters) -> dict[str, dict[str, Any]]:
        # Subagents' tokens count whether or not their conversations are listed
        paths = [path for c in self.store.conversations() if (path := c.scan_path) is not None]
        return transcript.usage_stats(paths, filters, agent_name=self.config.agent_name)

    # --- Sessions ---------------------------------------------------------------------

    async def list_session_ids(
        self,
        pool_id: str | None = None,
        agent_name: str | None = None,
    ) -> list[str]:
        """The conversations' ids, the last modified first."""
        if not self._lists(agent_name):
            return []
        conversations = await asyncio.to_thread(self._listed)
        return [conversation.conversation_id for conversation in conversations]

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
        if not self._lists(agent_name):
            return []
        return await asyncio.to_thread(self._list_sessions, cwd, limit)

    async def load_session(self, session_id: str) -> SessionData | None:
        """The conversation as session data (a subagent's too, listed or not)."""
        return await asyncio.to_thread(self._load_session, session_id)

    async def get_session_title(self, session_id: str) -> str | None:
        """The conversation's title, else the first line of its first request."""
        conversation = await asyncio.to_thread(self.store.conversation, session_id)
        return conversation.display_title if conversation is not None else None

    # --- Messages ---------------------------------------------------------------------

    async def get_session_messages(
        self,
        session_id: str,
        *,
        include_ancestors: bool = False,
    ) -> list[ChatMessage[str]]:
        """The conversation's messages, oldest first.

        Args:
            session_id: The conversation's id
            include_ancestors: Ignored (a subagent's conversation doesn't continue its
                parent's)
        """
        conversation = await asyncio.to_thread(self.store.conversation, session_id)
        if conversation is None:
            return []
        return await asyncio.to_thread(self._load, conversation)

    async def get_message(
        self,
        message_id: str,
        *,
        session_id: str | None = None,
    ) -> ChatMessage[str] | None:
        """A message by id (``<conversation id>:<step index>``).

        Args:
            message_id: The message's id
            session_id: The conversation to look in (else the one the id names)
        """
        conversation_id = session_id or message_id.rpartition(":")[0]
        if not conversation_id:
            return None
        messages = await self.get_session_messages(conversation_id)
        return next((m for m in messages if m.message_id == message_id), None)

    async def get_message_ancestry(
        self,
        message_id: str,
        *,
        session_id: str | None = None,
    ) -> list[ChatMessage[str]]:
        """The conversation's messages up to and including the message, oldest first.

        Args:
            message_id: The message's id
            session_id: The conversation to look in (else the one the id names)
        """
        conversation_id = session_id or message_id.rpartition(":")[0]
        if not conversation_id:
            return []
        messages = await self.get_session_messages(conversation_id)
        for position, message in enumerate(messages):
            if message.message_id == message_id:
                return messages[: position + 1]
        return []

    async def filter_messages(self, query: SessionQuery) -> list[ChatMessage[str]]:
        """The messages matching ``query`` (``name``: a conversation's id or listed title)."""
        return await asyncio.to_thread(self._filter_messages, query)

    async def get_sessions(self, filters: QueryFilters) -> list[ConversationData]:
        """The conversations matching ``filters``, the last modified first, with messages.

        ``since`` compares with the last modification, ``cwd`` with the workspace folders,
        ``query`` with the text of the messages (transcripts that can't contain it aren't
        parsed) and ``model`` with the models that answered.
        """
        if not self._lists(filters.agent_name):
            return []
        return await asyncio.to_thread(self._get_sessions, filters)

    # --- Statistics -------------------------------------------------------------------

    async def get_session_stats(self, filters: StatsFilters) -> dict[str, dict[str, Any]]:
        """Token usage by agent, model, hour or day (read in a worker thread)."""
        if not self._lists(filters.agent_name):
            return {}
        return await asyncio.to_thread(self._stats, filters)

    async def get_session_counts(self, *, agent_name: str | None = None) -> tuple[int, int]:
        """The conversations with messages and their messages.

        A message here is a step: a request to the model or one of its answers (the
        assistant messages of ``get_session_messages`` each hold a turn's answers).
        """
        if not self._lists(agent_name):
            return 0, 0
        return await asyncio.to_thread(self._session_counts)

    # --- Writes (Antigravity keeps its conversations itself) --------------------------

    async def reset(self, *, agent_name: str | None = None, hard: bool = False) -> tuple[int, int]:
        """Reset storage - NOT SUPPORTED, nothing is deleted (read-only provider)."""
        logger.warning("AntigravityStorageProvider is read-only, cannot reset")
        return 0, 0

    async def fork_conversation(
        self,
        *,
        source_session_id: str,
        new_session_id: str,
        fork_from_message_id: str | None = None,
        new_agent_name: str | None = None,
    ) -> str | None:
        """Fork a conversation - NOT SUPPORTED (read-only provider), returns None."""
        msg = "Fork conversation not supported for Antigravity storage (read-only)"
        logger.warning(msg, source=source_session_id, new=new_session_id)
        return None
