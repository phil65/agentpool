"""Claude Code storage provider.

This module implements storage compatible with Claude Code's filesystem format,
enabling interoperability between agentpool and Claude Code.

Key features:
- JSONL-based conversation logs per project
- Multi-agent support (main + sub-agents)
- Message ancestry tracking
- Conversation forking and branching

See ARCHITECTURE.md for detailed documentation of the storage format.
"""

import asyncio
from collections import defaultdict
from itertools import batched
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from clawd_code_sdk.storage.helpers import encode_project_path
import jsonlscan
from pydantic_ai import RunUsage
from tracestore import claude

from agentpool.log import get_logger
from agentpool.messaging.spoken import mentions
from agentpool.utils.time_utils import get_now
from agentpool_config.storage import ClaudeStorageConfig
from agentpool_storage.base import StorageProvider
from agentpool_storage.claude_provider.transcript import append_message, start_over
from agentpool_storage.helpers import newest_messages
from agentpool_storage.trace_messages import aware, run_usage, to_chat_message, total_input


if TYPE_CHECKING:
    from datetime import datetime

    import tracestore

    from agentpool.messaging import ChatMessage
    from agentpool.sessions.models import SessionData
    from agentpool_config.session import SessionQuery
    from agentpool_storage.models import ConversationData, QueryFilters, StatsFilters


logger = get_logger(__name__)

SESSIONS_AT_ONCE = 32
"""Transcripts read at once where a limit can end the search."""

_CHAT = jsonlscan.field("type").is_in(["user", "assistant"])
"""The lines that are messages, as a jsonlscan condition."""

_SAFE_SESSION_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
"""Session ids that are safe as a file stem (Claude Code uses UUIDs)."""


def validate_session_id(session_id: str) -> str:
    """Return ``session_id`` if it is safe to use as a transcript file name.

    Rejects empty ids, path separators and ``..`` so a session id can never
    address a file outside the Claude projects directory.

    Raises:
        ValueError: If the session id is not a plain file stem.
    """
    if not _SAFE_SESSION_ID.fullmatch(session_id):
        msg = f"Invalid Claude session id: {session_id!r}"
        raise ValueError(msg)
    return session_id


def normalize_model_name(model: str | None) -> str | None:
    """Normalize Claude model names to simple IDs.

    Claude storage uses full model names like 'claude-opus-4-5-20251101'
    but Claude Code agent exposes simple IDs like 'opus', 'sonnet', 'haiku'.
    This normalizes to simple IDs for consistency with get_available_models().
    """
    if model is None:
        return None
    lower = model.lower()
    # The model itself if it is no known Claude one
    return next((name for name in ("opus", "sonnet", "haiku") if name in lower), model)


def _chat_message(message: tracestore.Message, path: Path) -> ChatMessage[str]:
    model = normalize_model_name(message.model)
    return to_chat_message(message, path.stem, name="claude", model=model)


def _chat_messages(session: tracestore.Session) -> list[ChatMessage[str]]:
    path = Path(session.key)
    if session.skipped:
        logger.warning("Skipped broken lines", path=session.key, count=session.skipped)
    return [_chat_message(message, path) for message in session.messages]


def _log_errors(batch: tracestore.Batch) -> None:
    for path, error in batch.errors:
        logger.warning("Could not read Claude transcript", path=path, error=error)


def _session_data(info: tracestore.SessionInfo) -> SessionData:
    """What a transcript is about as session data."""
    from agentpool.sessions.models import SessionData

    created_at = info.started_at or get_now()
    metadata: dict[str, Any] = {"title": info.title} if info.title else {}
    return SessionData(
        session_id=info.path.stem,
        agent_name="claude_code",
        cwd=info.cwd or "",
        created_at=created_at,
        last_active=info.updated_at or created_at,
        metadata={**metadata, "message_count": info.message_count},
    )


def _session_stats(paths: list[Path], filters: StatsFilters) -> dict[str, dict[str, Any]]:
    """Count each Claude response once, in the time bucket of its last content block."""
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"usage": RunUsage(), "messages": 0, "models": set()}
    )
    for row in claude.usage(paths, aware(filters.cutoff)):
        model = normalize_model_name(row.model or "unknown")
        match filters.group_by:
            case "model":
                key = model or "unknown"
            case "hour":
                key = f"{row.hour.replace('T', ' ')}:00"
            case "day":
                key = row.hour[:10]
            case _:
                key = "claude"  # Default agent grouping
        entry = stats[key]
        entry["messages"] += row.responses
        entry["usage"] += run_usage(row.usage)
        entry["models"].add(model)
    # Sets to lists, for JSON
    for value in stats.values():
        value["models"] = list(value["models"])
    return dict(stats)


class ClaudeStorageProvider(StorageProvider):
    """Storage provider that reads/writes Claude Code's native format.

    Claude stores conversations as JSONL files in:
    - ~/.claude/projects/{path-encoded-project-name}/{session-id}.jsonl

    Each line is a JSON object representing a message in the conversation.

    ## Fields NOT currently used from Claude format:
    - `isSidechain`: Whether message is on a side branch
    - `userType`: Type of user ("external", etc.)
    - `cwd`: Working directory at time of message
    - `gitBranch`: Git branch at time of message
    - `version`: Claude CLI version
    - `requestId`: API request ID
    - `agentId`: Agent identifier for subagents
    - `toolUseResult`: Detailed tool result content (we extract text only)

    ## Additional Claude data not handled:
    - `~/.claude/todos/`: Todo lists per session
    - `~/.claude/plans/`: Markdown plan files
    - `~/.claude/skills/`: Custom skills
    - `~/.claude/history.jsonl`: Command/prompt history
    """

    can_load_history = True
    owns_data = False

    def __init__(self, config: ClaudeStorageConfig | None = None) -> None:
        """Initialize Claude storage provider.

        Args:
            config: Configuration for the provider
        """
        config = config or ClaudeStorageConfig()
        super().__init__(config)
        self._taken_ids: dict[str, set[str]] = {}
        """IDs of the lines of sessions that started over (their messages are stored again)."""
        self.base_path = Path(config.path).expanduser()
        self.projects_path = self.base_path / "projects"
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        """Ensure required directories exist."""
        self.projects_path.mkdir(parents=True, exist_ok=True)

    def _get_project_dir(self, project_path: str) -> Path:
        """Get the directory for a project's conversations."""
        return self.projects_path / encode_project_path(project_path)

    def _session_file(self, project_dir: Path, session_id: str) -> Path:
        """Return the transcript path for ``session_id`` inside ``project_dir``.

        Raises:
            ValueError: If the session id is unsafe or the path leaves the projects dir.
        """
        path = project_dir / f"{validate_session_id(session_id)}.jsonl"
        if not path.resolve().is_relative_to(self.projects_path.resolve()):
            msg = f"Session path escapes the Claude projects directory: {path}"
            raise ValueError(msg)
        return path

    def _find_session_path(self, session_id: str) -> Path | None:
        """Find the file path for a session by ID.

        Searches across all project directories.

        Args:
            session_id: Session ID (file stem)

        Returns:
            Path to the session file, or None if not found (or the id is invalid)
        """
        try:
            validate_session_id(session_id)
        except ValueError:
            return None
        found = [
            candidate
            for project_dir in self.projects_path.iterdir()
            if (candidate := project_dir / f"{session_id}.jsonl").exists()
        ]
        # agentpool used to write the answers of any session to a second file, in this folder
        misplaced = self._get_project_dir("/tmp")
        # Copies in several projects: the one that was written to last
        return max(
            found, key=lambda path: (path.parent != misplaced, path.stat().st_mtime), default=None
        )

    def _list_sessions(self, project_path: str | None = None) -> list[tuple[str, Path]]:
        """List all sessions, optionally filtered by project.

        Returns:
            List of (session_id, file_path) tuples
        """
        if project_path:  # A project without sessions yet has no directory: none
            project_dir = self._get_project_dir(project_path)
            if not project_dir.exists():
                return []
            return [(f.stem, f) for f in project_dir.glob("*.jsonl")]
        sessions = []
        for project_dir in self.projects_path.iterdir():
            if project_dir.is_dir():
                for f in project_dir.glob("*.jsonl"):
                    session_id = f.stem
                    sessions.append((session_id, f))
        return sessions

    def _paths(self) -> list[Path]:
        return [path for _, path in self._list_sessions()]

    def list_session_metadata(
        self, project_path: str | None = None
    ) -> list[tracestore.SessionInfo]:
        """What all sessions (of a project) are about, the last active first."""
        return claude.session_infos([p for _, p in self._list_sessions(project_path)])

    async def list_session_ids(
        self,
        pool_id: str | None = None,
        agent_name: str | None = None,
    ) -> list[str]:
        """List session IDs from Claude storage."""
        return [sid for sid, _ in self._list_sessions()]

    async def list_sessions(
        self,
        *,
        agent_name: str | None = None,
        cwd: str | None = None,
        limit: int | None = None,
    ) -> list[SessionData]:
        """Claude Code's sessions, the last active first.

        They are the CLI's, of no agent in particular: ``agent_name`` doesn't matter.
        """
        found = await asyncio.to_thread(
            lambda: claude.session_infos(self._paths(), cwd=cwd, limit=limit)
        )
        return [_session_data(info) for info in found]

    async def load_session(self, session_id: str) -> SessionData | None:
        """Load session data from Claude storage metadata."""
        session_path = self._find_session_path(session_id)
        if not session_path:
            return None
        found = await asyncio.to_thread(claude.session_infos, [session_path])
        return _session_data(found[0]) if found else None

    async def filter_messages(self, query: SessionQuery) -> list[ChatMessage[str]]:
        """Filter messages based on query.

        The transcripts are read in parallel, and only matching messages converted.
        """

        def read() -> list[ChatMessage[str]]:
            if query.name:  # A specific session
                path = self._find_session_path(query.name)
                paths = [path] if path else []
            else:
                paths = self._paths()
            batch = claude.read_many(
                paths,
                contains=query.contains,
                role=next(iter(query.roles)) if query.roles and len(query.roles) == 1 else None,
                since=query.get_time_cutoff(),
                until=aware(limit) if (limit := query.get_time_limit()) else None,
            )
            _log_errors(batch)
            messages = [
                message
                for session in batch.sessions
                for message in _chat_messages(session)
                if not query.agents or message.name in query.agents
            ]
            if len(paths) > 1:
                messages.sort(key=lambda m: m.timestamp)
            return messages

        return newest_messages(await asyncio.to_thread(read), query.limit)

    async def log_message(self, *, message: ChatMessage[Any]) -> None:
        """Append a message to its session's transcript: an answer with its whole turn.

        A session that exists continues in its file (Claude Code's own ones, too). A new one
        starts in the project of the working directory, or of the path in a session ID of
        the form "project_path:session_id".
        """
        project_path, _, session_id = (message.session_id or "").rpartition(":")
        cli_session = message.metadata.get("sdk_session_id")
        if (
            isinstance(cli_session, str)
            and cli_session != session_id
            and self._find_session_path(cli_session)
        ):
            return  # A Claude Code agent's, under agentpool's ID: the CLI's transcript has it
        project_path = project_path or str(Path.cwd().resolve())
        path = self._find_session_path(session_id) or self._session_file(
            self._get_project_dir(project_path), session_id
        )
        # In a thread: large images, and the end of a transcript is read before
        taken = self._taken_ids.get(session_id, frozenset())
        await asyncio.to_thread(
            append_message, path, message, session_id, cwd=project_path, taken=taken
        )

    async def delete_session_messages(self, session_id: str) -> int:
        """Let the conversation start anew: it is replaced (compacted, rewound) or cleared.

        No line is deleted (0 is returned): the transcripts belong to Claude Code. What was
        said before isn't part of the conversation any more, as after a compaction.
        """
        if (path := self._find_session_path(session_id)) is not None:
            self._taken_ids[session_id] = await asyncio.to_thread(start_over, path, session_id)
        return 0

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
        """Log a conversation start.

        In Claude format, conversations are implicit (created when first message is written).
        This is a no-op but could be extended to create an initial entry.
        """

    async def get_sessions(self, filters: QueryFilters) -> list[ConversationData]:
        """Get filtered conversations with their messages.

        The last started come first, and no more are read than it takes for the limit.
        """
        return await asyncio.to_thread(self._get_sessions, filters)

    def _get_sessions(self, filters: QueryFilters) -> list[ConversationData]:
        from agentpool_storage.models import ConversationData

        since = aware(filters.since) if filters.since else None
        paths = [path for _, path in self._list_sessions(project_path=filters.cwd)]
        starts = [
            path
            for path, start in claude.by_start(paths)
            if not (since and start and start < since)
        ]
        result: list[ConversationData] = []
        # A search may have to go through many to find a few
        size = (
            SESSIONS_AT_ONCE
            if filters.query
            else min(filters.limit or SESSIONS_AT_ONCE, SESSIONS_AT_ONCE)
        )
        for some in batched(starts, size, strict=False):
            batch = claude.read_many(some, mentions=filters.query)
            _log_errors(batch)
            for session in batch.sessions:
                messages = _chat_messages(session)
                if filters.agent_name and not any(m.name == filters.agent_name for m in messages):
                    continue
                if filters.query and not any(mentions(m, filters.query) for m in messages):
                    continue
                usage = session.usage
                conversation = ConversationData(
                    id=Path(session.key).stem,
                    agent=messages[0].name or "claude",
                    title=session.title,
                    start_time=(session.started_at or get_now()).isoformat(),
                    messages=messages,
                    token_usage=RunUsage(
                        input_tokens=total_input(usage), output_tokens=usage.output
                    ),
                )
                result.append(conversation)
                if filters.limit and len(result) >= filters.limit:
                    return result
        return result

    async def get_session_stats(self, filters: StatsFilters) -> dict[str, dict[str, Any]]:
        """Get conversation statistics (read in a worker thread: every transcript)."""
        return await asyncio.to_thread(lambda: _session_stats(self._paths(), filters))

    async def reset(self, *, agent_name: str | None = None, hard: bool = False) -> tuple[int, int]:
        """Reset storage - NOT SUPPORTED, nothing is deleted.

        The transcripts belong to Claude Code, not to agentpool: they carry no agent
        name, so a reset can't be scoped to an agent, and deleting them would wipe the
        user's Claude Code sessions. Returns ``(0, 0)`` because nothing was deleted.
        """
        logger.warning("ClaudeStorageProvider does not delete Claude Code transcripts on reset")
        return 0, 0

    async def get_session_counts(self, *, agent_name: str | None = None) -> tuple[int, int]:
        """Get counts of conversations and messages."""
        infos = await asyncio.to_thread(lambda: claude.session_infos(self._paths()))
        return len(infos), sum(info.message_count for info in infos)

    async def get_session_messages(
        self,
        session_id: str,
        *,
        include_ancestors: bool = False,
    ) -> list[ChatMessage[str]]:
        """Get all messages for a session.

        Args:
            session_id: Session ID (conversation ID in Claude format)
            include_ancestors: If True, traverse parent_uuid chain to include
                messages from ancestor conversations

        Returns:
            List of messages ordered by timestamp
        """
        # Find the session file
        session_path = self._find_session_path(session_id)
        if not session_path:
            return []

        try:
            messages = await asyncio.to_thread(lambda: _chat_messages(claude.read(session_path)))
        except OSError as e:  # It can be gone by now
            logger.warning("Could not read Claude transcript", path=session_path, error=str(e))
            return []
        if not include_ancestors or not messages:
            return messages
        # Get ancestor chain if first message has parent_id
        first_msg = messages[0]
        if first_msg.parent_id:
            ancestors = await self.get_message_ancestry(first_msg.parent_id, session_id=session_id)
            return ancestors + messages

        return messages

    async def get_message(
        self,
        message_id: str,
        *,
        session_id: str | None = None,
    ) -> ChatMessage[str] | None:
        """Get a single message by ID.

        Args:
            message_id: UUID of the message
            session_id: Optional session ID hint for faster lookup

        Returns:
            The message if found, None otherwise
        """

        def find() -> ChatMessage[str] | None:
            path = self._find_session_path(session_id) if session_id else None
            found = claude.find_message([path] if path else self._paths(), message_id)
            return _chat_message(found[1], found[0]) if found else None

        return await asyncio.to_thread(find)

    async def get_message_ancestry(
        self,
        message_id: str,
        *,
        session_id: str | None = None,
    ) -> list[ChatMessage[str]]:
        """Get the ancestry chain of a message.

        Traverses parent_uuid chain to build full history.

        Args:
            message_id: UUID of the message
            session_id: Optional session ID hint for faster lookup

        Returns:
            List of messages from oldest ancestor to the specified message
        """

        def read() -> list[ChatMessage[str]]:
            # A chain can lead into other transcripts: a fork's first message follows one of
            # its source
            start = self._find_session_path(session_id) if session_id else None
            found = claude.ancestry(self._paths(), message_id, start=start)
            return [_chat_message(message, path) for path, message in found]

        return await asyncio.to_thread(read)

    async def fork_conversation(
        self,
        *,
        source_session_id: str,
        new_session_id: str,
        fork_from_message_id: str | None = None,
        new_agent_name: str | None = None,
    ) -> str | None:
        """Fork a conversation at a specific point.

        Creates a new session file. The fork point message_id is returned
        so callers can set it as parent_uuid for new messages.

        Args:
            source_session_id: Source session ID
            new_session_id: New session ID
            fork_from_message_id: UUID to fork from. If None, forks from last message
            new_agent_name: Not used in Claude format (no agent metadata in sessions)

        Returns:
            The UUID of the fork point message
        """
        # Find source session
        sessions = self._list_sessions()
        source_path = next((spath for sid, spath in sessions if sid == source_session_id), None)
        if not source_path:
            raise ValueError(f"Source conversation not found: {source_session_id}")
        table = await asyncio.to_thread(
            jsonlscan.scan, [str(source_path)], {"uuid": "uuid"}, where=_CHAT
        )
        ids = [uuid for (uuid,) in table.rows if isinstance(uuid, str)]
        if fork_from_message_id and fork_from_message_id not in ids:
            raise ValueError(f"Message {fork_from_message_id} not found in conversation")
        fork_point_id = fork_from_message_id or (ids[-1] if ids else None)

        # Create new session file (empty for now - will be populated when messages added)
        # Determine project from source path structure
        project_name = source_path.parent.name
        new_path = self._session_file(self.projects_path / project_name, new_session_id)
        new_path.parent.mkdir(parents=True, exist_ok=True)
        new_path.touch()
        return fork_point_id


if __name__ == "__main__":
    provider = ClaudeStorageProvider()
    print(provider._list_sessions())
