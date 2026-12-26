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
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from clawd_code_sdk.models import ToolUseBlock as ClaudeToolUseBlock
from clawd_code_sdk.storage.chain import (
    RawEntry,
    read_raw_chain_entries,
    validate_chain_entries,
    walk_raw_ancestry,
)
from clawd_code_sdk.storage.helpers import (
    count_session_messages,
    encode_project_path,
    extract_title,
    read_session,
)
from clawd_code_sdk.storage.models import (
    ClaudeAssistantEntry,
    ClaudeEntry,
)
import jsonlscan
from pydantic_ai import RunUsage

from agentpool.log import get_logger
from agentpool.messaging.spoken import mentions
from agentpool.utils.thread_helpers import parallel_map
from agentpool.utils.time_utils import get_now, parse_iso_timestamp
from agentpool_config.storage import ClaudeStorageConfig
from agentpool_storage.base import StorageProvider
from agentpool_storage.claude_provider.converters import (
    entry_to_chat_message,
    normalize_model_name,
)
from agentpool_storage.claude_provider.transcript import (
    CONVERSATION_TYPES,
    append_message,
    conversation,
    start_over,
)
from agentpool_storage.helpers import newest_messages


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from clawd_code_sdk.storage.models import ClaudeJSONLEntry

    from agentpool.messaging import ChatMessage
    from agentpool.sessions.models import SessionData
    from agentpool_config.session import SessionQuery
    from agentpool_storage.models import ConversationData, QueryFilters, StatsFilters


logger = get_logger(__name__)

MESSAGE_TYPES = frozenset({"user", "assistant"})
"""The entries that become messages (most lines of a transcript are other entries)."""

_CHAT = jsonlscan.field("type").is_in(sorted(MESSAGE_TYPES))
"""The entries that become messages, as a jsonlscan condition."""

_USAGE_FIELDS = {
    "input": "input_tokens",
    "output": "output_tokens",
    "cache_read": "cache_read_input_tokens",
    "cache_write": "cache_creation_input_tokens",
}
"""Token counts of an assistant entry: our name -> the key in ``message.usage``."""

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


def _tool_names_from_raw(entries: Iterable[RawEntry]) -> dict[str, str]:
    """Map tool_call_id to tool name from the ``tool_use`` blocks of parsed assistant entries."""
    mapping: dict[str, str] = {}
    for raw in entries:
        message = raw.get("message")
        if raw.get("type") != "assistant" or not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            if isinstance(tool_id := block.get("id"), str) and isinstance(
                name := block.get("name"), str
            ):
                mapping[tool_id] = name
    return mapping


def _raw_messages_to_chat(
    raw_entries: Iterable[RawEntry], session_id: str, tool_mapping: dict[str, str]
) -> list[ChatMessage[str]]:
    """Validate the user and assistant entries among parsed ones and convert them."""
    messages = validate_chain_entries(
        raw for raw in raw_entries if raw.get("type") in ("user", "assistant")
    )
    return [
        msg
        for entry in messages
        if isinstance(entry, ClaudeEntry)
        and (msg := entry_to_chat_message(entry, session_id, tool_mapping))
    ]


def _build_tool_id_mapping(entries: list[ClaudeJSONLEntry]) -> dict[str, str]:
    """Build a mapping from tool_call_id to tool_name from assistant entries."""
    mapping: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, ClaudeAssistantEntry):
            continue
        content = entry.message.content
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, ClaudeToolUseBlock) and block.id and block.name:
                mapping[block.id] = block.name
    return mapping


@dataclass(slots=True)
class SessionMetadata:
    """Lightweight session metadata without full message parsing."""

    session_id: str
    path: Path
    first_timestamp: str | None
    last_timestamp: str | None
    cwd: str | None
    message_count: int
    title: str | None


@dataclass(slots=True)
class ParsedSession:
    """Fully parsed session with entries, messages, and metadata."""

    session_id: str
    path: Path
    entries: list[ClaudeJSONLEntry]
    tool_mapping: dict[str, str]
    messages: list[ChatMessage[str]]
    first_timestamp: datetime | None
    usage: RunUsage


def _sessions_metadata(paths: Sequence[Path]) -> list[SessionMetadata]:
    """Metadata of the sessions in ``paths`` that have messages, without parsing them.

    One parallel jsonlscan pass reads the message count, the first and last timestamp and the
    working directory of every transcript (lines that aren't messages aren't parsed); the title
    comes from ``extract_title``, which reads only the head and tail of a file. Blocking: run it
    in a thread from async code (transcripts can be 100s of MB).
    """
    if not paths:
        return []
    by_name = {str(path): path for path in paths}
    table = jsonlscan.aggregate(
        list(by_name),
        {
            "messages": jsonlscan.count(),
            "first": jsonlscan.first("timestamp"),
            "last": jsonlscan.last("timestamp"),
            "cwd": jsonlscan.first("cwd"),
        },
        group_by={"file": jsonlscan.file()},
        where=_CHAT,
    )
    for error in table.stats.errors:
        logger.warning("Could not read Claude transcript", path=error.path, error=error.message)
    result: list[SessionMetadata] = []
    for name, count, first, last, cwd in table.rows:
        path = by_name[name]
        result.append(
            SessionMetadata(
                session_id=path.stem,
                path=path,
                first_timestamp=first if isinstance(first, str) else None,
                last_timestamp=last if isinstance(last, str) else None,
                cwd=cwd if isinstance(cwd, str) else None,
                message_count=int(count),
                title=extract_title(path),
            )
        )
    return result


def _session_data(meta: SessionMetadata) -> SessionData:
    """A transcript's metadata as session data."""
    from agentpool.sessions.models import SessionData

    now = get_now()
    created_at = (
        parse_iso_timestamp(meta.first_timestamp, fallback=now) if meta.first_timestamp else now
    )
    last_active = (
        parse_iso_timestamp(meta.last_timestamp, fallback=created_at)
        if meta.last_timestamp
        else created_at
    )
    return SessionData(
        session_id=meta.session_id,
        agent_name="claude_code",
        cwd=meta.cwd or "",
        created_at=created_at,
        last_active=last_active,
        metadata={"title": meta.title, "message_count": meta.message_count}
        if meta.title
        else {"message_count": meta.message_count},
    )


def _parse_session_full(session_id: str, session_path: Path) -> ParsedSession | None:
    """Parse a session file fully, including message conversion.

    This is the CPU-intensive operation that benefits from parallelization
    on free-threaded Python. It combines:
    - File I/O (reading JSONL)
    - JSON parsing
    - Pydantic validation
    - Message conversion

    Args:
        session_id: Session identifier
        session_path: Path to the JSONL session file

    Returns:
        ParsedSession with all data, or None if session is empty
    """
    entries = read_session(session_path, types=CONVERSATION_TYPES)
    if not entries:
        return None

    tool_mapping = _build_tool_id_mapping(entries)
    messages = [
        msg
        for entry in conversation(session_path, entries)
        if (msg := entry_to_chat_message(entry, session_id, tool_mapping))
    ]
    first_timestamp: datetime | None = None
    usage = RunUsage()
    response_usage: dict[str, RunUsage] = {}

    for entry in entries:  # What the user rewound still counts as usage
        msg = entry_to_chat_message(entry, session_id, tool_mapping)
        if msg is None:
            continue
        if first_timestamp is None and msg.timestamp:
            first_timestamp = msg.timestamp
        if isinstance(entry, ClaudeAssistantEntry) and entry.message.id:
            # Claude repeats the response usage on each content block. Keep the final counts.
            response_usage[entry.message.id] = msg.usage
        else:
            usage.incr(msg.usage)
    for counts in response_usage.values():
        usage.incr(counts)
    if not messages:
        return None

    return ParsedSession(
        session_id=session_id,
        path=session_path,
        entries=entries,
        tool_mapping=tool_mapping,
        messages=messages,
        first_timestamp=first_timestamp,
        usage=usage,
    )


async def _parse_sessions(sessions: list[tuple[str, Path]]) -> list[ParsedSession | None]:
    """Parse session files in a worker thread (in parallel on free-threaded builds).

    CPU-heavy (full validation of every line): on the event loop it would stall every
    other client of the server.
    """
    return await asyncio.to_thread(
        parallel_map, lambda item: _parse_session_full(item[0], item[1]), sessions
    )


def _response_rows(paths: tuple[Path, ...], cutoff: str) -> Iterable[tuple[Any, ...]]:
    """Select the final usage of each response without loading the content of the blocks."""
    timestamp = jsonlscan.field("timestamp")
    table = jsonlscan.scan(
        [str(path) for path in paths],
        {
            "file": jsonlscan.file(),
            "id": "message.id",
            "model": "message.model",
            "time": timestamp.slice(0, 13),
            **{name: f"message.usage.{key}" for name, key in _USAGE_FIELDS.items()},
        },
        where=jsonlscan.field("type").eq("assistant")
        & jsonlscan.field("message.type").eq("message")
        & timestamp.slice(0, 19).ge(cutoff),
    )
    # File order matters: later blocks can update the usage or cross an hour/day boundary.
    # Entries without a response ID are independent, even within the same file.
    responses: dict[tuple[str, str] | int, tuple[Any, ...]] = {}
    for index, row in enumerate(table.rows):
        path, message_id = row[:2]
        key = (path, message_id) if isinstance(message_id, str) and message_id else index
        responses[key] = row
    return responses.values()


def _session_stats(paths: list[Path], filters: StatsFilters) -> dict[str, dict[str, Any]]:
    """Count each Claude response once, in the time bucket of its last content block."""
    if not paths:
        return {}
    cutoff = filters.cutoff.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S")
    # Keep parallel scans, but bound the number of transcripts held in memory at once.
    rows = (
        row for batch in batched(paths, 32, strict=False) for row in _response_rows(batch, cutoff)
    )
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"usage": RunUsage(), "messages": 0, "models": set()}
    )
    for _, _, raw_model, time, *tokens in rows:
        # Missing or non-numeric counters contributed zero to jsonlscan.sum.
        inputs, outputs, reads, writes = (
            int(t) if isinstance(t, int | float) else 0 for t in tokens
        )
        model = normalize_model_name(raw_model if isinstance(raw_model, str) else "unknown")
        match filters.group_by:
            case "model":
                key = model or "unknown"
            case "hour":
                key = f"{time.replace('T', ' ')}:00"
            case "day":
                key = time[:10]
            case _:
                key = "claude"  # Default agent grouping
        entry = stats[key]
        entry["messages"] += 1
        entry["usage"] += RunUsage(
            # pydantic-ai's input_tokens includes the cache reads and writes, Anthropic's doesn't
            input_tokens=inputs + reads + writes,
            output_tokens=outputs,
            cache_read_tokens=reads,
            cache_write_tokens=writes,
        )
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

    def _sessions_containing(self, needle: str) -> Iterator[tuple[str, Path]]:
        """Yield the sessions whose transcript contains ``needle`` (e.g. a message UUID).

        A raw byte search, so only matching transcripts need to be parsed. A match is a
        candidate, not a guarantee: the text may also appear in another field.
        """
        # A JSONL line never contains a raw line break: such a needle can't be in one.
        sessions = {str(path): (session_id, path) for session_id, path in self._list_sessions()}
        if not needle or "\n" in needle or not sessions:
            return
        found = jsonlscan.search(list(sessions), needle)
        for name in found.files:
            yield sessions[name]

    def list_session_metadata(self, project_path: str | None = None) -> list[SessionMetadata]:
        """List all sessions with lightweight metadata (no full message parsing).

        This is much faster than get_sessions() as it only reads timestamps
        and message counts without validating all message content.

        Args:
            project_path: Optional project directory to filter by

        Returns:
            List of SessionMetadata objects with timestamps and counts
        """
        return _sessions_metadata([
            path for _, path in self._list_sessions(project_path=project_path)
        ])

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
        """Claude Code's sessions, the last active first (in one pass over the transcripts).

        They are the CLI's, of no agent in particular: ``agent_name`` doesn't matter.
        """
        paths = [path for _, path in self._list_sessions()]
        found = await asyncio.to_thread(_sessions_metadata, paths)  # Can be 100s of MB
        sessions = [_session_data(meta) for meta in found]
        sessions.sort(key=lambda data: data.last_active, reverse=True)
        return [data for data in sessions if cwd is None or data.cwd == cwd][:limit]

    async def load_session(self, session_id: str) -> SessionData | None:
        """Load session data from Claude storage metadata."""
        session_path = self._find_session_path(session_id)
        if not session_path:
            return None
        found = await asyncio.to_thread(_sessions_metadata, [session_path])  # Can be 100s of MB
        return _session_data(found[0]) if found else None

    async def filter_messages(self, query: SessionQuery) -> list[ChatMessage[str]]:
        """Filter messages based on query.

        Uses parallel parsing on free-threaded Python when querying
        across multiple sessions.
        """
        # Narrow session list when a specific session is requested
        if query.name:
            path = self._find_session_path(query.name)
            sessions = [(query.name, path)] if path else []
        else:
            sessions = self._list_sessions()

        if not sessions:
            return []

        parsed_sessions = await _parse_sessions(sessions)

        # Filter messages (fast, sequential)
        messages: list[ChatMessage[str]] = []
        cutoff = query.get_time_cutoff()
        until_dt = query.get_time_limit()

        for parsed in parsed_sessions:
            if parsed is None:
                continue

            for msg in parsed.messages:
                # Apply filters
                if query.agents and msg.name not in query.agents:
                    continue

                if query.since and cutoff and msg.timestamp and msg.timestamp < cutoff:
                    continue

                if until_dt and msg.timestamp and msg.timestamp > until_dt:
                    continue

                if query.contains and query.contains not in msg.content:
                    continue

                if query.roles and msg.role not in query.roles:
                    continue

                messages.append(msg)

        if len(sessions) > 1:
            now = get_now()
            messages.sort(key=lambda m: m.timestamp or now)
        return newest_messages(messages, query.limit)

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

        Uses parallel parsing on free-threaded Python for better performance
        when processing many session files.
        """
        from agentpool_storage.models import ConversationData

        # Collect session list (lightweight - no parsing)
        sessions = self._list_sessions(project_path=filters.cwd)
        if not sessions:
            return []

        parsed_sessions = [p for p in await _parse_sessions(sessions) if p is not None]
        parsed_sessions.sort(key=lambda p: p.first_timestamp or get_now(), reverse=True)

        # Filter and build results (fast, sequential), the newest first
        result: list[ConversationData] = []
        for parsed in parsed_sessions:
            # Apply filters
            if filters.agent_name and not any(
                m.name == filters.agent_name for m in parsed.messages
            ):
                continue
            if filters.since and parsed.first_timestamp and parsed.first_timestamp < filters.since:
                continue
            if filters.query and not any(mentions(m, filters.query) for m in parsed.messages):
                continue

            conv_data = ConversationData(
                id=parsed.session_id,
                agent=parsed.messages[0].name or "claude",
                title=extract_title(parsed.path),
                start_time=(parsed.first_timestamp or get_now()).isoformat(),
                messages=parsed.messages,
                token_usage=parsed.usage,
            )

            result.append(conv_data)
            if filters.limit and len(result) >= filters.limit:
                break

        return result

    async def get_session_stats(self, filters: StatsFilters) -> dict[str, dict[str, Any]]:
        """Get conversation statistics (read in a worker thread: every transcript)."""
        paths = [path for _session_id, path in self._list_sessions()]
        return await asyncio.to_thread(_session_stats, paths, filters)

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
        conv_count = 0
        msg_count = 0
        for _session_id, session_path in self._list_sessions():
            if count := count_session_messages(session_path):
                conv_count += 1
                msg_count += count
        return conv_count, msg_count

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

        # Read entries and convert to messages
        entries = read_session(session_path, types=CONVERSATION_TYPES)
        tool_mapping = _build_tool_id_mapping(entries)
        messages = [
            m
            for entry in conversation(session_path, entries)
            if (m := entry_to_chat_message(entry, session_id, tool_mapping))
        ]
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
        # If session_id is provided, search only that session; otherwise only parse the
        # transcripts that contain the UUID at all.
        sessions = (
            [(session_id, p)]
            if session_id and (p := self._find_session_path(session_id))
            else self._sessions_containing(message_id)
        )
        for sid, session_path in sessions:
            entries = read_session(session_path, types=MESSAGE_TYPES)
            tool_mapping = _build_tool_id_mapping(entries)
            for entry in entries:
                if isinstance(entry, ClaudeEntry) and entry.uuid == message_id:
                    return entry_to_chat_message(entry, sid, tool_mapping)

        return None

    async def get_message_ancestry(
        self,
        message_id: str,
        *,
        session_id: str | None = None,
    ) -> list[ChatMessage[str]]:
        """Get the ancestry chain of a message.

        Traverses parent_uuid chain to build full history.
        When session_id is provided, loads the session once and traverses in-memory.

        Args:
            message_id: UUID of the message
            session_id: Optional session ID hint for faster lookup

        Returns:
            List of messages from oldest ancestor to the specified message
        """
        # Parent chains run through attachments and system entries, not only messages.
        # Walk the parsed JSON (validating every entry of a large transcript costs far
        # more than the walk) and validate only the user and assistant messages on it.
        # Fast path: if we know the session, read it once and walk in memory. A chain that
        # leaves the session (a fork's first message points into the source session) takes
        # the slow path.
        if session_id and (session_path := self._find_session_path(session_id)):
            index = read_raw_chain_entries(session_path)
            chain = walk_raw_ancestry(index, message_id)
            parent = chain[-1].get("parentUuid") if chain else None
            if chain and (not isinstance(parent, str) or parent in index):
                tool_mapping = _tool_names_from_raw(index.values())
                return _raw_messages_to_chat(reversed(chain), session_id, tool_mapping)

        # Slow path: the chain may span sessions. Read only transcripts that contain the
        # UUID being looked up, each at most once.
        by_uuid: dict[str, tuple[str, RawEntry]] = {}
        tool_mappings: dict[str, dict[str, str]] = {}
        parsed: set[Path] = set()
        seen: set[str] = set()  # parent chains can contain cycles
        found: list[tuple[str, RawEntry]] = []
        current_id = message_id
        while current_id and current_id not in seen:
            seen.add(current_id)
            if current_id not in by_uuid:
                for sid, path in self._sessions_containing(current_id):
                    if path in parsed:
                        continue
                    parsed.add(path)
                    index = read_raw_chain_entries(path)
                    tool_mappings[sid] = _tool_names_from_raw(index.values())
                    for uuid, raw in index.items():
                        by_uuid.setdefault(uuid, (sid, raw))
                    if current_id in by_uuid:
                        break
            if (located := by_uuid.get(current_id)) is None:
                break
            found.append(located)
            parent = located[1].get("parentUuid")
            current_id = parent if isinstance(parent, str) else None
        ancestors: list[ChatMessage[str]] = []
        for sid, raw in reversed(found):
            ancestors.extend(_raw_messages_to_chat([raw], sid, tool_mappings.get(sid, {})))
        return ancestors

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
        # Read source entries
        entries = read_session(source_path)
        # Find fork point
        fork_point_id: str | None = None
        if fork_from_message_id:
            # Verify message exists
            found = False
            for entry in entries:
                if isinstance(entry, ClaudeEntry) and entry.uuid == fork_from_message_id:
                    found = True
                    fork_point_id = fork_from_message_id
                    break
            if not found:
                err = f"Message {fork_from_message_id} not found in conversation"
                raise ValueError(err)
        # Find last message
        elif msg_entries := [e for e in entries if isinstance(e, ClaudeEntry)]:
            fork_point_id = msg_entries[-1].uuid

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
