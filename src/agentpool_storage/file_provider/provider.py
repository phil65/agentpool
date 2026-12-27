"""File provider implementation."""

from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict, cast

from pydantic import TypeAdapter
from pydantic_ai import FinishReason, RunUsage
from upathtools import to_upath

from agentpool.common_types import JsonValue, MessageRole
from agentpool.log import get_logger
from agentpool.messaging import ChatMessage, TokenCost
from agentpool.storage import deserialize_messages
from agentpool.utils.atomic_files import LOCAL_PROTOCOLS, atomic_write_text, file_lock
from agentpool.utils.time_utils import get_now
from agentpool_config.storage import FileStorageConfig
from agentpool_storage.base import StorageProvider


if TYPE_CHECKING:
    from collections.abc import Generator

    from yamling import FormatType

    from agentpool.sessions.models import ProjectData, SessionData
    from agentpool_config.session import SessionQuery
    from agentpool_storage.memory_provider import MemoryStorageProvider
    from agentpool_storage.models import (
        ConversationData as HistoryData,
        QueryFilters,
        StatsFilters,
    )

logger = get_logger(__name__)


class MessageData(TypedDict):
    """Data structure for storing message information."""

    message_id: str
    session_id: str
    content: str
    role: str
    timestamp: str
    name: str | None
    model: str | None
    cost: Decimal | None
    token_usage: RunUsage | None
    response_time: float | None
    provider_name: str | None
    provider_response_id: str | None
    messages: str | None
    finish_reason: FinishReason | None
    parent_id: str | None
    metadata: NotRequired[dict[str, Any]]
    """Missing in files written before it was stored."""


class ConversationData(TypedDict):
    """Data structure for storing conversation information."""

    id: str
    agent_name: str
    title: str | None
    start_time: str
    # The other fields of its `SessionData`: missing in files written before they were stored
    pool_id: NotRequired[str | None]
    project_id: NotRequired[str | None]
    parent_id: NotRequired[str | None]
    version: NotRequired[str]
    cwd: NotRequired[str | None]
    agent_type: NotRequired[str | None]
    sdk_session_id: NotRequired[str | None]
    definition_version: NotRequired[str | None]
    last_active: NotRequired[str]
    metadata: NotRequired[dict[str, Any]]


class CommandData(TypedDict):
    """Data structure for storing command information."""

    agent_name: str
    session_id: str
    command: str
    timestamp: str
    context_type: str | None
    metadata: dict[str, JsonValue]


class ProjectDataDict(TypedDict):
    """Data structure for storing project information."""

    project_id: str
    worktree: str
    name: str | None
    vcs: str | None
    config_path: str | None
    created_at: str
    last_active: str
    settings: dict[str, JsonValue]


class StorageData(TypedDict):
    """Data structure for storing storage information."""

    messages: list[MessageData]
    conversations: list[ConversationData]
    commands: list[CommandData]
    projects: list[ProjectDataDict]


def _empty() -> StorageData:
    return {"messages": [], "conversations": [], "commands": [], "projects": []}


class FileProvider(StorageProvider):
    """File-based storage using various formats.

    Automatically detects format from file extension or uses specified format.
    Supported formats: YAML (.yml, .yaml), JSON (.json)

    Several processes can use the same file: it is read again when another one has changed
    it, and changed under a lock (local files only), always starting from what is stored.
    """

    can_load_history = True

    def __init__(self, config: FileStorageConfig | None = None) -> None:
        """Initialize file provider.

        Args:
            config: Configuration for provider
        """
        config = config or FileStorageConfig(path=".")
        super().__init__(config)
        self.path = to_upath(config.path)
        self.format: FormatType = config.format
        self.encoding = config.encoding
        self._data: StorageData = _empty()
        self._version: tuple[int, ...] | None = None
        """The version of the file `_data` was read from or written to (None: no file, `()`:
        `_data` is not what is stored)."""
        self._refresh()

    def _file_version(self) -> tuple[int, ...] | None:
        """What tells one version of the file from another (None: there is no file)."""
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return (stat.st_mtime_ns, stat.st_size, stat.st_ino)

    def _is_current(self) -> bool:
        """Whether `_data` is what is stored. Only local files tell reliably."""
        is_local = self.path.protocol in LOCAL_PROTOCOLS
        return is_local and self._file_version() == self._version

    def _load(self) -> None:
        """Read the file (under the lock) if another process has changed it."""
        import yamling

        if self._is_current():
            return
        version = self._file_version()
        self._data = (
            yamling.load_file(self.path, self.format, verify_type=StorageData)
            if version is not None
            else _empty()
        )
        self._version = version

    def _refresh(self) -> None:
        """Bring `_data` up to date for reading it."""
        if not self._is_current():
            with file_lock(self.path):
                self._load()

    @contextmanager
    def _changing(self) -> Generator[None]:
        """Change what is stored: `_data` is up to date, and stays so until the end.

        Not reentrant, and nothing may be awaited in it: waiting for the lock blocks.
        """
        with file_lock(self.path):
            self._load()
            try:
                yield
            except BaseException:  # The change was not stored: read the file again
                self._version = ()
                raise

    def _save(self) -> None:
        """Save current data to file (in `_changing`)."""
        import yamling
        from yamling.consts import FORMAT_MAPPING

        mode = (
            FORMAT_MAPPING.get(self.path.suffix.lower()) if self.format == "auto" else self.format
        )
        if mode is None:
            raise ValueError(f"Could not determine format from file extension: {self.path}")
        atomic_write_text(self.path, yamling.dump(self._data, mode))
        self._version = self._file_version()

    def _conversation(self, session_id: str) -> ConversationData | None:
        """The entry of a session (the first one: older files can have several)."""
        return next((c for c in self._data["conversations"] if c["id"] == session_id), None)

    async def filter_messages(self, query: SessionQuery) -> list[ChatMessage[str]]:
        """Filter messages based on query."""
        self._refresh()
        messages = []
        for msg in self._data["messages"]:
            # Apply filters
            if query.name and msg["session_id"] != query.name:
                continue
            if query.agents and msg["name"] not in query.agents:
                continue
            cutoff = query.get_time_cutoff()
            timestamp = datetime.fromisoformat(msg["timestamp"])
            if query.since and cutoff and (timestamp < cutoff):
                continue
            if (until := query.get_time_limit()) and timestamp > until:
                continue
            if query.contains and query.contains not in msg["content"]:
                continue
            if query.roles and msg["role"] not in query.roles:
                continue
            messages.append(_to_chat_message(msg))

        # A limit keeps the newest messages
        return messages[-query.limit :] if query.limit else messages

    async def log_message(self, *, message: ChatMessage[Any]) -> None:
        """Log a new message."""
        with self._changing():
            from agentpool.storage.serialization import serialize_messages

            self._data["messages"].append({
                "session_id": message.session_id or "",
                "message_id": message.message_id,
                "content": str(message.content),
                "role": message.role,
                "timestamp": get_now().isoformat(),
                "name": message.name,
                "model": message.model_name,
                "cost": Decimal(info.total_cost) if (info := message.cost_info) else None,
                "token_usage": message.usage,
                "response_time": message.response_time,
                "provider_name": message.provider_name,
                "provider_response_id": message.provider_response_id,
                "messages": serialize_messages(message.messages),
                "finish_reason": message.finish_reason,
                "parent_id": message.parent_id,
                "metadata": dict(message.metadata),
            })
            self._save()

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
        """Log a new conversation (idempotent)."""
        with self._changing():
            if self._conversation(session_id) is not None:
                return
            conversation = ConversationData(
                id=session_id,
                agent_name=node_name,
                title=None,
                start_time=(start_time or get_now()).isoformat(),
                agent_type=agent_type,
                definition_version=definition_version,
                parent_id=parent_id,
            )
            self._data["conversations"].append(conversation)
            self._save()

    async def update_session_title(self, session_id: str, title: str) -> None:
        """Update the title of a conversation."""
        with self._changing():
            if (conv := self._conversation(session_id)) is not None:
                conv["title"] = title
                self._save()

    async def get_session_title(self, session_id: str) -> str | None:
        """Get the title of a conversation."""
        self._refresh()
        conv = self._conversation(session_id)
        return conv.get("title") if conv else None

    async def get_session_messages(
        self,
        session_id: str,
        *,
        include_ancestors: bool = False,
    ) -> list[ChatMessage[str]]:
        """Get all messages for a session."""
        self._refresh()
        messages = [
            _to_chat_message(msg)
            for msg in self._data["messages"]
            if msg["session_id"] == session_id
        ]
        # Sort by timestamp
        now = get_now()
        messages.sort(key=lambda m: m.timestamp or now)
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
        """Get a single message by ID."""
        self._refresh()
        return next(
            (
                _to_chat_message(m)
                for m in self._data["messages"]
                if m.get("message_id") == message_id
            ),
            None,
        )

    async def get_message_ancestry(
        self,
        message_id: str,
        *,
        session_id: str | None = None,
    ) -> list[ChatMessage[str]]:
        """Get the ancestry chain of a message. Stops at a cycle."""
        ancestors: list[ChatMessage[str]] = []
        current_id: str | None = message_id
        seen: set[str] = set()
        while current_id and current_id not in seen:
            seen.add(current_id)
            msg = await self.get_message(current_id, session_id=session_id)
            if not msg:
                break
            ancestors.append(msg)
            current_id = msg.parent_id

        # Reverse to get oldest first
        ancestors.reverse()
        return ancestors

    async def fork_conversation(
        self,
        *,
        source_session_id: str,
        new_session_id: str,
        fork_from_message_id: str | None = None,
        new_agent_name: str | None = None,
    ) -> str | None:
        """Fork a conversation at a specific point."""
        with self._changing():
            # Find source conversation
            source_conv = self._conversation(source_session_id)
            if not source_conv:
                raise ValueError(f"Source conversation not found: {source_session_id}")

            # Determine fork point
            fork_point_id: str | None = None
            if fork_from_message_id:
                # Verify message exists in source conversation
                msg_exists = any(
                    m.get("message_id") == fork_from_message_id
                    and m["session_id"] == source_session_id
                    for m in self._data["messages"]
                )
                if not msg_exists:
                    err = f"Message {fork_from_message_id} not found in conversation"
                    raise ValueError(err)
                fork_point_id = fork_from_message_id
            else:
                # Find last message in source conversation
                conv_messages = [
                    m for m in self._data["messages"] if m["session_id"] == source_session_id
                ]
                if conv_messages:
                    conv_messages.sort(
                        key=lambda m: (
                            datetime.fromisoformat(m["timestamp"])
                            if m.get("timestamp")
                            else get_now()
                        )
                    )
                    fork_point_id = conv_messages[-1].get("message_id")

            # Create new conversation
            agent_name = new_agent_name or source_conv["agent_name"]
            title = (
                f"{source_conv.get('title') or 'Conversation'} (fork)"
                if source_conv.get("title")
                else None
            )
            new_conv = ConversationData(
                id=new_session_id,
                agent_name=agent_name,
                title=title,
                start_time=get_now().isoformat(),
            )
            self._data["conversations"].append(new_conv)
            self._save()
            return fork_point_id

    async def log_command(
        self,
        *,
        agent_name: str,
        session_id: str,
        command: str,
        context_type: type | None = None,
        metadata: dict[str, JsonValue] | None = None,
    ) -> None:
        """Log a command execution."""
        with self._changing():
            cmd = CommandData(
                agent_name=agent_name,
                session_id=session_id,
                command=command,
                context_type=context_type.__name__ if context_type else None,
                metadata=metadata or {},
                timestamp=get_now().isoformat(),
            )
            self._data["commands"].append(cmd)
            self._save()

    async def get_commands(
        self,
        agent_name: str,
        session_id: str,
        *,
        limit: int | None = None,
        current_session_only: bool = False,
    ) -> list[str]:
        """Get command history."""
        self._refresh()
        commands = []
        for cmd in reversed(self._data["commands"]):  # newest first
            if current_session_only and cmd["session_id"] != session_id:
                continue
            if not current_session_only and cmd["agent_name"] != agent_name:
                continue
            commands.append(cmd["command"])
            if limit and len(commands) >= limit:
                break
        return commands

    async def reset(self, *, agent_name: str | None = None, hard: bool = False) -> tuple[int, int]:
        """Reset stored data."""
        with self._changing():
            # Get counts first
            conv_count, msg_count = self._counts(agent_name)

            if hard:
                if agent_name:
                    raise ValueError("Hard reset cannot be used with agent_name")
                # Clear everything
                self._data = _empty()
                self._save()
                return conv_count, msg_count

            if agent_name:
                # Filter out data for specific agent (collect its session ids first)
                ids = {
                    c["id"] for c in self._data["conversations"] if c["agent_name"] == agent_name
                }
                self._data["conversations"] = [
                    c for c in self._data["conversations"] if c["agent_name"] != agent_name
                ]
                self._data["messages"] = [
                    m for m in self._data["messages"] if m["session_id"] not in ids
                ]
            else:
                # Clear all
                self._data["messages"].clear()
                self._data["conversations"].clear()
                self._data["commands"].clear()

            self._save()
            return conv_count, msg_count

    def _in_memory(self) -> MemoryStorageProvider:
        """The stored conversations in the provider that queries them."""
        from agentpool_storage.memory_provider import MemoryStorageProvider

        self._refresh()
        memory = MemoryStorageProvider()
        memory.messages = [_to_chat_message(msg) for msg in self._data["messages"]]
        memory.conversations = [
            {**conv, "start_time": datetime.fromisoformat(conv["start_time"])}
            for conv in self._data["conversations"]
        ]
        return memory

    async def get_sessions(self, filters: QueryFilters) -> list[HistoryData]:
        """Get filtered conversations with their messages, the newest first."""
        return await self._in_memory().get_sessions(filters)

    async def get_session_stats(self, filters: StatsFilters) -> dict[str, dict[str, Any]]:
        """Get usage statistics."""
        return await self._in_memory().get_session_stats(filters)

    async def get_session_counts(self, *, agent_name: str | None = None) -> tuple[int, int]:
        """Get conversation and message counts."""
        self._refresh()
        return self._counts(agent_name)

    def _counts(self, agent_name: str | None) -> tuple[int, int]:
        if agent_name:
            conv_count = sum(
                1 for c in self._data["conversations"] if c["agent_name"] == agent_name
            )
            msg_count = sum(
                1
                for m in self._data["messages"]
                if m["session_id"]
                in {c["id"] for c in self._data["conversations"] if c["agent_name"] == agent_name}
            )
        else:
            conv_count = len(self._data["conversations"])
            msg_count = len(self._data["messages"])

        return conv_count, msg_count

    async def delete_session_messages(self, session_id: str) -> int:
        """Delete all messages for a session."""
        with self._changing():
            original_count = len(self._data["messages"])
            self._data["messages"] = [
                m for m in self._data["messages"] if m["session_id"] != session_id
            ]
            deleted = original_count - len(self._data["messages"])
            if deleted > 0:
                self._save()
            return deleted

    # Project methods

    def _to_project_data(self, data: ProjectDataDict) -> ProjectData:
        """Convert dict to ProjectData."""
        from agentpool.sessions.models import ProjectData

        return ProjectData(
            project_id=data["project_id"],
            worktree=data["worktree"],
            name=data["name"],
            vcs=data["vcs"],
            config_path=data["config_path"],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_active=datetime.fromisoformat(data["last_active"]),
            settings=data["settings"],
        )

    def _to_project_dict(self, project: ProjectData) -> ProjectDataDict:
        """Convert ProjectData to dict."""
        return ProjectDataDict(
            project_id=project.project_id,
            worktree=project.worktree,
            name=project.name,
            vcs=project.vcs,
            config_path=project.config_path,
            created_at=project.created_at.isoformat(),
            last_active=project.last_active.isoformat(),
            settings=project.settings,
        )

    async def save_project(self, project: ProjectData) -> None:
        """Save or update a project."""
        with self._changing():
            # Remove existing if present
            self._data["projects"] = [
                p for p in self._data.get("projects", []) if p["project_id"] != project.project_id
            ]
            # Add new/updated
            self._data["projects"].append(self._to_project_dict(project))
            self._save()
            logger.debug("Saved project", project_id=project.project_id)

    async def get_project(self, project_id: str) -> ProjectData | None:
        """Get a project by ID."""
        self._refresh()
        for p in self._data.get("projects", []):
            if p["project_id"] == project_id:
                return self._to_project_data(p)
        return None

    async def get_project_by_worktree(self, worktree: str) -> ProjectData | None:
        """Get a project by worktree path."""
        self._refresh()
        for p in self._data.get("projects", []):
            if p["worktree"] == worktree:
                return self._to_project_data(p)
        return None

    async def get_project_by_name(self, name: str) -> ProjectData | None:
        """Get a project by friendly name."""
        self._refresh()
        for p in self._data.get("projects", []):
            if p["name"] == name:
                return self._to_project_data(p)
        return None

    async def list_projects(self, limit: int | None = None) -> list[ProjectData]:
        """List all projects, ordered by last_active descending."""
        self._refresh()
        projects = sorted(
            self._data.get("projects", []),
            key=lambda p: p["last_active"],
            reverse=True,
        )
        if limit is not None:
            projects = projects[:limit]
        return [self._to_project_data(p) for p in projects]

    async def delete_project(self, project_id: str) -> bool:
        """Delete a project."""
        with self._changing():
            original_count = len(self._data.get("projects", []))
            self._data["projects"] = [
                p for p in self._data.get("projects", []) if p["project_id"] != project_id
            ]
            deleted = original_count > len(self._data["projects"])
            if deleted:
                self._save()
                logger.debug("Deleted project", project_id=project_id)
            return deleted

    async def touch_project(self, project_id: str) -> None:
        """Update project's last_active timestamp."""
        with self._changing():
            for p in self._data.get("projects", []):
                if p["project_id"] == project_id:
                    p["last_active"] = get_now().isoformat()
                    self._save()
                    return

    # Session data methods

    async def save_session(self, data: SessionData) -> None:
        """Save or update session data.

        Updating an existing session keeps its creation time, and a missing title never
        clears a stored one.
        """
        with self._changing():
            conv = self._conversation(data.session_id)
            if conv is None:
                conv = ConversationData(
                    id=data.session_id,
                    agent_name=data.agent_name,
                    title=None,
                    start_time=data.created_at.isoformat(),
                )
                self._data["conversations"].append(conv)
            stored = data.model_dump(mode="json", exclude={"session_id", "created_at"})
            # The conversation's title is canonical; `load_session` re-adds it to the metadata
            stored["metadata"].pop("title", None)
            conv.update(cast("ConversationData", stored))
            if data.title is not None:
                conv["title"] = data.title
            self._save()

    async def load_session(self, session_id: str) -> SessionData | None:
        """Load session data by ID."""
        self._refresh()
        if (conv := self._conversation(session_id)) is None:
            return None
        times = [m["timestamp"] for m in self._data["messages"] if m["session_id"] == session_id]
        return _to_session_data(conv, last_message=times[-1] if times else None)

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session and its messages."""
        with self._changing():
            conversations = [c for c in self._data["conversations"] if c["id"] != session_id]
            messages = [m for m in self._data["messages"] if m["session_id"] != session_id]
            deleted = len(conversations) < len(self._data["conversations"])
            if deleted or len(messages) < len(self._data["messages"]):
                self._data["conversations"] = conversations
                self._data["messages"] = messages
                self._save()
            return deleted

    async def list_session_ids(
        self,
        pool_id: str | None = None,
        agent_name: str | None = None,
    ) -> list[str]:
        """List session IDs, most recently active first."""
        return [
            data.session_id
            for data in await self.list_sessions(agent_name=agent_name)
            if pool_id is None or data.pool_id == pool_id
        ]

    async def list_sessions(
        self,
        *,
        agent_name: str | None = None,
        cwd: str | None = None,
        limit: int | None = None,
    ) -> list[SessionData]:
        """Sessions, most recently active first, with their titles."""
        self._refresh()
        last_messages = {m["session_id"]: m["timestamp"] for m in self._data["messages"]}
        conversations: dict[str, ConversationData] = {}
        for conv in self._data["conversations"]:
            conversations.setdefault(conv["id"], conv)
        sessions = [
            _to_session_data(conv, last_message=last_messages.get(session_id))
            for session_id, conv in conversations.items()
            if agent_name is None or conv["agent_name"] == agent_name
        ]
        sessions = [data for data in sessions if cwd is None or data.cwd == cwd]
        sessions.sort(key=lambda data: data.last_active, reverse=True)
        return sessions[:limit]

    async def update_sdk_session_id(self, session_id: str, sdk_session_id: str | None) -> None:
        """Update the external SDK session ID for a session."""
        with self._changing():
            if (conv := self._conversation(session_id)) is not None:
                conv["sdk_session_id"] = sdk_session_id
                self._save()


def _to_session_data(conv: ConversationData, *, last_message: str | None) -> SessionData:
    """The session of a stored conversation (its title in the metadata).

    One that was only logged has no time of its last activity: its last message's counts.
    """
    from agentpool.sessions.models import SessionData

    stored = {key: value for key, value in conv.items() if key not in {"id", "title", "start_time"}}
    if (title := conv.get("title")) is not None:
        stored["metadata"] = {**conv.get("metadata", {}), "title": title}
    return SessionData.model_validate({
        "last_active": last_message or conv["start_time"],
        **stored,
        "session_id": conv["id"],
        "created_at": conv["start_time"],
    })


def _to_chat_message(msg: MessageData) -> ChatMessage[str]:
    """Convert stored message data to ChatMessage."""
    cost = msg.get("cost")
    cost_info = TokenCost(total_cost=Decimal(str(cost))) if cost is not None else None
    # Build kwargs, only including timestamp/message_id if they have values
    kwargs: dict[str, Any] = {
        "content": msg["content"],
        "role": cast(MessageRole, msg["role"]),
        "name": msg.get("name"),
        "model_name": msg.get("model"),
        "cost_info": cost_info,
        "usage": TypeAdapter(RunUsage).validate_python(msg["token_usage"])
        if msg["token_usage"]
        else RunUsage(),
        "response_time": msg.get("response_time"),
        "provider_name": msg.get("provider_name"),
        "provider_response_id": msg.get("provider_response_id"),
        "parent_id": msg.get("parent_id"),
        "session_id": msg.get("session_id"),
        "messages": deserialize_messages(msg.get("messages")),
        "finish_reason": msg.get("finish_reason"),
        "metadata": msg.get("metadata", {}),
    }
    if msg.get("timestamp"):
        kwargs["timestamp"] = datetime.fromisoformat(msg["timestamp"])
    if msg.get("message_id"):
        kwargs["message_id"] = msg["message_id"]
    return ChatMessage[str](**kwargs)
