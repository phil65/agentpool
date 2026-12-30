"""The host: the pool's sessions behind the channels, and the requests clients make.

Sessions live in the pool's storage; one is loaded (its state built) when a client opens it.
A session made by another server of the pool shows up, too, under a URI made from its ID.
"""

import asyncio
import base64
import binascii
from collections import OrderedDict
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote

import anyio

from agentpool.log import get_logger
from agentpool.sessions.session import SessionOverrides
from agentpool.utils.tasks import TaskManager
from agentpool_server.ahp_server.catalog import CONFIG_PREFIX, EFFORT_KEY, Catalog
from agentpool_server.ahp_server.channels import Channels
from agentpool_server.ahp_server.content import ContentStore, Resources
from agentpool_server.ahp_server.history import restore_turns
from agentpool_server.ahp_server.models import (
    CreateSessionParams,
    DisposeSessionParams,
    HostEnvironment,
    Implementation,
    ListSessionsParams,
    ListSessionsResult,
    ModelSelection,
    ResolveSessionConfigParams,
    ResolveSessionConfigResult,
    ResourceListParams,
    ResourceReadParams,
    ResourceResolveParams,
    RootActiveSessionsChangedAction,
    RootAgentsChangedAction,
    RootState,
    SessionActiveClientRemovedAction,
    SessionActiveClientSetAction,
    SessionConfigCompletionsParams,
    SessionConfigCompletionsResult,
    SessionConfigSchema,
    SessionSummary,
)
from agentpool_server.ahp_server.reducers.status import Status
from agentpool_server.ahp_server.session import META_KEY, AHPSession
from agentpool_server.ahp_server.wire import (
    ROOT,
    InvalidParamsError,
    MethodNotFoundError,
    SessionExistsError,
    SessionNotFoundError,
    default_chat_uri,
    dump,
    file_path,
    file_uri,
    normalize_uri,
    parse_params,
    timestamp,
)


if TYPE_CHECKING:
    from pydantic import BaseModel

    from agentpool.delegation import AgentPool
    from agentpool.sessions.models import SessionData
    from agentpool.storage.manager import SessionMetadataGeneratedEvent
    from agentpool_server.ahp_server.channels import Origin
    from agentpool_server.ahp_server.connection import Connection
    from agentpool_server.ahp_server.wire import Json


logger = get_logger(__name__)

REMEMBERED_CLIENTS = 1000
"""Clients whose protocol version is kept: one that reconnects doesn't say it again."""

GOING_AWAY = 1001
"""WebSocket close code when the server stops."""

_CHAT_PREFIX = default_chat_uri("")


def _package_version() -> str | None:
    try:
        return version("agentpool")
    except PackageNotFoundError:
        return None


def _session_of_chat(chat: str) -> str | None:
    """The session URI a default chat's URI is made from."""
    if not chat.startswith(_CHAT_PREFIX):
        return None
    encoded = chat.removeprefix(_CHAT_PREFIX)
    try:
        return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode()
    except binascii.Error, UnicodeDecodeError:
        return None


def _id_in(uri: str) -> str:
    """The session ID a session's URI ends with."""
    return unquote(uri.rpartition("/")[2])


def _marks(data: SessionData) -> int:
    """Whether a stored session is read or archived."""
    match data.metadata.get(META_KEY):
        case {"marks": int(marks)}:
            return marks & (Status.IS_READ | Status.IS_ARCHIVED)
        case _:
            return 0


def _shown_title(data: SessionData) -> str:
    """What stood for the title of a session without one when it was stored."""
    match data.metadata.get(META_KEY):
        case {"title": str(title)}:
            return title
        case _:
            return "Untitled session"


class AHPHost:
    """What the clients of one server share."""

    def __init__(self, pool: AgentPool[Any], *, working_dir: str | None = None) -> None:
        """Serve the agents and sessions of ``pool``.

        Args:
            pool: The pool (entered before :meth:`start`)
            working_dir: Where sessions work that name no directory (default: the current one)
        """
        self.pool = pool
        self.working_dir = str(Path(working_dir or Path.cwd()).resolve())
        self.catalog = Catalog(pool)
        self.contents = ContentStore()
        self.resources = Resources(self.contents, self._directories)
        self.tasks = TaskManager()
        self.sessions: dict[str, AHPSession] = {}
        """The loaded sessions, by their ID."""
        agents = self.catalog.agent_infos()
        self.channels = Channels(RootState(agents=agents, active_sessions=0))
        self._connections: set[Connection] = set()
        self._versions: OrderedDict[str, str] = OrderedDict()
        """The protocol version negotiated with each client."""
        self._discovery: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        """Held while a session is created, loaded or deleted."""

    def _directories(self) -> set[str]:
        return {self.working_dir, *(session.directory for session in self.sessions.values())}

    # --- lifecycle -----------------------------------------------------------------------

    async def start(self) -> None:
        """Begin to serve (the agents' models are looked up in the background)."""
        self.pool.storage.metadata_generated.connect(self._on_metadata_generated)
        self._discovery = asyncio.create_task(self._discover_models(), name="ahp-models")

    async def stop(self) -> None:
        """Disconnect the clients and stop all turns."""
        self.pool.storage.metadata_generated.disconnect(self._on_metadata_generated)
        for connection in list(self._connections):
            connection.close(GOING_AWAY)
        sessions = list(self.sessions.values())
        for result in await asyncio.gather(*(s.close() for s in sessions), return_exceptions=True):
            if isinstance(result, BaseException):
                logger.error("Closing a session failed", exc_info=result)
        self.sessions.clear()
        await self.tasks.complete_tasks()
        if self._discovery is not None:
            self._discovery.cancel()
            await asyncio.wait([self._discovery])

    async def _discover_models(self) -> None:
        """Look up what the agents offer; clients hear of it as each is known."""

        async def discover(provider: str) -> None:
            await self.catalog.options(provider)
            self.channels.apply(ROOT, RootAgentsChangedAction(agents=self.catalog.agent_infos()))

        await asyncio.gather(*(discover(provider) for provider in self.catalog.providers()))

    async def _on_metadata_generated(self, event: SessionMetadataGeneratedEvent) -> None:
        """A title was made for a session (one the user gave stays)."""
        session = self.sessions.get(event.session_id)
        if session is not None and session.title is None and event.metadata.title:
            session.titled(event.metadata.title)
            await session.save()

    # --- clients -------------------------------------------------------------------------

    def info(self) -> Json:
        """What a client learns of the host when it connects."""
        server = Implementation(name="agentpool", version=_package_version(), title="AgentPool")
        environment = HostEnvironment(path_style="windows" if os.name == "nt" else "posix")
        return {
            "serverInfo": dump(server),
            "environment": dump(environment),
            "defaultDirectory": file_uri(self.working_dir),
        }

    def connected(self, connection: Connection, client_id: str, version: str) -> None:
        """A client is there (again)."""
        self._connections.add(connection)
        self._versions[client_id] = version
        self._versions.move_to_end(client_id)
        while len(self._versions) > REMEMBERED_CLIENTS:
            self._versions.popitem(last=False)

    def version_of(self, client_id: str) -> str | None:
        """The protocol version negotiated with a client before."""
        return self._versions.get(client_id)

    def disconnected(self, connection: Connection) -> None:
        """A connection is closed: its client isn't active any more, unless it has another."""
        self._connections.discard(connection)
        self.channels.unsubscribe(connection)
        client_id = connection.client_id
        if client_id is None or any(c.client_id == client_id for c in self._connections):
            return
        for session in self.sessions.values():
            self.left(session.uri, client_id)

    def left(self, channel: str, client_id: str) -> None:
        """A client doesn't follow a channel any more: it isn't active in that session."""
        session = next((s for s in self.sessions.values() if s.uri == channel), None)
        if session is None:
            return
        if any(client.client_id == client_id for client in session.state.active_clients):
            action = SessionActiveClientRemovedAction(client_id=client_id)
            self.channels.apply(session.uri, action)

    # --- channels ------------------------------------------------------------------------

    async def open_channel(self, channel: str) -> None:
        """Make a channel ready, loading its session if need be.

        Raises:
            SessionNotFoundError: There is no such session or chat
        """
        if channel in self.channels:
            return
        await self._load(normalize_uri(_session_of_chat(channel) or channel))
        if channel not in self.channels:
            raise SessionNotFoundError(f"No channel {channel}")

    async def dispatch(self, channel: str, action: BaseModel, origin: Origin) -> str | None:
        """Take a client's action.

        Returns:
            Why it is refused, or None if it was accepted (and applied)
        """
        for session in self.sessions.values():
            if channel in {session.uri, session.chat_uri}:
                return await session.dispatch(channel, action, origin)
        return "Not supported by this host"

    # --- sessions ------------------------------------------------------------------------

    def _uri(self, data: SessionData, provider: str) -> str:
        """A stored session's URI: the one its client chose, else one made from its ID."""
        match data.metadata.get(META_KEY):
            case {"uri": str(uri)}:
                return uri
            case _:
                return f"{provider}:/{quote(data.session_id, safe='')}"

    def _add(self, session: AHPSession) -> None:
        self.sessions[session.id] = session
        self._count_sessions()

    def _count_sessions(self) -> None:
        action = RootActiveSessionsChangedAction(active_sessions=len(self.sessions))
        self.channels.apply(ROOT, action)

    async def _load(self, uri: str) -> AHPSession:
        """The session with a URI, from storage if it isn't loaded.

        Raises:
            SessionNotFoundError: There is none
        """
        async with self._lock:
            session_id = _id_in(uri)
            if (session := self.sessions.get(session_id)) is not None and session.uri == uri:
                return session
            data = await self.pool.storage.load_session(session_id) if session_id else None
            provider = self.catalog.provider_of(data.agent_name) if data is not None else None
            if data is None or provider is None or self._uri(data, provider) != uri:
                raise SessionNotFoundError(f"No session {uri}")
            session = await self._restore(data, uri, provider)
            self._add(session)
            return session

    async def _restore(self, data: SessionData, uri: str, provider: str) -> AHPSession:
        """A stored session with its conversation, model and settings."""
        agent = self.catalog.agent(provider)
        messages = await self.pool.storage.get_session_messages(data.session_id)
        options = await self.catalog.options(provider)
        live = self.pool.sessions.get(data.session_id)
        if live is not None:
            overrides = live.overrides
        else:
            overrides = SessionOverrides.model_validate(data.metadata.get("overrides") or {})
        chosen = overrides.modes
        effort = chosen.get(options.effort_category or "")
        model = ModelSelection(
            id=overrides.model or agent.model_name or agent.name,
            config={EFFORT_KEY: effort} if effort else None,
        )
        return AHPSession(
            self,
            uri=uri,
            session_id=data.session_id,
            agent=agent,
            provider=provider,
            directory=data.cwd or self.working_dir,
            title=data.title,
            turns=restore_turns(messages, self.contents, model),
            model=model,
            config=options.config({f"{CONFIG_PREFIX}{k}": v for k, v in chosen.items()}),
            marks=_marks(data),
            created_at=data.created_at,
            modified_at=data.last_active,
        )

    async def _create(self, params: CreateSessionParams) -> None:
        """Make a session with the URI a client chose.

        It is stored with its first turn: clients make sessions ahead, and may never use them.

        Raises:
            AhpError: The URI, provider or directory can't be used
        """
        uri = normalize_uri(params.channel)
        scheme = uri.partition(":")[0]
        providers = self.catalog.providers()
        provider = params.provider or (scheme if scheme in providers else next(iter(providers)))
        agent = self.catalog.agent(provider)
        session_id = _id_in(uri)
        if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id) is None:
            raise InvalidParamsError(f"The URI doesn't end with a session ID: {uri!r}")
        directory = self.working_dir
        if params.working_directories:
            directory = str(file_path(params.working_directories[0]))
        if not await anyio.Path(directory).is_dir():
            raise InvalidParamsError(f"No such directory: {directory}")
        config = (await self.catalog.options(provider)).config(params.config)
        async with self._lock:
            if (
                session_id in self.sessions
                or await self.pool.storage.load_session(session_id) is not None
            ):
                raise SessionExistsError(f"There is a session {uri} already")
            session = AHPSession(
                self,
                uri=uri,
                session_id=session_id,
                agent=agent,
                provider=provider,
                directory=directory,
                model=ModelSelection(id=agent.model_name or agent.name),
                config=config,
            )
            problem = session.config_problem(params.config or {})
            if problem is not None:
                await session.close(save=False)
                raise InvalidParamsError(problem)
            session.settings_changed = bool(params.config)
            self._add(session)
        if params.active_client is not None:
            client = params.active_client
            self.channels.apply(uri, SessionActiveClientSetAction(active_client=client))
        self.channels.notify(ROOT, "root/sessionAdded", {"summary": dump(session.summary())})

    async def _dispose(self, uri: str) -> None:
        """Delete a session: its running turn, conversation and what the agent's backend has.

        Raises:
            SessionNotFoundError: There is none
        """
        session = await self._load(uri)
        async with self._lock:
            if self.sessions.get(session.id) is not session:
                raise SessionNotFoundError(f"No session {uri}")
            await session.close(save=False)
            for data in await self.pool.storage.list_sessions():
                if data.parent_id == session.id:
                    await self._delete_stored(data.session_id)
            await self._delete_stored(session.id)
            del self.sessions[session.id]
        self._count_sessions()
        self.channels.notify(ROOT, "root/sessionRemoved", {"session": uri})

    async def _delete_stored(self, session_id: str) -> None:
        pool = self.pool
        live = pool.sessions.remove(session_id)
        data = live.data if live else await pool.storage.load_session(session_id)
        pool.file_ops.drop_session(session_id)
        await pool.storage.delete_session(session_id)
        await pool.storage.delete_session_messages(session_id)
        if data is not None:
            await pool.delete_backend_session(data)

    async def _summaries(self) -> list[SessionSummary]:
        """All sessions of the pool's agents, except those of subagents; the latest first."""
        summaries = {session.id: session.summary() for session in self.sessions.values()}
        for data in await self.pool.storage.list_sessions():
            provider = self.catalog.provider_of(data.agent_name)
            if data.session_id in summaries or data.parent_id is not None or provider is None:
                continue
            uri = self._uri(data, provider)
            summaries[data.session_id] = SessionSummary(
                resource=uri,
                provider=provider,
                title=data.title or _shown_title(data),
                status=Status.IDLE | _marks(data),
                working_directories=[file_uri(data.cwd)] if data.cwd else None,
                created_at=timestamp(data.created_at),
                modified_at=timestamp(data.last_active),
                default_chat=default_chat_uri(uri),
            )
        return sorted(summaries.values(), key=lambda s: s.modified_at, reverse=True)

    async def _session_config(self, params: ResolveSessionConfigParams) -> BaseModel:
        """The settings a new session of a provider has."""
        provider = params.provider or next(iter(self.catalog.providers()))
        config = (await self.catalog.options(provider)).config(params.config)
        if config is None:
            schema = SessionConfigSchema(properties={})
            return ResolveSessionConfigResult(schema_=schema, values={})
        return ResolveSessionConfigResult(schema_=config.schema_, values=config.values)

    # --- requests ------------------------------------------------------------------------

    async def request(self, method: str, params: object) -> Json | None:
        """Answer a request.

        Raises:
            AhpError: It fails, or the host doesn't have the method
        """
        result: BaseModel
        match method:
            case "createSession":
                await self._create(parse_params(CreateSessionParams, params))
                return None
            case "disposeSession":
                channel = parse_params(DisposeSessionParams, params).channel
                await self._dispose(normalize_uri(channel))
                return None
            case "listSessions":
                parse_params(ListSessionsParams, params or {})
                # Not in pages: VS Code never asks for a second one
                result = ListSessionsResult(items=await self._summaries())
            case "resolveSessionConfig":
                parsed = parse_params(ResolveSessionConfigParams, params)
                result = await self._session_config(parsed)
            case "sessionConfigCompletions":  # The schema has every value already
                parse_params(SessionConfigCompletionsParams, params)
                result = SessionConfigCompletionsResult(items=[])
            case "resourceList":
                result = await self.resources.entries(parse_params(ResourceListParams, params))
            case "resourceRead":
                result = await self.resources.read(parse_params(ResourceReadParams, params))
            case "resourceResolve":
                result = await self.resources.resolve(parse_params(ResourceResolveParams, params))
            case _:
                raise MethodNotFoundError(f"This host has no {method!r}")
        return dump(result)
