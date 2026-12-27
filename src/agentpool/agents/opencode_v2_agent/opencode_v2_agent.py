"""OpenCode V2 agent - wraps an OpenCode v2.3+ HTTP/SSE server."""

import asyncio
from collections import deque
from contextlib import nullcontext, suppress
from contextvars import Context, copy_context
from http import HTTPStatus
import os
from pathlib import Path
import secrets
import socket
import time
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, cast
from uuid import uuid4
import weakref

from anyenv.processes import hard_kill
import anyio
import httpx2
from pydantic import ValidationError

from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.capabilities import AgentCapabilities
from agentpool.agents.events import (
    NoticeEvent,
    RunStartedEvent,
    SteerInsertedEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
    UserMessageEvent,
)
from agentpool.agents.events.reconstructor import MessageReconstructor
from agentpool.agents.exceptions import AgentNotInitializedError, UnsupportedOperationError
from agentpool.agents.opencode_v2_agent.converters import (
    elicitation_to_form_answer,
    form_to_elicitation,
    format_model_ref,
    from_usage_info,
    mcp_config_to_v2,
    owner_metadata,
    owner_of,
    parse_model_ref,
    sanitize_mcp_name,
    to_agent_model_info,
    to_mcp_server_status,
    to_message_event,
    to_session_data,
    user_content_to_prompt_body,
    v2_messages_to_chat_messages,
)
from agentpool.agents.opencode_v2_agent.events import V2EventTracker
from agentpool.agents.opencode_v2_agent.session_state import IdleTurn, V2SessionState, V2Turn
from agentpool.agents.prompt_injection import SteerHandle
from agentpool.agents.runtime import activate
from agentpool.log import get_logger
from agentpool.messaging import ChatMessage
from agentpool.messaging.messages import TokenCost
from agentpool.sessions.environment import current_session_environment, use_session_environment
from agentpool.tools.decisions import Approve, Deny
from agentpool.utils import identifiers
from agentpool.utils.subprocess_utils import resolve_windows_command
from opencode_v2_sdk.client import InvalidV2Event, OpenCodeV2Client, OpenCodeV2Error
from opencode_v2_sdk.models import (
    FormCreated,
    LocationPublicRef,
    McpRemoteConfigEncoded,
    PermissionAsked,
    PermissionRule,
    SessionCreateBody,
    SessionCreated,
    SessionExecutionStarted,
    SessionInboxCancelled,
    SessionInboxDelivered,
    SessionInboxEnqueued,
    SessionInboxUser,
    SessionPromptBody,
    SessionRenamed,
    SessionUpdateBody,
    TuiToastShow,
    V2EventServerConnected,
)


if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
    from types import TracebackType

    from exxec import ExecutionEnvironment
    from pydantic_ai import UserContent
    from slashed import BaseCommand

    from agentpool.agents.auth import AuthStatus
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.modes import ConfigOption
    from agentpool.agents.quota import QuotaStatus
    from agentpool.common_types import AnyEventHandlerType, MCPServerStatus, StrPath
    from agentpool.delegation import AgentPool
    from agentpool.hooks import AgentHooks
    from agentpool.llm.model_info import ModelInfo as AgentModelInfo
    from agentpool.messaging import MessageHistory
    from agentpool.messaging.compaction import CompactionPipeline
    from agentpool.models.opencode_v2_agents import (
        OpenCodePermissionMode,
        OpenCodePermissionRuleConfig,
        OpenCodeV2AgentConfig,
    )
    from agentpool.resource_providers import ResourceProvider
    from agentpool.sessions import Session, SessionData
    from agentpool.ui.base import InputProvider
    from agentpool_config.events import EventConfig
    from agentpool_config.mcp_server import MCPServerConfig
    from opencode_v2_sdk.client import PermissionDecision
    from opencode_v2_sdk.models import (
        AgentInfo,
        FormInfo1,
        McpLocalConfigEncoded,
        ModelInfo,
        PermissionAskedData,
        SessionContextUsageInfo,
        SessionContextUsageRawInfo,
        SessionInfo,
    )


logger = get_logger(__name__)

STDERR_TAIL_LINES = 50
"""Lines of ``opencode serve``'s stderr kept for error messages."""

_SSE_CONNECT_WAIT_SECONDS = 0.5
_SSE_RECONNECT_DELAY_SECONDS = 0.25
"""Delay before reconnecting the event stream; doubles per failed attempt in a row."""
_SSE_RECONNECT_MAX_DELAY_SECONDS = 5.0
_STREAM_CLOSED = object()

SESSION_META_KEY = "ai.opencode/sessionID"
"""Key of an MCP tool call's ``_meta`` under which OpenCode names the calling session."""


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


class OpenCodeV2Agent[TDeps = None](BaseAgent[TDeps, str]):
    """Agent backed by an OpenCode V2 (v2.3+) HTTP/SSE server.

    Either spawns and manages a private ``opencode serve`` process or connects
    to an existing OpenCode V2 server at ``url``. One AgentPool session maps to
    one OpenCode V2 session, streaming live events from ``GET /api/event`` while
    bridging permissions, forms, and AgentPool toolsets (via MCP).

    Turns of different sessions run concurrently over the one server and event stream.
    Settings set within a session (``use_session``) are that session's. OpenCode connects
    MCP servers per directory, not per session: the bridge finds the turn of a tool call
    by the session OpenCode names in the request (:data:`SESSION_META_KEY`).
    """

    AGENT_TYPE: ClassVar = "opencode_v2"
    CAPABILITIES: ClassVar[AgentCapabilities] = AgentCapabilities(
        native_steer=True,
        multimodal_input=True,
        live_model_discovery=True,
        native_compaction=True,
        native_fork=True,
        concurrent_sessions=True,  # An OpenCode session per session over one event stream
        background_events=True,
        quota=True,  # The OpenCode Go plan's usage meters, read on request
    )
    TITLES_OWN_SESSIONS: ClassVar = True

    def __init__(
        self,
        *,
        url: str | None = None,
        password: str | None = None,
        command: str = "opencode",
        startup_timeout: float = 15.0,
        headers: dict[str, str] | None = None,
        env_vars: dict[str, str] | None = None,
        agent: str | None = None,
        model: str | None = None,
        variant: str | None = None,
        permission_mode: OpenCodePermissionMode = "allow",
        permissions: Sequence[OpenCodePermissionRuleConfig] | None = None,
        toolsets: list[ResourceProvider] | None = None,
        client: OpenCodeV2Client | None = None,
        session_id: str | None = None,
        deps_type: type[TDeps] | None = None,
        name: str = "opencode_v2",
        description: str | None = None,
        display_name: str | None = None,
        mcp_servers: Sequence[str | MCPServerConfig] | None = None,
        env: ExecutionEnvironment | StrPath | None = None,
        agent_pool: AgentPool[Any] | None = None,
        enable_logging: bool = True,
        event_configs: Sequence[EventConfig] | None = None,
        input_provider: InputProvider | None = None,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        commands: Sequence[BaseCommand] | None = None,
        hooks: AgentHooks | None = None,
    ) -> None:
        """Create an OpenCode V2 agent; connects or spawns ``opencode serve`` on enter.

        Args:
            url: Base URL of an existing OpenCode V2 server (spawns one when omitted)
            password: Basic-auth password for ``url``
            command: Executable name/path for ``opencode serve`` when ``url`` is omitted
            startup_timeout: Seconds to wait for a managed server to accept ``/api/info``
            headers: Additional HTTP headers sent with API requests
            env_vars: Extra environment variables for a managed ``opencode serve`` subprocess
            agent: OpenCode agent ID to select on the session
            model: Model ID (``provider/model`` or bare model ID)
            variant: Model variant (e.g. reasoning effort)
            permission_mode: Tool permission handling (``allow``, ``ask``, ``deny``)
            permissions: Explicit OpenCode V2 permission rules (overrides ``permission_mode`` rules)
            toolsets: AgentPool resource providers exposed via an in-process MCP bridge
            client: Pre-configured ``OpenCodeV2Client`` (its owner manages lifecycle)
            session_id: Existing OpenCode V2 session ID to resume on connect
            deps_type: Dependency type
            name: Agent name
            description: Agent description
            display_name: Human-readable display name
            mcp_servers: External MCP server configurations registered on the server
            env: Execution environment or working directory path
            agent_pool: Pool owning this agent
            enable_logging: Whether to log to storage
            event_configs: Event trigger configurations
            input_provider: Provider for tool confirmations and form elicitations
            event_handlers: Stream event handlers
            commands: Slash commands
            hooks: Agent lifecycle hooks
        """
        from agentpool.mcp_server.tool_bridge import ToolManagerBridge
        from agentpool_config.mcp_server import BaseMCPServerConfig

        super().__init__(
            name=name,
            deps_type=deps_type,
            description=description,
            display_name=display_name,
            agent_pool=agent_pool,
            enable_logging=enable_logging,
            event_configs=event_configs,
            env=env,
            input_provider=input_provider,
            event_handlers=event_handlers,
            commands=commands,
            hooks=hooks,
        )
        self._url = url
        self._password = password
        self._command = command
        self._startup_timeout = startup_timeout
        self._headers = dict(headers or {})
        self._env_vars = dict(env_vars or {})
        # Settings of the agent; a session's own where set within it (see the properties)
        self._own_opencode_agent = agent
        self._own_model = model
        self._own_variant = variant
        self._own_permission_mode: OpenCodePermissionMode = permission_mode
        self._explicit_permissions = list(permissions) if permissions is not None else None
        self._toolsets = toolsets or []
        self._external_mcp_servers = [
            BaseMCPServerConfig.from_string(s) if isinstance(s, str) else s
            for s in mcp_servers or []
        ]
        self._tool_bridge = ToolManagerBridge(node=self, find_route=self._find_route)
        self._bridge_started = False
        self._mcp_configs: list[tuple[str, McpLocalConfigEncoded | McpRemoteConfigEncoded]] = []
        """MCP servers for our sessions: the bridge and the configured ones."""
        self._mcp_registered: dict[str, list[str]] = {}
        """Names registered on the server, by directory."""
        self._mcp_ready: set[str] = set()
        """Directories whose registration is done."""
        self._mcp_lock = asyncio.Lock()

        self._client = client
        self._owns_client = client is None
        self._process: Process | None = None
        self._stderr_tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        """The last lines ``opencode serve`` wrote to stderr (for errors)."""
        self._stderr_task: asyncio.Task[None] | None = None
        self._sdk_session_id = session_id
        self._cached_models: list[ModelInfo] | None = None
        self._own_active_model: str | None = model
        """Model of the default session, as last known."""

        # Event stream of the server (all sessions), and what it is distributed to
        self._sse_task: asyncio.Task[None] | None = None
        self._sse_ready = asyncio.Event()
        self._sse_error: BaseException | None = None
        self._turns: dict[str, V2Turn] = {}
        """Running turns, by OpenCode session."""
        self._subagents: dict[str, str] = {}
        """Sessions of subagents our turns started: the session of ours each descends from.
        Also after the turn: they go on in the background, and still ask for permissions."""
        self._states: dict[str, V2SessionState] = {}
        """OpenCode sessions bound to ours, least recently used first."""
        self._interaction_tasks: set[asyncio.Task[Any]] = set()

    # --- Settings: per session when set within one (``use_session``), else the agent's ---

    @property
    def _model(self) -> str | None:
        return self._session_model() or self._own_model

    @_model.setter
    def _model(self, value: str) -> None:
        if not self._set_session_model(value):
            self._own_model = value

    @property
    def _variant(self) -> str | None:
        value = self._session_mode("thought_level")
        return (value or None) if value is not None else self._own_variant

    @_variant.setter
    def _variant(self, value: str | None) -> None:
        if not self._set_session_mode("thought_level", value or ""):  # "": the model's default
            self._own_variant = value

    @property
    def _opencode_agent(self) -> str | None:
        return self._session_mode("agent") or self._own_opencode_agent

    @_opencode_agent.setter
    def _opencode_agent(self, value: str) -> None:
        if not self._set_session_mode("agent", value):
            self._own_opencode_agent = value

    @property
    def _permission_mode(self) -> OpenCodePermissionMode:
        value = self._session_mode("mode")
        if value is not None:
            return cast("OpenCodePermissionMode", value)
        return self._own_permission_mode

    @_permission_mode.setter
    def _permission_mode(self, value: OpenCodePermissionMode) -> None:
        """Choosing a mode replaces configured rules: the mode's one rule applies."""
        if not self._set_session_mode("mode", value):
            self._own_permission_mode = value
            self._explicit_permissions = None

    @property
    def _active_permissions(self) -> list[OpenCodePermissionRuleConfig] | None:
        """The configured rules, unless a mode was chosen for the session acting."""
        return self._explicit_permissions if self._session_mode("mode") is None else None

    @property
    def _active_model_name(self) -> str | None:
        """Model of the session acting, as last known (None before it has one)."""
        if self._explicit_session is None:
            return self._own_active_model
        state = self._states.get(self._sdk_session_id or "")
        return state.active_model if state is not None else None

    @_active_model_name.setter
    def _active_model_name(self, value: str | None) -> None:
        if self._explicit_session is None:
            self._own_active_model = value
        elif (state := self._states.get(self._sdk_session_id or "")) is not None:
            state.active_model = value

    # --- OpenCode sessions bound to ours ---------------------------------------------

    def _bind_state(self, v2_session_id: str) -> V2SessionState:
        """Make ``v2_session_id`` the OpenCode session of the session acting."""
        self._sdk_session_id = v2_session_id
        for dead in [sid for sid in self._states if self._live_state(sid) is None]:
            del self._states[dead]
            if dead not in self._turns:
                self._tool_bridge.drop_route(dead)
            for child in [c for c, parent in self._subagents.items() if parent == dead]:
                del self._subagents[child]
        state = self._states.pop(v2_session_id, None) or V2SessionState(v2_session_id)
        session = self._explicit_session
        state.owner = weakref.ref(session) if session is not None else None
        self._states[v2_session_id] = state  # Last: the most recently used one
        return state

    def _live_state(self, v2_session_id: str) -> V2SessionState | None:
        """The binding of ``v2_session_id``, if its session still exists and still uses it."""
        if (state := self._states.get(v2_session_id)) is None:
            return None
        if state.owner is None:
            return state if self._own_sdk_session_id == v2_session_id else None
        if (session := state.owner()) is None or session.sdk_session_id != v2_session_id:
            return None
        # Closed or dropped: something (its idle runtime) may still hold the object
        if self.agent_pool is not None and session.session_id not in self.agent_pool.sessions:
            return None
        return state

    async def _find_route(self, meta: Mapping[str, Any]) -> str | None:
        """Bridge route of a tool call: the OpenCode session whose turn it belongs to."""
        session_id = meta.get(SESSION_META_KEY)
        if not isinstance(session_id, str):  # Not named: clear only if just one turn runs
            return next(iter(self._turns)) if len(self._turns) == 1 else None
        return await self._find_parent(session_id)

    def _known_parent(self, v2_session_id: str) -> str | None:
        """:meth:`_find_parent` without asking the server."""
        if v2_session_id in self._turns:
            return v2_session_id
        parent = self._subagents.get(v2_session_id)
        return parent if parent in self._turns or self._live_state(parent or "") else None

    async def _find_parent(self, v2_session_id: str) -> str | None:
        """The OpenCode session of ours in whose turn ``v2_session_id`` acts.

        Itself while a turn of ours runs on it; for a subagent's session the one it
        descends from (whose turn may have ended by now). None for others, e.g. sessions
        of another client of the server.
        """
        current: str | None = v2_session_id
        seen: list[str] = []
        while current is not None and current not in seen:
            if (parent := self._known_parent(current)) is not None:
                self._subagents |= dict.fromkeys(seen, parent)
                return parent
            seen.append(current)
            try:
                current = (await self._require_client().get_session(current)).parent_id
            except (OpenCodeV2Error, httpx2.HTTPError) as exc:
                self.log.warning(
                    "Failed to look up an OpenCode V2 session",
                    v2_session_id=current,
                    error=str(exc),
                )
                return None
        return None

    @classmethod
    def from_config(
        cls,
        config: OpenCodeV2AgentConfig,
        *,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        input_provider: InputProvider | None = None,
        agent_pool: AgentPool[Any] | None = None,
        deps_type: type[TDeps] | None = None,
    ) -> Self:
        """Create an OpenCode V2 agent from its configuration model."""
        handlers: list[AnyEventHandlerType] = [
            *config.get_event_handlers(),
            *(event_handlers or []),
        ]
        return cls(
            url=config.url,
            password=config.get_password(),
            command=config.command,
            startup_timeout=config.startup_timeout,
            headers=config.get_headers(),
            env_vars=config.get_env_vars(),
            agent=config.agent,
            model=config.model,
            variant=config.variant,
            permission_mode=config.permission_mode,
            permissions=config.permissions,
            toolsets=config.get_tool_providers(),
            mcp_servers=config.get_mcp_servers(),
            name=config.name or "opencode_v2",
            deps_type=deps_type,
            description=config.description,
            display_name=config.display_name,
            env=config.get_execution_environment(),
            agent_pool=agent_pool,
            input_provider=input_provider,
            event_handlers=handlers or None,
            hooks=config.hooks.get_agent_hooks(),
            event_configs=list(config.triggers),
        )

    # --- Connection & subprocess lifecycle -------------------------------------------

    def _directory(self) -> str:
        return str(self.env.cwd or Path.cwd())

    async def _spawn_server(self) -> tuple[str, str]:
        """Spawn a private ``opencode serve`` subprocess and wait until ``/api/info`` responds."""
        port = _pick_free_port()
        password = secrets.token_urlsafe(24)
        url = f"http://127.0.0.1:{port}"
        proc_env = {
            **os.environ,
            **self._env_vars,
            "OPENCODE_PASSWORD": password,
            "OPENCODE_SERVER_PASSWORD": password,
        }
        self._process = await asyncio.create_subprocess_exec(
            resolve_windows_command(self._command),  # npm's opencode.cmd on Windows
            "serve",
            "--hostname",
            "127.0.0.1",
            "--port",
            str(port),
            cwd=self._directory(),
            env=proc_env,
            stdout=asyncio.subprocess.DEVNULL,  # Never read: a full pipe would block it
            stderr=asyncio.subprocess.PIPE,
            # Its own process group: hard_kill SIGKILLs the group, which would be ours
            start_new_session=True,
        )
        self._stderr_tail.clear()
        self._stderr_task = asyncio.create_task(
            self._drain_stderr(self._process), name=f"{self.name}-opencode-stderr"
        )
        deadline = time.monotonic() + self._startup_timeout
        probe = OpenCodeV2Client(url, password=password, directory=self._directory(), timeout=2.0)
        try:
            await self._wait_for_server(probe, url, deadline)
        except BaseException:  # Cancelled too: the process doesn't outlive the start
            await self._stop_process()
            raise
        return url, password

    async def _wait_for_server(self, probe: OpenCodeV2Client, url: str, deadline: float) -> None:
        async with probe:
            while time.monotonic() < deadline:
                if self._process is not None and self._process.returncode is not None:
                    if self._stderr_task is not None:  # Read what it wrote until it exited
                        with suppress(TimeoutError):
                            await asyncio.wait_for(asyncio.shield(self._stderr_task), 1.0)
                    msg = (
                        f"`{self._command} serve` exited with code {self._process.returncode}: "
                        + "\n".join(self._stderr_tail).strip()
                    )
                    raise RuntimeError(msg)
                try:
                    await probe.info()
                except httpx2.HTTPError, OpenCodeV2Error:
                    await anyio.sleep(0.1)
                else:
                    return
        msg = (
            f"`{self._command} serve` did not become ready at {url} within {self._startup_timeout}s"
        )
        raise TimeoutError(msg)

    async def _drain_stderr(self, proc: Process) -> None:
        """Read ``opencode serve``'s stderr as it comes (a full pipe would block it).

        Logged at debug level; the last lines are kept for error messages.
        """
        if proc.stderr is None:
            return
        pending = ""
        while chunk := await proc.stderr.read(65536):  # Chunks: a line may be any length
            *lines, pending = (pending + chunk.decode("utf-8", errors="replace")).split("\n")
            for line in lines:
                self._stderr_tail.append(line[-2000:])
                self.log.debug("opencode serve", stderr=line)
            pending = pending[-65536:]
        if pending:
            self._stderr_tail.append(pending[-2000:])

    async def _stop_process(self) -> None:
        if self._process is None:
            return
        proc = self._process
        self._process = None
        stderr_task, self._stderr_task = self._stderr_task, None
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except TimeoutError:
                await hard_kill(proc)
                with suppress(Exception):
                    await proc.wait()
        if stderr_task is not None and not stderr_task.done():
            stderr_task.cancel()
            with suppress(asyncio.CancelledError):
                await stderr_task

    async def _setup_mcp_servers(self) -> None:
        """Start the tool bridge, and collect the MCP servers our sessions get."""
        servers_to_add = self._mcp_configs = []
        if self._toolsets:
            await self._enter_toolsets(self._toolsets)
            for provider in self._toolsets:
                self.tools.add_provider(provider)
            await self._tool_bridge.start()
            self._bridge_started = True
            bridge_name = sanitize_mcp_name(self._tool_bridge.resolved_server_name)
            servers_to_add.append((
                bridge_name,
                McpRemoteConfigEncoded(
                    url=self._tool_bridge.url, headers=self._tool_bridge.headers, oauth=False
                ),
            ))
        servers_to_add.extend(
            converted
            for cfg in self._external_mcp_servers
            if (converted := mcp_config_to_v2(cfg)) is not None
        )

    async def _register_mcp_servers(self, client: OpenCodeV2Client, directory: str) -> None:
        """Register our MCP servers for the sessions working in ``directory`` (once).

        The server runs MCP servers per directory: a session in another one than the
        agent's doesn't see those registered for the agent's.
        """
        async with self._mcp_lock:  # Sessions starting at once wait until it is done
            if directory in self._mcp_ready:
                return
            # Kept as it goes: one that fails or is cancelled midway is still cleaned up
            registered = self._mcp_registered.setdefault(directory, [])
            for name, mcp_cfg in self._mcp_configs:
                if name in registered:
                    continue
                try:
                    await client.add_mcp_server(name, mcp_cfg, directory=directory)
                    registered.append(name)
                    with suppress(OpenCodeV2Error, httpx2.HTTPError):
                        await client.connect_mcp_server(name, directory=directory)
                except OpenCodeV2Error as exc:
                    self.log.warning(
                        "OpenCode V2 server declined MCP registration",
                        server=name,
                        directory=directory,
                        status_code=exc.status_code,
                        error=str(exc),
                    )
            self._mcp_ready.add(directory)

    @property
    def _session_directory(self) -> str:
        """Where the OpenCode session of the session acting works (or will)."""
        state = self._states.get(self._sdk_session_id or "")
        return (state.directory if state is not None else None) or self._directory()

    async def __aenter__(self) -> Self:
        await super().__aenter__()
        try:
            await self._connect_backend()
        except BaseException as exc:  # Stop what was started: server process, client, bridge
            await self.__aexit__(type(exc), exc, exc.__traceback__)
            raise
        return self

    async def _connect_backend(self) -> None:
        if self._owns_client:
            if self._url is None:
                base_url, password = await self._spawn_server()
            else:
                base_url = self._url
                password = (
                    self._password
                    or os.environ.get("OPENCODE_PASSWORD")
                    or os.environ.get("OPENCODE_SERVER_PASSWORD")
                )
            self._client = OpenCodeV2Client(
                base_url,
                password=password,
                directory=self._directory(),
                headers=self._headers,
            )
            await self._client.__aenter__()
        if self._client is None:
            raise AgentNotInitializedError
        info = await self._client.info()
        self.log.info(
            "Connected to OpenCode V2 server",
            url=self._client.base_url,
            version=info.version,
        )
        await self._setup_mcp_servers()
        await self._register_mcp_servers(self._client, self._directory())
        if self._sdk_session_id is not None:
            await self.load_session(self._sdk_session_id)
        await self._ensure_sse_loop()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        try:
            await self._exit_toolsets()  # Stop scheduled jobs before the backend goes away
            await self._stop_sse_loop()
            if self._client is not None:
                for directory, names in self._mcp_registered.items():
                    for name in names:
                        with suppress(OpenCodeV2Error, httpx2.HTTPError):
                            await self._client.remove_mcp_server(name, directory=directory)
                self._mcp_registered.clear()
                self._mcp_ready.clear()
                if self._owns_client:
                    await self._client.aclose()
                    self._client = None
        finally:
            if self._bridge_started:
                with suppress(Exception):
                    await self._tool_bridge.stop()
                self._bridge_started = False
            await self._stop_process()
            await super().__aexit__(exc_type, exc_val, exc_tb)

    def _require_client(self) -> OpenCodeV2Client:
        if self._client is None:
            raise AgentNotInitializedError
        return self._client

    # --- Session helpers --------------------------------------------------------------

    @property
    def _answer_mode(self) -> OpenCodePermissionMode:
        """How permission requests are answered.

        With explicit rules the server asks only where a rule says ``ask``: those go to the
        input provider, whatever the mode (it applies without explicit rules).
        """
        return self._permission_mode if self._active_permissions is None else "ask"

    def _permission_rules(self) -> list[PermissionRule]:
        if (rules := self._active_permissions) is not None:
            return [
                PermissionRule(action=r.action, resource=r.resource, effect=r.effect) for r in rules
            ]
        effect: Literal["allow", "deny", "ask"] = self._permission_mode
        return [PermissionRule(action="*", resource="*", effect=effect)]

    async def _fetch_models_raw(self) -> list[ModelInfo]:
        if self._client is None:
            return []
        try:
            self._cached_models = await self._client.list_models()
        except Exception:
            self.log.exception("Failed to list OpenCode V2 models")
            return self._cached_models or []
        return self._cached_models

    async def _fetch_server_agents(self) -> list[AgentInfo]:
        if self._client is None:
            return []
        try:
            return await self._client.list_agents()
        except Exception:
            self.log.exception("Failed to list OpenCode V2 agents")
            return []

    async def _current_model_variants(self) -> list[str]:
        models = self._cached_models or await self._fetch_models_raw()
        target = self._model or self._active_model_name
        if not target:
            return []
        for model in models:
            if target in (f"{model.provider_id}/{model.id}", model.id, model.model_id):
                return [v.id for v in model.variants]
        return []

    async def _resolve_configured_model_ref(self) -> Any:
        if self._model is None:
            return None
        models = self._cached_models or await self._fetch_models_raw()
        return parse_model_ref(self._model, variant=self._variant, available_models=models)

    async def _sync_session_model(self) -> None:
        """Set the configured model (with the variant) on the session.

        Without a configured model, the session's active one (the server's default) gets
        the variant. Without a session yet, ``_ensure_session`` creates it with the
        configured model: that one is the active model from now on.
        """
        target = self._model or self._active_model_name
        if self._client is None or target is None:
            return
        models = self._cached_models or await self._fetch_models_raw()
        ref = parse_model_ref(target, variant=self._variant, available_models=models)
        if (v2_session_id := self._sdk_session_id) is not None:
            await self._client.switch_model(v2_session_id, ref)
            if (state := self._states.get(v2_session_id)) is not None:
                state.applied_model = (self._model, self._variant)
        self._active_model_name = format_model_ref(ref)

    async def _sync_session_permissions(self) -> None:
        if self._client is None or self._sdk_session_id is None:
            return
        await self._client.update_session(
            self._sdk_session_id,
            SessionUpdateBody(permissions=self._permission_rules()),
        )

    async def _ensure_session(self, client: OpenCodeV2Client) -> str:
        """The OpenCode session of the session acting, created for its first turn.

        An existing one gets the model setting if that changed without being applied (a
        server sets a session's model between turns).
        """
        if (v2_session_id := self._sdk_session_id) is not None:
            state = self._bind_state(v2_session_id)
            if state.directory is None:  # Restored from storage without being loaded
                state.directory = (await client.get_session(v2_session_id)).location.directory
            await self._register_mcp_servers(client, state.directory)
            setting = (self._model, self._variant)
            if self._model is not None and state.applied_model != setting:
                await self._sync_session_model()
            return v2_session_id
        directory = self._directory()
        await self._register_mcp_servers(client, directory)
        model_ref = await self._resolve_configured_model_ref()
        body = SessionCreateBody(
            agent=self._opencode_agent,
            model=model_ref,
            location=LocationPublicRef(directory=directory),
            permissions=self._permission_rules(),
            metadata=owner_metadata(self._acting_session_id),
        )
        info = await client.create_session(body)
        state = self._bind_state(info.id)
        state.directory = directory
        state.applied_model = (self._model, self._variant)
        if info.model is not None:
            self._active_model_name = format_model_ref(info.model)
        if self.storage is not None and (session_id := self._acting_session_id) is not None:
            await self.storage.update_sdk_session_id(session_id, info.id)
        return info.id

    # --- Streaming turns --------------------------------------------------------------

    async def _handle_permission(
        self,
        client: OpenCodeV2Client,
        data: PermissionAskedData,
        provider: InputProvider | None,
    ) -> None:
        decision: PermissionDecision
        message: str | None = None
        mode = self._answer_mode
        if mode == "allow":
            decision = "once"
        elif mode == "deny" or provider is None:
            decision = "reject"
        else:
            call_id = data.source.id if data.source else data.id
            tool_input: dict[str, Any] = {
                "action": data.action,
                "resources": data.resources,
                **(data.metadata or {}),
            }
            context = self.get_context(
                input_provider=provider,
                tool_call_id=call_id,
                tool_input=tool_input,
                tool_name=data.action,
            )
            # "once" for a decision for the session too: the session remembers it, while
            # OpenCode's "always" saves a rule for the whole project
            match await context.decide_tool(data.message or ""):
                case Approve():
                    decision = "once"
                case Deny(stop=stop, message=message):
                    decision = "reject"
                    if stop:
                        context.stop_turn()
        try:
            await client.reply_permission(data.session_id, data.id, decision, message=message)
        except Exception:
            self.log.exception("Failed to reply to OpenCode V2 permission", request_id=data.id)

    async def _handle_form(
        self,
        client: OpenCodeV2Client,
        form: FormInfo1,
        provider: InputProvider | None,
    ) -> None:
        if provider is None:
            self.log.warning("OpenCode V2 created a form, but no input provider is configured")
            with suppress(Exception):
                await client.cancel_form(form.session_id, form.id)
            return
        try:
            params = form_to_elicitation(form)
            with self.awaiting_user():
                elicit_result = await provider.get_elicitation(params, tool_call_id=form.id)
            answer = elicitation_to_form_answer(form, elicit_result)
            if answer is None:
                await client.cancel_form(form.session_id, form.id)
            else:
                await client.reply_form(form.session_id, form.id, answer)
        except Exception:
            self.log.exception("Failed to reply to OpenCode V2 form", form_id=form.id)

    async def _ensure_sse_loop(self) -> None:
        """Ensure the persistent ``GET /api/event`` SSE reader task is running."""
        if self._sse_task is None or self._sse_task.done():
            client = self._require_client()
            self._sse_ready.clear()
            self._sse_error = None
            self._sse_task = asyncio.create_task(
                self._sse_loop(client),
                name=f"opencode-v2-sse-{self.name}",
                context=Context(),  # All sessions': not that of the turn that (re)starts it
            )
        # Also when another session's turn just started it
        with suppress(TimeoutError):
            await asyncio.wait_for(self._sse_ready.wait(), timeout=_SSE_CONNECT_WAIT_SECONDS)

    async def _stop_sse_loop(self) -> None:
        """Stop the persistent SSE reader and any in-flight interaction handlers."""
        task, self._sse_task = self._sse_task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        for interaction in list(self._interaction_tasks):
            interaction.cancel()
        if self._interaction_tasks:
            await asyncio.gather(*self._interaction_tasks, return_exceptions=True)
            self._interaction_tasks.clear()
        for state in self._states.values():
            state.idle = None

    async def _sse_loop(self, client: OpenCodeV2Client) -> None:
        """Maintain a session-lifetime SSE subscription and multiplex events.

        The stream is reconnected whenever it ends, also when the server ends it cleanly
        (idle forwarding must go on). Failed attempts in a row back off exponentially
        (from ``_SSE_RECONNECT_DELAY_SECONDS``), and only the first one of them is logged.
        """
        failures = 0
        try:
            while True:
                try:
                    async for event in client.events():
                        if not self._sse_ready.is_set():
                            self._sse_ready.set()
                        self._sse_error = None
                        failures = 0
                        if isinstance(event, V2EventServerConnected):
                            continue
                        try:
                            await self._dispatch_sse_event(client, event)
                        except Exception:  # One event's failure doesn't end the subscription
                            self.log.exception(
                                "Failed to handle OpenCode V2 event", event_type=event.type
                            )
                except asyncio.CancelledError:
                    raise
                except (httpx2.HTTPError, OpenCodeV2Error) as exc:
                    self._sse_error = exc
                    failures += 1
                    if failures == 1:
                        self._log_sse_failure(exc)
                else:
                    self.log.debug("OpenCode V2 event stream ended, reconnecting")
                self._sse_ready.set()
                for turn in self._turns.values():
                    turn.queue.put_nowait(_STREAM_CLOSED)
                delay = _SSE_RECONNECT_DELAY_SECONDS * 2 ** max(failures - 1, 0)
                await anyio.sleep(min(delay, _SSE_RECONNECT_MAX_DELAY_SECONDS))
        finally:
            self._sse_ready.set()

    def _log_sse_failure(self, exc: Exception) -> None:
        """Log why the event stream failed (once per run of failures)."""
        status = exc.status_code if isinstance(exc, OpenCodeV2Error) else None
        if status in (401, 403):
            self.log.error(
                "OpenCode V2 server rejected the event stream (wrong or stale password?); "
                "retrying with backoff",
                status_code=status,
            )
        else:
            self.log.warning(
                "OpenCode V2 event stream failed; reconnecting with backoff", error=str(exc)
            )

    async def _dispatch_sse_event(self, client: OpenCodeV2Client, event: Any) -> None:
        """Pass an event on to the turn or the idle session it belongs to."""
        match event:
            case PermissionAsked(data=request):
                self._start_interaction(
                    request.session_id,
                    lambda provider: self._handle_permission(client, request, provider),
                )
                return
            case SessionCreated(data=created_session) if created_session.parent_id is not None:
                if (parent := self._known_parent(created_session.parent_id)) is not None:
                    self._subagents[created_session.session_id] = parent
                return
            case SessionRenamed(data=renamed):
                await self._apply_title(renamed.session_id, renamed.title)
                return
            case FormCreated(data=created):
                form = created.form
                self._start_interaction(
                    form.session_id, lambda provider: self._handle_form(client, form, provider)
                )
                return
            case SessionInboxEnqueued() | SessionInboxDelivered() | SessionInboxCancelled():
                await self._track_inbox(client, event)
        for turn in self._turns.values():  # Each turn's tracker picks its session's events
            turn.queue.put_nowait(event)
        await self._handle_idle_event(event)

    async def _track_inbox(
        self,
        client: OpenCodeV2Client,
        event: SessionInboxEnqueued | SessionInboxDelivered | SessionInboxCancelled,
    ) -> None:
        """Keep what others put into the inbox of our sessions until it is delivered.

        The tracker of the turn they reach announces them (see :class:`V2Inbox`).
        """
        inbox_id, v2_session_id = event.data.inbox_id, event.data.session_id
        if (state := self._live_state(v2_session_id)) is not None:
            inbox = state.inbox
        elif (state := self._state_of_subagent(v2_session_id)) is not None:
            inbox = state.subagents.inboxes[v2_session_id]
        else:
            return
        match event:
            case SessionInboxEnqueued(data=data) if inbox_id not in inbox.silent:
                if (waiting := to_message_event(inbox_id, data.item)) is not None:
                    inbox.others[inbox_id] = waiting
                else:  # A compaction, ...
                    inbox.silent.add(inbox_id)
            case SessionInboxCancelled():
                inbox.silent.discard(inbox_id)
                inbox.others.pop(inbox_id, None)
            case SessionInboxDelivered() if inbox_id in inbox.silent:
                inbox.silent.discard(inbox_id)
            case SessionInboxDelivered() if inbox_id not in inbox.others:
                # Sent before we listened: it is a message of the session by now
                try:
                    page = await client.list_messages(v2_session_id, limit=20, order="desc")
                except (OpenCodeV2Error, httpx2.HTTPError) as exc:
                    self.log.warning("Failed to look up an OpenCode V2 message", error=str(exc))
                    return
                for message in page.data:
                    if message.id == inbox_id and (sent := to_message_event(inbox_id, message)):
                        inbox.others[inbox_id] = sent

    def _state_of_subagent(self, v2_session_id: str) -> V2SessionState | None:
        """The session of ours whose subagent works in ``v2_session_id``, if one does."""
        if (parent := self._known_parent(v2_session_id)) is not None:
            return self._live_state(parent)
        for state in self._states.values():  # One another client's turn started
            if v2_session_id in state.subagents.children:
                return self._live_state(state.session_id)
        return None

    def _own_prompt(self, v2_session_id: str) -> str:
        """An ID for a prompt we send, by which its delivery is known as ours."""
        inbox_id = identifiers.ascending("message")
        if (state := self._states.get(v2_session_id)) is not None:
            state.inbox.silent.add(inbox_id)
        return inbox_id

    async def _apply_title(self, v2_session_id: str, title: str) -> None:
        """Give the session of ours on ``v2_session_id`` the title OpenCode gave that one.

        Only an untitled one: a title it has may be the user's. OpenCode titles a session
        beside its first turn, whose end may come first.
        """
        if self.storage is None or (state := self._live_state(v2_session_id)) is None:
            return
        with self.use_session(state.owner() if state.owner is not None else None):
            session_id = self._acting_session_id
        if session_id is None or await self.storage.get_session_title(session_id):
            return
        await self.storage.apply_session_title(session_id, title)

    def _start_interaction(
        self,
        v2_session_id: str,
        handle: Callable[[InputProvider | None], Coroutine[Any, Any, None]],
    ) -> None:
        """Answer a request of a turn of ours (or of its subagents) in a task.

        Others are left alone, also on sessions of ours: whoever drives that turn (another
        client of the server) answers them.
        """

        def start(ours: str) -> None:
            if (turn := self._turns.get(ours)) is not None:
                run(handle(turn.input_provider), turn.context.copy())
            elif (state := self._live_state(ours)) is not None:  # Its turn has ended
                session = state.owner() if state.owner is not None else None
                with self.use_session(session), use_session_environment(state.environment):
                    run(handle(state.input_provider))  # Starts with a copy of this context

        def run(coro: Coroutine[Any, Any, None], context: Context | None = None) -> None:
            task = asyncio.create_task(coro, context=context)
            self._interaction_tasks.add(task)
            task.add_done_callback(self._interaction_tasks.discard)

        async def find() -> None:
            if (parent := await self._find_parent(v2_session_id)) is not None:
                start(parent)

        if (parent := self._known_parent(v2_session_id)) is not None:
            start(parent)
        elif (self._turns or self._subagents) and self._live_state(v2_session_id) is None:
            run(find())  # A subagent's? Its parents are looked up on the server

    async def _handle_idle_event(self, event: Any) -> None:
        """Forward events of sessions without a turn of ours via ``BaseAgent.emit_event``."""
        match event:
            case SessionExecutionStarted(data=data) if self._live_state(data.session_id):
                if data.session_id not in self._turns:
                    await self._start_idle_turn(data.session_id)
            case TuiToastShow(data=toast) if not self._turns:
                severity: Literal["info", "warning", "error"] = (
                    "error"
                    if toast.variant == "error"
                    else "warning"
                    if toast.variant == "warning"
                    else "info"
                )
                notice = NoticeEvent(
                    title=toast.title or toast.message,
                    description=toast.message if toast.title else None,
                    severity=severity,
                )
                with self.use_session(self._last_used_session()):
                    await self.emit_event(notice)
            case _:
                for state in list(self._states.values()):
                    if state.session_id in self._turns:
                        continue
                    if state.idle is None and not state.subagents.owns(event):
                        continue
                    if self._live_state(state.session_id) is None:  # Closed meanwhile
                        state.idle = None
                        continue
                    await self._continue_idle_turn(state, event)

    async def _handle_late_events(self, state: V2SessionState, turn: V2Turn) -> None:
        """Forward what ``turn`` left in its queue (it comes after this run).

        Its subagents work on, and the next turn of the session may have started: another
        client's, or one the server runs as a background job finished.
        """
        while not turn.queue.empty():
            event = turn.queue.get_nowait()
            if event is _STREAM_CLOSED:
                continue
            if not turn.tracker.done:  # The rest of a turn cut short: only its subagents count
                for late in state.subagents.handle(event, turn.tracker):
                    if isinstance(late, TaskStartedEvent | TaskFinishedEvent | SubAgentEvent):
                        await self.emit_event(late)
                continue
            match event:
                case SessionExecutionStarted(data=data) if data.session_id == turn.session_id:
                    await self._start_idle_turn(turn.session_id)
                case _ if state.idle is not None or state.subagents.owns(event):
                    await self._continue_idle_turn(state, event)

    def _last_used_session(self) -> Session | None:
        """The session whose OpenCode session was used last (None: the default one).

        For what the server says to its user without naming a session (a toast).
        """
        for v2_session_id in reversed(self._states):
            if (state := self._live_state(v2_session_id)) is not None:
                return state.owner() if state.owner is not None else None
        return None

    async def _start_idle_turn(self, v2_session_id: str) -> None:
        """Follow a turn another client started on ``v2_session_id``, if that is ours."""
        if (state := self._live_state(v2_session_id)) is None:
            return
        session = state.owner() if state.owner is not None else None
        with self.use_session(session):
            message_id = str(uuid4())
            state.idle = IdleTurn(
                tracker=V2EventTracker(
                    session_id=v2_session_id,
                    agent_name=self.name,
                    message_id=message_id,
                    directory=self._session_directory,
                    inbox=state.inbox,
                ),
                reconstructor=MessageReconstructor(
                    model_name=self.model_name, provider_name="opencode_v2"
                ),
                message_id=message_id,
                session=session,
            )
            await self.emit_event(
                RunStartedEvent(
                    session_id=self._acting_session_id or v2_session_id,
                    run_id=str(uuid4()),
                    agent_name=self.name,
                )
            )

    async def _continue_idle_turn(self, state: V2SessionState, event: Any) -> None:
        """Emit what an event means for a session without a turn of ours.

        In the turn another client drives, or of subagents working on without one.
        """
        idle = state.idle
        with self.use_session(state.owner() if state.owner is not None else None):
            for native_event in state.subagents.handle(event, idle.tracker if idle else None):
                if idle is None:
                    pass
                elif isinstance(native_event, UserMessageEvent):
                    idle.reconstructor.add_user_prompt(native_event.text)
                else:
                    idle.reconstructor.observe(native_event)
                await self.emit_event(native_event)
            if idle is not None and idle.tracker.done:
                state.idle = None
                await self._finish_idle_turn(idle)

    async def _finish_idle_turn(self, idle: IdleTurn) -> None:
        """Emit the end of a turn another client drove (its session is the one acting)."""
        tracker, reconstructor = idle.tracker, idle.reconstructor
        for open_tool_event in tracker.flush_open_tools():
            reconstructor.observe(open_tool_event)
            await self.emit_event(open_tool_event)
        if tracker.last_model_name:
            self._active_model_name = tracker.last_model_name
        reconstructor.flush(finish_reason=tracker.finish_reason)
        cost_info = TokenCost(total_cost=tracker.total_cost) if tracker.total_cost else None
        complete_msg = ChatMessage[str](
            content=reconstructor.text_content,
            role="assistant",
            name=self.name,
            message_id=idle.message_id,
            session_id=self._acting_session_id or tracker.session_id,
            usage=tracker.total_usage,
            cost_info=cost_info,
            model_name=self.model_name,
            messages=reconstructor.model_messages,
            finish_reason=tracker.finish_reason,
        )
        await self.emit_event(StreamCompleteEvent(message=complete_msg))

    async def steer(
        self,
        message: str,
        *,
        interrupt: bool = False,
        session_id: str | None = None,
        fallback_to_queue: bool = True,
    ) -> SteerHandle:
        """Steer a running OpenCode V2 turn natively via ``delivery="steer"``.

        With ``interrupt=True``, interrupts the generation in progress and queues the
        message to run immediately next; otherwise enqueues the message with
        ``delivery="steer"`` directly into the running V2 execution and returns a
        :class:`SteerHandle` that resolves on ``session.inbox.delivered`` (or can be
        withdrawn via ``DELETE /api/session/{id}/inbox/{inbox_id}``).
        """
        runtimes = self._runtimes_of(session_id)
        with activate(self, runtimes[0]) if runtimes else nullcontext():  # That session's
            running = self._sdk_session_id if runtimes else None
        turn = self._turns.get(running) if running is not None else None
        if self._client is not None and running is not None and turn is not None:
            client, tracker = self._client, turn.tracker
            if interrupt:
                self.queue_prompt(message, session_id=session_id)
                await client.interrupt_session(running, resume=False)
                return SteerHandle.resolved("not_inserted")
            body = SessionPromptBody(id=self._own_prompt(running), text=message, delivery="steer")
            inbox_item = await client.send_prompt(running, body)
            inbox_id = inbox_item.id if isinstance(inbox_item, SessionInboxUser) else str(uuid4())

            async def _withdraw() -> bool:
                if inbox_id not in tracker._pending_steers:
                    return False
                try:
                    await client.cancel_inbox(running, inbox_id)
                except Exception:  # noqa: BLE001
                    return False
                if inbox_id in tracker._delivered_inbox_ids:
                    return False
                tracker._pending_steers.pop(inbox_id, None)
                return True

            handle = SteerHandle(steer_id=inbox_id, withdraw=_withdraw)
            tracker.register_steer(inbox_id, message, handle)
            return handle
        if not fallback_to_queue:
            return SteerHandle.resolved("not_inserted")
        return await super().steer(
            message,
            interrupt=interrupt,
            session_id=session_id,
            fallback_to_queue=fallback_to_queue,
        )

    async def _stream_events(  # noqa: PLR0915
        self,
        prompts: list[UserContent],
        *,
        user_msg: ChatMessage[Any],
        message_history: MessageHistory,
        effective_parent_id: str | None,
        message_id: str | None = None,
        session_id: str | None = None,
        parent_id: str | None = None,
        input_provider: InputProvider | None = None,
        deps: TDeps | None = None,
        store_history: bool = True,
    ) -> AsyncIterator[RichAgentStreamEvent[str]]:
        client = self._require_client()
        final_session_id = session_id or self.session_id
        if final_session_id is None:
            raise ValueError("session_id must be set")
        v2_session_id = await self._ensure_session(client)
        await self._ensure_sse_loop()
        if self._sse_error is not None:
            raise self._sse_error

        run_id = str(uuid4())
        reply_id = message_id or str(uuid4())
        yield RunStartedEvent(session_id=final_session_id, run_id=run_id, agent_name=self.name)

        reconstructor = MessageReconstructor(
            initial_prompts=prompts,
            model_name=self.model_name,
            provider_name="opencode_v2",
        )
        state = self._states[v2_session_id]
        subagents = state.subagents
        tracker = V2EventTracker(
            session_id=v2_session_id,
            agent_name=self.name,
            message_id=reply_id,
            directory=self._session_directory,
            inbox=state.inbox,
        )
        provider = input_provider or self._input_provider
        run_context = self.get_context(data=deps, input_provider=provider)
        prompt_body = user_content_to_prompt_body(prompts)
        prompt_body.id = self._own_prompt(v2_session_id)

        turn = V2Turn(
            session_id=v2_session_id,
            tracker=tracker,
            input_provider=provider,
            context=copy_context(),
        )
        outer = self._turns.get(v2_session_id)  # Of a turn this one runs nested in
        self._turns[v2_session_id] = turn
        state.idle = None  # Its events are this turn's from here on
        state.input_provider = provider
        state.environment = current_session_environment()
        try:
            async with self._tool_bridge.set_run_context(
                run_context, prompt=prompts, route=v2_session_id
            ):
                await client.send_prompt(v2_session_id, prompt_body)
                if self._cancelled:
                    # Interrupted before the prompt went out (OpenCode's interrupt only
                    # stops a running execution): stop the one it starts now
                    await self._interrupt()
                while not tracker.done:
                    item = await turn.queue.get()
                    if item is _STREAM_CLOSED:
                        if self._sse_error is not None:
                            raise self._sse_error
                        break
                    if isinstance(item, InvalidV2Event) and item.ends_execution_of(v2_session_id):
                        # The turn's end can't be read: fail instead of waiting forever
                        raise OpenCodeV2Error(item.describe())
                    for native_event in subagents.handle(item, tracker):
                        if isinstance(native_event, SteerInsertedEvent | UserMessageEvent):
                            reconstructor.add_user_prompt(native_event.text)
                        else:
                            reconstructor.observe(native_event)
                        yield native_event
        finally:
            # First: the cleanup can be cancelled, and the turn must not stay behind
            if outer is not None:
                self._turns[v2_session_id] = outer
            else:
                self._turns.pop(v2_session_id, None)
                await self._handle_late_events(state, turn)
            await self._cleanup_turn_steers(client, v2_session_id, tracker)

        for event in tracker.flush_open_tools():
            reconstructor.observe(event)
            yield event

        if tracker.last_model_name:
            self._active_model_name = tracker.last_model_name

        reconstructor.flush(finish_reason=tracker.finish_reason)
        cost_info = TokenCost(total_cost=tracker.total_cost) if tracker.total_cost else None
        complete_msg = ChatMessage[str](
            content=reconstructor.text_content,
            role="assistant",
            name=self.name,
            message_id=reply_id,
            session_id=final_session_id,
            parent_id=user_msg.message_id,
            usage=tracker.total_usage,
            cost_info=cost_info,
            model_name=self.model_name,
            messages=reconstructor.model_messages,
            finish_reason=tracker.finish_reason,
        )
        yield StreamCompleteEvent(message=complete_msg)

    async def _cleanup_turn_steers(
        self, client: OpenCodeV2Client, v2_session_id: str, tracker: V2EventTracker
    ) -> None:
        """Resolve remaining steers and cancel them in OpenCode's inbox if interrupted."""
        undelivered = tracker.finish_steers()
        if undelivered and (self._cancelled or tracker.interrupted):
            for inbox_id in undelivered:
                with suppress(Exception):
                    await client.cancel_inbox(v2_session_id, inbox_id)

    async def _interrupt(self) -> None:
        v2_session_id = self._sdk_session_id  # Of the session being interrupted
        if self._client is None or v2_session_id is None:
            return
        if (turn := self._turns.get(v2_session_id)) is not None:
            for inbox_id in turn.tracker.pending_steer_ids:
                with suppress(Exception):
                    await self._client.cancel_inbox(v2_session_id, inbox_id)
        try:
            await self._client.interrupt_session(v2_session_id)
        except Exception:
            self.log.exception("Failed to interrupt OpenCode V2 session")

    async def start_new_session(self) -> None:
        """Start a fresh OpenCode V2 session on the next turn."""
        await super().start_new_session()
        self._sdk_session_id = None
        if self._model is not None:  # The model the next session is created with
            self._active_model_name = self._model

    async def compact(
        self,
        pipeline: CompactionPipeline | None = None,
        *,
        session: Session | None = None,
    ) -> tuple[int, int]:
        """Compact the OpenCode V2 session of ``session`` (or the default one).

        Raises:
            UnsupportedOperationError: Without a session on the server.
        """
        from agentpool.agents.exceptions import UnsupportedOperationError

        with self.use_session(session):
            v2_session_id = self._sdk_session_id
            before = len(self._history.get_history())
        if self._client is not None and v2_session_id is not None:
            await self._client.compact_session(v2_session_id)
            return (before, before)
        reason = "only a session that exists on the server, once it ran a turn"
        raise UnsupportedOperationError(self.name, "compact", reason)

    async def _fork_backend(
        self, source: Session | None, target: Session | None, at: ChatMessage[Any] | None
    ) -> None:
        """Fork the OpenCode V2 session of ``source`` for ``target``.

        The whole one only: the server cuts ``before`` a message of its own, and we don't
        know its IDs.
        """
        from agentpool.agents.exceptions import UnsupportedOperationError

        with self.use_session(source):
            v2_session_id = self._sdk_session_id
        if at is not None or self._client is None or v2_session_id is None:
            reason = "only the whole of a session that exists on the server"
            raise UnsupportedOperationError(self.name, "fork this", reason)
        try:
            forked_info = await self._client.fork_session(v2_session_id)
        except (OpenCodeV2Error, httpx2.HTTPError) as e:  # E.g. the session was deleted there
            raise UnsupportedOperationError(self.name, "fork this", str(e)) from e
        state = self._states.get(v2_session_id)
        with self.use_session(target):
            # The copy has the metadata of the original, also who it belongs to
            metadata = {**(forked_info.metadata or {}), **owner_metadata(self._acting_session_id)}
            try:
                await self._client.update_session(
                    forked_info.id, SessionUpdateBody(metadata=metadata)
                )
            except (OpenCodeV2Error, httpx2.HTTPError) as e:  # It works without
                self.log.warning("Failed to mark a forked OpenCode V2 session", error=str(e))
            forked = self._bind_state(forked_info.id)
            forked.directory = forked_info.location.directory
            if state is not None:  # The server's copy runs what the original does
                forked.active_model = state.active_model
                forked.applied_model = state.applied_model
            if forked_info.model is not None:
                forked.active_model = format_model_ref(forked_info.model)

    async def _restart_backend(self, session: Session | None) -> None:
        """Leave the server's session of ``session``: its next turn starts a new one."""
        with self.use_session(session):
            self._sdk_session_id = None

    # --- Models, modes, auth, MCP & usage limits -------------------------------------

    @property
    def model_name(self) -> str | None:
        """Active model name as ``provider/model``."""
        return self._active_model_name or self._model

    async def set_model(self, model: str) -> None:
        """Switch the model on the active session."""
        await self._set_mode(model, "model")

    async def get_available_models(self) -> list[AgentModelInfo] | None:
        """List models reported by ``GET /api/model``."""
        if self._client is None:
            return None
        models = await self._fetch_models_raw()
        return [to_agent_model_info(m) for m in models if m.enabled]

    @property
    def config_options(self) -> Sequence[ConfigOption[Self]]:
        """Permission mode, agent, model variant, and model options."""
        from agentpool.agents.opencode_v2_agent.config_options import CONFIG_OPTIONS

        return CONFIG_OPTIONS

    async def get_auth_status(self) -> AuthStatus:
        """Report provider credentials configured on the OpenCode V2 server."""
        from agentpool.agents.auth import AuthAccount, AuthStatus

        if self._client is None:
            return AuthStatus(state="unknown")
        try:
            credentials = await self._client.list_credentials()
        except Exception:
            self.log.debug("Failed to read OpenCode V2 credentials", exc_info=True)
            return AuthStatus(state="unknown")
        if not credentials:
            return AuthStatus(state="not_required")
        accounts = [
            AuthAccount(
                label=f"{cred.integration_id}: {cred.label}",
                description=cred.value.type,
                active=cred.active,
            )
            for cred in credentials
        ]
        return AuthStatus(state="authenticated", accounts=accounts)

    async def get_mcp_server_info(self) -> dict[str, MCPServerStatus]:
        """Return MCP server statuses reported by ``GET /api/mcp``."""
        if self._client is None:
            return await super().get_mcp_server_info()
        directory = self._session_directory
        try:
            await self._register_mcp_servers(self._client, directory)  # Before the first turn
            servers = await self._client.list_mcp_servers(directory=directory)
        except Exception:
            self.log.debug("Failed to read OpenCode V2 MCP servers", exc_info=True)
            return {}
        return {server.name: to_mcp_server_status(server) for server in servers}

    async def reconnect_mcp_server(self, name: str) -> None:
        """Disconnect and connect the server's MCP server ``name`` (connecting enables it)."""
        client, directory = await self._mcp_client(name), self._session_directory
        await client.disconnect_mcp_server(name, directory=directory)
        await client.connect_mcp_server(name, directory=directory)

    async def set_mcp_server_enabled(self, name: str, enabled: bool) -> None:
        """Connect the server's MCP server ``name``, or disconnect it."""
        client, directory = await self._mcp_client(name), self._session_directory
        if enabled:
            await client.connect_mcp_server(name, directory=directory)
        else:
            await client.disconnect_mcp_server(name, directory=directory)

    async def _mcp_client(self, name: str) -> OpenCodeV2Client:
        """The client to act on MCP server ``name`` with.

        Raises:
            KeyError: If the server has no MCP server ``name``
            UnsupportedOperationError: If no OpenCode V2 server is connected
        """
        if self._client is None:
            raise UnsupportedOperationError(
                self.name, f"act on MCP server {name!r}", "no OpenCode V2 server is connected"
            )
        if name not in (servers := await self.get_mcp_server_info()):
            msg = f"No MCP server {name!r} (known: {', '.join(sorted(servers)) or 'none'})"
            raise KeyError(msg)
        return self._client

    async def get_quota_status(self) -> QuotaStatus:
        """Get the OpenCode Go plan's quota from ``GET /api/experimental/usage/limits``.

        Read on each call (OpenCode announces no changes); a changed snapshot is
        announced through ``quota_changed``.
        """
        from agentpool.agents.quota import QuotaStatus

        if self._client is None:
            return self._quota or QuotaStatus()
        try:
            info = await self._client.usage_limits()
        except Exception:
            self.log.debug("OpenCode V2 usage limits unavailable", exc_info=True)
            return self._quota or QuotaStatus()
        status = from_usage_info(info)
        await self._set_quota(status)
        return status

    # --- Sessions ---------------------------------------------------------------------

    async def context_usage(
        self, v2_session_id: str, *, top_items: int | None = None, include_text: bool = False
    ) -> SessionContextUsageInfo | None:
        """What fills the context of an OpenCode session (None: the server doesn't say)."""
        try:
            return await self._require_client().context_usage(
                v2_session_id, top_items=top_items, include_text=include_text
            )
        except (OpenCodeV2Error, httpx2.HTTPError, ValidationError) as exc:
            self.log.warning("Failed to get the context usage from OpenCode V2", error=str(exc))
            return None

    async def context_raw(
        self, v2_session_id: str, *, include_prompt: bool = False
    ) -> SessionContextUsageRawInfo | None:
        """The parts of an OpenCode session's request (None: the server doesn't say)."""
        try:
            return await self._require_client().context_raw(
                v2_session_id, include_prompt=include_prompt
            )
        except (OpenCodeV2Error, httpx2.HTTPError, ValidationError) as exc:
            self.log.warning("Failed to get the raw context from OpenCode V2", error=str(exc))
            return None

    async def background_tools(self, v2_session_id: str) -> None:
        """Move the tools an OpenCode session waits for to the background.

        Raises:
            OpenCodeV2Error: The server refused
            httpx2.HTTPError: The server can't be reached
        """
        await self._require_client().background_session(v2_session_id)

    async def list_sessions(
        self,
        *,
        cwd: str | None = None,
        limit: int | None = None,
    ) -> list[SessionData]:
        """List sessions from the OpenCode V2 server.

        One made for a session of ours is listed as that session: under its own ID, it
        would be continued as another one.
        """
        if self._client is None:
            return []
        listed: dict[str, SessionInfo] = {}
        cursor: str | None = None
        try:
            while limit is None or len(listed) < limit:
                page = await self._client.list_sessions(
                    limit=limit - len(listed) if limit is not None else None,
                    directory=cwd,
                    archived="false",
                    cursor=cursor,
                )
                known = len(listed)
                listed |= {info.id: info for info in page.data}
                cursor = page.cursor.next
                # The last page can have a cursor, too (for sessions still to come)
                if not cursor or len(listed) == known:
                    break
        except Exception:  # What the pages before it had is still listed
            self.log.exception("Failed to list OpenCode V2 sessions")
        return [
            to_session_data(info, agent_name=self.name).model_copy(
                update={"session_id": await self._our_session_of(info) or info.id}
            )
            for info in listed.values()
        ]

    async def _our_session_of(self, info: SessionInfo) -> str | None:
        """ID of the stored session of ours ``info`` was made for, if it still runs on it."""
        if self.storage is None or (session_id := owner_of(info)) is None:
            return None
        stored = await self.storage.load_session(session_id)
        return session_id if stored is not None and stored.sdk_session_id == info.id else None

    async def has_backend_session(self, session_id: str) -> bool:
        """Whether the OpenCode V2 server has a session ``session_id``."""
        if self._client is None:
            return False
        try:
            await self._client.get_session(session_id)
        except OpenCodeV2Error as exc:
            if exc.status_code is not None and 400 <= exc.status_code < 500:  # noqa: PLR2004
                return False  # 404, or 400 for an ID that isn't one of the server's
            raise
        return True

    async def delete_backend_session(self, session: SessionData) -> None:
        """Delete the OpenCode V2 session made for ``session``."""
        if self._client is None or (v2_session_id := session.sdk_session_id) is None:
            return
        try:
            info = await self._client.get_session(v2_session_id)
            if owner_of(info) == session.session_id:  # Else the user's own
                await self._client.delete_session(v2_session_id)
        except (OpenCodeV2Error, httpx2.HTTPError) as exc:
            if isinstance(exc, OpenCodeV2Error) and exc.status_code == HTTPStatus.NOT_FOUND:
                return
            self.log.warning(
                "Failed to delete an OpenCode V2 session",
                v2_session_id=v2_session_id,
                error=str(exc),
            )

    async def refresh_history(self, *, is_idle: Callable[[], bool]) -> None:
        """Reload the history from the server: other clients may have run turns there."""
        v2_session_id = self._sdk_session_id
        state = self._live_state(v2_session_id) if v2_session_id is not None else None
        if self._client is None or state is None:
            return
        session_id = self._acting_session_id or state.session_id
        async with state.reloading:
            try:
                raw_messages = await self._client.list_all_messages(state.session_id)
            except (OpenCodeV2Error, httpx2.HTTPError) as exc:
                self.log.warning(
                    "Failed to reload an OpenCode V2 session",
                    v2_session_id=state.session_id,
                    error=str(exc),
                )
                return
            if is_idle():
                messages = v2_messages_to_chat_messages(
                    raw_messages, session_id=session_id, agent_name=self.name
                )
                self._history.set_history(messages)

    async def load_session(self, session_id: str) -> SessionData | None:
        """Bind to an existing OpenCode V2 session and restore its conversation history."""
        if self._client is None:
            return None
        pool_session = await self.storage.load_session(session_id) if self.storage else None
        v2_id = (
            pool_session.sdk_session_id
            if pool_session is not None and pool_session.sdk_session_id
            else session_id
        )
        try:
            info = await self._client.get_session(v2_id)
            raw_messages = await self._client.list_all_messages(v2_id)
        except Exception:
            self.log.exception(
                "Failed to load OpenCode V2 session",
                session_id=session_id,
                v2_session_id=v2_id,
            )
            return None

        state = self._bind_state(info.id)
        state.directory = info.location.directory
        if info.agent:
            self._opencode_agent = info.agent
        if info.model is not None:
            model_name = format_model_ref(info.model)
            self._active_model_name = model_name
            self._variant = info.model.variant
            # Another client may have switched it: the server's model is the session's
            self._set_session_model(model_name)
            state.applied_model = (self._model, self._variant)
        else:  # The next turn applies the configured one, if any
            state.applied_model = None
        messages = v2_messages_to_chat_messages(
            raw_messages, session_id=session_id, agent_name=self.name
        )
        self._history.chat_messages.clear()
        self._history.chat_messages.extend(messages)
        if pool_session is not None:
            return pool_session
        return to_session_data(info, agent_name=self.name)
