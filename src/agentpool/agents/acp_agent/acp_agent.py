"""ACP Agent - MessageNode wrapping an external ACP agent.

This module provides an agent implementation that communicates with external
ACP (Agent Client Protocol) servers via stdio, or with remote ones over Streamable
HTTP or WebSocket (experimental), enabling integration of any ACP-compatible agent.

The ACPAgent class acts as an ACP v2 client (with transparent ACP v1 support via
``aclientp.v1_compat.wrap_v1_compat``), spawning an ACP server subprocess or
connecting to a remote endpoint. This allows:
- Integration of external ACP-compatible agents (like claude-agent-acp or agy acp)
- Composition with native agents via connections, teams, etc.
- MCP toolset bridging and permission forwarding

Example:
    ```python
    from agentpool.models.acp_agents import ACPAgentConfig

    config = ACPAgentConfig(
        command="claude-agent-acp",
        name="claude_coder",
        cwd="/path/to/project",
    )
    agent = ACPAgent.from_config(config)
    async with agent:
        result = await agent.run("Write a hello world program")
        print(result.content)
    ```
"""

import asyncio
import contextlib
from dataclasses import replace
from datetime import datetime
from importlib.metadata import metadata as pkg_metadata
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, ClassVar, Self
import uuid

from aclientp import RequestError
from aclientp.schema.v2 import (
    AuthStatusRequest,
    AvailableCommandsUpdate,
    BooleanSessionConfigOption,
    CancelSessionNotification,
    ClientCapabilities,
    ClientSessionCapabilities,
    CloseSessionRequest,
    ForkSessionRequest,
    HttpHeader,
    Implementation,
    InitializeRequest,
    ListSessionsRequest,
    McpServerHttp,
    NewSessionRequest,
    PromptRequest,
    PromptResponse,
    PromptSuggestionsCapabilities,
    QuotaStatusRequest,
    ReplayFromStart,
    ResumeSessionRequest,
    SelectSessionConfigOption,
    SessionConfigSelectOption,
    SetConfigOptionBooleanRequest,
    SetConfigOptionIdRequest,
    TextContent,
    is_set,
    supports,
    to_wire,
)
import anyio
from pydantic import MISSING
from pydantic_ai import ModelResponse, RunUsage

from agentpool.agents.acp_agent.config_defaults import (
    ConfigDefaults,
    ValueOption,
    current_value,
    valid_picks,
    value_options,
    with_value,
)
from agentpool.agents.acp_agent.session_closing import InitializeTap, sessions_to_close
from agentpool.agents.acp_agent.session_state import PROTOCOL_VERSION, ACPSessionState, PendingSteer
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.capabilities import AgentCapabilities as RuntimeCapabilities
from agentpool.agents.events import (
    RunErrorEvent,
    RunStartedEvent,
    SteerInsertedEvent,
    StreamCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.agents.events.reconstructor import MessageReconstructor
from agentpool.agents.exceptions import (
    AgentNotInitializedError,
    UnknownCategoryError,
    UnknownModeError,
)
from agentpool.agents.prompt_injection import SteerHandle
from agentpool.agents.runtime import activate, active_runtime
from agentpool.log import get_logger
from agentpool.mcp_server.tool_bridge import DEFAULT_ROUTE
from agentpool.messaging import ChatMessage
from agentpool.sessions.environment import current_session_environment
from agentpool.utils.streams import merge_queue_into_iterator
from agentpool.utils.subprocess_utils import SubprocessError, run_with_process_monitor
from agentpool.utils.token_breakdown import calculate_usage_from_parts


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
    from types import TracebackType

    from aclientp.connection import StreamEvent
    from aclientp.schema.v2 import (
        AgentCapabilities,
        Error,
        IdleStateSessionUpdate,
        InitialSessionConfigOption,
        McpServer,
        RequestPermissionRequest,
        RequestPermissionResponse,
        SessionConfigOption,
        SessionInfo,
        SessionUpdate,
    )
    from aclientp.v2.client import ClientSideConnection
    from anyio.abc import ByteReceiveStream, ByteSendStream, Process
    from exxec import ExecutionEnvironment
    from pydantic_ai import FinishReason, UserContent
    from slashed import BaseCommand

    from agentpool.agents.acp_agent.client_handler import ACPClientHandler
    from agentpool.agents.auth import AuthStatus
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.modes import ModeCategory
    from agentpool.agents.quota import QuotaStatus
    from agentpool.common_types import AnyEventHandlerType
    from agentpool.delegation import AgentPool
    from agentpool.hooks import AgentHooks
    from agentpool.llm.model_info import ModelInfo
    from agentpool.messaging import MessageHistory
    from agentpool.models.acp_agents import BaseACPAgentConfig
    from agentpool.resource_providers import ResourceProvider
    from agentpool.sessions import SessionData
    from agentpool.ui.base import InputProvider
    from agentpool_config.events import EventConfig
    from agentpool_config.mcp_server import MCPServerConfig

    type PermissionCallback = Callable[
        [RequestPermissionRequest], Awaitable[RequestPermissionResponse]
    ]
    """Forwards a v2 permission request (to a parent session's client, for nested agents)."""

logger = get_logger(__name__)

CANCEL_GRACE_PERIOD = 5.0
"""Seconds to wait for the remote agent to end a turn after ``session/cancel``."""

REQUEST_CANCELLED = -32800
"""JSON-RPC error code returned when ``$/cancel_request`` withdraws a pending prompt."""

METHOD_NOT_FOUND = -32601
"""JSON-RPC error code of a method the agent doesn't offer (``session/list`` of v1 agents)."""


def default_init_request() -> InitializeRequest:
    """Create the default ACP v2 ``InitializeRequest`` for agentpool."""
    pkg_meta = pkg_metadata("agentpool")
    return InitializeRequest(
        protocol_version=PROTOCOL_VERSION,
        info=Implementation(
            name="agentpool",
            title=pkg_meta["Name"],
            version=pkg_meta["Version"],
        ),
        capabilities=ClientCapabilities(
            session=ClientSessionCapabilities(
                prompt_suggestions=PromptSuggestionsCapabilities(),
            ),
        ),
    )


def get_updated_at(date_str: str | None) -> datetime:
    from agentpool.utils.time_utils import get_now

    updated_at = get_now()
    if date_str:
        with contextlib.suppress(ValueError, AttributeError):
            updated_at = datetime.fromisoformat(date_str)
    return updated_at


class _Monitor:
    """Runs startup steps, failing early if the agent's subprocess exits (if there is one)."""

    def __init__(self, process: Process | None) -> None:
        self._process = process

    async def run[T](self, coro: Callable[[], Coroutine[Any, Any, T]], context: str) -> T:
        if self._process is None:
            return await coro()
        return await run_with_process_monitor(self._process, coro, context=context)


class ACPAgent[TDeps = None](BaseAgent[TDeps, str]):
    """Agent backed by an external ACP agent: a subprocess, or a remote agent over the network.

    Speaks ACP v2 over ``aclientp.v1_compat.wrap_v1_compat``, so both ACP v2 and
    ACP v1 external agents are supported transparently. The subprocess is started
    from a command or resolved from the ACP registry; a remote agent is reached
    by URL (WebSocket for ``ws(s)://``, Streamable HTTP otherwise).

    Each pool session runs on its own session of the ACP server, all over one connection
    (``concurrent_sessions``): with its own updates, config options, and the tool
    bridge on its route.
    """

    AGENT_TYPE: ClassVar = "acp"
    CAPABILITIES: ClassVar[RuntimeCapabilities] = RuntimeCapabilities(
        multimodal_input=True,
        live_model_discovery=True,
        background_events=True,
        concurrent_sessions=True,
    )

    def __init__(  # noqa: PLR0915
        self,
        *,
        # Source (exactly one of command, registry_id or url must be set)
        command: str | None = None,
        args: list[str] | None = None,
        registry_id: str | None = None,
        url: str | None = None,
        headers: dict[str, str] | None = None,
        # Identity
        name: str | None = None,
        description: str | None = None,
        display_name: str | None = None,
        provider_type: str = "acp",
        # Environment
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        use_login: bool = False,
        drop_env_vars: Sequence[str] | None = None,
        execution_env: ExecutionEnvironment | None = None,
        # ACP initialization
        init_request: InitializeRequest | None = None,
        # Tools
        tool_providers: list[ResourceProvider] | None = None,
        mcp_servers: Sequence[str | MCPServerConfig] | None = None,
        # Runtime options
        deps_type: type[TDeps] | None = None,
        input_provider: InputProvider | None = None,
        agent_pool: AgentPool[Any] | None = None,
        enable_logging: bool = True,
        event_configs: Sequence[EventConfig] | None = None,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        auto_approve: bool = False,
        commands: Sequence[BaseCommand] | None = None,
        hooks: AgentHooks | None = None,
        session_id: str | None = None,
        config_defaults: Mapping[str, str] | None = None,
        config_options: Mapping[str, str | bool] | None = None,
        max_task_sessions: int = 8,
    ) -> None:
        """Initialize ACP agent (exactly one of ``command``, ``registry_id`` or ``url``).

        Args:
            command: Executable of the agent subprocess
            args: Arguments for the command (or for the registry agent)
            registry_id: ID of an agent in the ACP registry (e.g. "goose"), whose
                distribution provides the command and its env vars
            url: URL of a remote agent (``ws(s)://`` for WebSocket, else Streamable HTTP)
            headers: HTTP headers for the remote agent (e.g. authorization)
            name: Agent name (defaults to the command, registry ID or URL)
            description: Agent description
            display_name: Human-readable display name
            provider_type: Provider name recorded on the agent's model responses
            cwd: Working directory of the subprocess and its sessions
            env_vars: Environment variables for the subprocess (on top of the user's
                environment and a registry agent's own variables)
            use_login: Let the agent use its own login (subscription, OAuth) with its
                vendor: pass no API key, provider endpoint or provider switch variable
                to the subprocess (login tokens like ``CLAUDE_CODE_OAUTH_TOKEN`` stay)
            drop_env_vars: Environment variables never passed to the subprocess
            execution_env: Execution environment of the agent
            init_request: ACP v2 initialize request (defaults to agentpool's capabilities)
            tool_providers: Resource providers whose tools are exposed to the agent
                through an MCP bridge
            mcp_servers: MCP servers to pass to the agent's sessions
            deps_type: Type of dependencies for the agent
            input_provider: Provider for user input and permission requests
            agent_pool: Agent pool for coordination
            enable_logging: Whether to enable database logging
            event_configs: Event trigger configurations
            event_handlers: Event handlers for this agent
            auto_approve: Approve all permission requests of the agent without asking
            commands: Slash commands to register with this agent
            hooks: Agent hooks for intercepting agent behavior
            session_id: Session to resume on connect instead of creating a new one
            config_defaults: Values of the agent's session config options by ACP v2
                category (``model``, ``thought_level``, ...), set on each session
            config_options: Values of the agent's session config options by option ID,
                set on each session (win over ``config_defaults``)
            max_task_sessions: Most ACP sessions of tasks kept open on the agent; idle
                ones beyond it close, and resume when their task continues
        """
        from agentpool.mcp_server.tool_bridge import ToolManagerBridge

        sources = [s for s in (command, registry_id, url) if s]
        if len(sources) != 1:
            msg = "Exactly one of 'command', 'registry_id' or 'url' must be provided"
            raise ValueError(msg)
        source = sources[0]

        super().__init__(
            name=name or source,
            description=description,
            deps_type=deps_type,
            display_name=display_name,
            mcp_servers=mcp_servers,
            agent_pool=agent_pool,
            enable_logging=enable_logging,
            event_configs=event_configs,
            env=execution_env,
            input_provider=input_provider,
            event_handlers=event_handlers,
            commands=commands,
            hooks=hooks,
        )
        # Permission handling
        self.auto_approve = auto_approve
        # Command / registry
        self._command = command
        self._args = args or []
        self._registry_id = registry_id
        # Remote agent (WebSocket or Streamable HTTP)
        self._url = url
        self._headers = headers or {}
        self._transport_stack: contextlib.AsyncExitStack | None = None
        # Environment
        self._cwd = cwd
        self._env_vars = env_vars or {}
        # A registry distribution's own variables (set when the command is resolved)
        self._registry_env: dict[str, str] = {}
        self._use_login = use_login
        self._drop_env_vars = list(drop_env_vars or [])
        # ACP initialization
        self._init_request = init_request or default_init_request()
        # Tools
        self._tool_providers = tool_providers or []
        # Provider type for model messages
        self._provider_type = provider_type
        # ACP-specific state
        self._permission_callbacks: dict[str | None, PermissionCallback] = {}
        """Where to forward permission requests, by pool session (None: the default)."""
        self._process: Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._connection: ClientSideConnection | None = None
        self._conn_watcher: asyncio.Task[None] | None = None
        self._client_handler: ACPClientHandler | None = None
        self._agent_info: Implementation | None = None
        self._caps: AgentCapabilities | None = None
        # Whether the agent answers session/list (False: a v1 agent without it)
        self._lists_sessions = True
        self._sdk_session_id = session_id
        self._states: dict[str, ACPSessionState] = {}
        """State of each session of the ACP server we use, by its ID."""
        self._max_task_sessions = max_task_sessions
        self._reopens_sessions = False
        """Whether the remote closes sessions and resumes closed ones."""
        self._closing: dict[str, asyncio.Task[None]] = {}
        """ACP sessions being closed, by ID."""
        self._sweeps: set[asyncio.Task[None]] = set()
        """Runs whose end is awaited to close idle sessions."""
        self._outgoing_steers: dict[str, PendingSteer] = {}
        """In-flight steers awaiting their outgoing JSON-RPC request ID, keyed by steer_id."""
        self._sessions_cache: list[SessionData] | None = None
        self._config_defaults = ConfigDefaults(
            by_category=dict(config_defaults or {}), by_id=dict(config_options or {})
        )
        """Config option values set on each session (picker values of a session win)."""
        self._config_warnings: set[str] = set()
        """Warnings about config values already logged (each once per agent)."""
        # Create bridge (not started yet) - pass injection_manager for mid-run injection support
        self._tool_bridge = ToolManagerBridge(node=self)

    @property
    def capabilities(self) -> RuntimeCapabilities:
        """Runtime capabilities: ``native_steer``, ``quota``, ``session_tools`` when supported."""
        return replace(
            type(self).CAPABILITIES,
            native_steer=supports(self._caps, "session.prompt.delivery.steer"),
            quota=supports(self._caps, "quota"),
            session_tools=supports(self._caps, "session.mcp.http"),
        )

    # --- Sessions of the ACP server ----------------------------------------------------

    def _resolve_cwd(self) -> str:
        """Absolute working directory for the ACP session of the session acting.

        That of its own workspace if it has one, else the agent's configured one, else the
        process's.
        """
        environment = current_session_environment()
        cwd = (environment.env.cwd if environment is not None else None) or self._cwd
        return os.path.normpath(Path(cwd or "").absolute())

    @property
    def _state(self) -> ACPSessionState | None:
        """State of the ACP session of the session acting, once it has one."""
        return self._states.get(self._sdk_session_id) if self._sdk_session_id else None

    def _open_state(self, acp_session_id: str) -> ACPSessionState:
        """Make ``acp_session_id`` the ACP session of the session acting; returns its state."""
        session = self._explicit_session
        pool_session_id = session.session_id if session is not None else None
        state = ACPSessionState(
            session_id=acp_session_id,
            pool_session_id=pool_session_id,
            of_task=session is not None and session.parent_id is not None,
        )
        self._states[acp_session_id] = state
        self._sdk_session_id = acp_session_id
        return state

    def _session_mcp_servers(self) -> list[McpServer]:
        """MCP servers of an ACP session of the session acting (the bridge on its route)."""
        from agentpool.agents.acp_agent.acp_converters import mcp_config_to_acp
        from agentpool.agents.acp_agent.helpers import filter_servers_by_capabilities

        servers: list[McpServer] = []
        if self._tool_bridge._actual_port is not None:
            session = self._explicit_session
            route = session.session_id if session is not None else DEFAULT_ROUTE
            url = self._tool_bridge.url_for(route)
            headers = [HttpHeader(name=k, value=v) for k, v in self._tool_bridge.headers.items()]
            name = self._tool_bridge.resolved_server_name
            servers.append(McpServerHttp(name=name, url=url, headers=headers or MISSING))
        for config in self.mcp.servers:
            if (converted := mcp_config_to_acp(config)) is not None:
                servers.append(converted)
            else:
                self.log.warning(
                    "Skipping MCP server with transport unsupported in ACP v2",
                    server_name=config.name,
                )
        return filter_servers_by_capabilities(servers, self._caps, logger=self.log)

    def set_permission_callback(
        self, callback: PermissionCallback | None, *, session_id: str | None = None
    ) -> None:
        """Forward the permission requests of pool session ``session_id`` to ``callback``.

        For nested ACP agents: a server session forwards its own to its client, and those of
        its child sessions (see :meth:`permission_callback`).
        """
        self._permission_callbacks.pop(session_id, None)
        if callback is not None:
            self._permission_callbacks[session_id] = callback

    def permission_callback(self, session_id: str | None) -> PermissionCallback | None:
        """Where to forward the permission requests of pool session ``session_id``.

        A child session (a task's, a team member's) has no client of its own: its requests
        go to the closest parent session with one. Those of the default session (None) go
        to its callback, else to the latest one set. Without a callback, the input provider
        is asked.
        """
        if session_id is None:
            latest = next(reversed(self._permission_callbacks.values()), None)
            return self._permission_callbacks.get(None, latest)
        seen: set[str] = set()
        current: str | None = session_id
        while current is not None and current not in seen:
            if (callback := self._permission_callbacks.get(current)) is not None:
                return callback
            seen.add(current)
            if (
                self.agent_pool is None
                or (session := self.agent_pool.sessions.get(current)) is None
            ):
                return None
            current = session.parent_id
        return None

    @classmethod
    def from_config(
        cls,
        config: BaseACPAgentConfig,
        *,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        input_provider: InputProvider | None = None,
        deps_type: type[TDeps] | None = None,
        agent_pool: AgentPool[Any] | None = None,
    ) -> Self:
        """Create an ACPAgent from a config object."""
        config_handlers = config.get_event_handlers()
        merged_handlers: list[AnyEventHandlerType] = [*config_handlers, *(event_handlers or [])]
        return cls(
            command=config.get_command(),
            args=config.get_args(),
            registry_id=config.get_registry_id(),
            url=config.get_url(),
            headers=config.get_headers(),
            # Identity
            name=config.name,
            description=config.description,
            display_name=config.display_name,
            provider_type=config.type,
            # Environment
            cwd=config.cwd,
            env_vars=config.env_vars,
            use_login=config.use_login,
            drop_env_vars=config.drop_env_vars,
            execution_env=config.get_execution_environment(),
            # ACP initialization
            init_request=default_init_request(),
            # Tools
            tool_providers=config.get_tool_providers(),
            mcp_servers=config.mcp_servers,
            # Runtime options
            event_handlers=merged_handlers or None,
            event_configs=list(config.triggers),
            input_provider=input_provider,
            agent_pool=agent_pool,
            deps_type=deps_type,
            auto_approve=config.auto_approve,
            hooks=config.hooks.get_agent_hooks(),
            config_defaults=config.defaults.by_category(),
            config_options=config.config_options,
            max_task_sessions=config.max_task_sessions,
        )

    async def _setup_toolsets(self) -> None:
        """Initialize toolsets and start bridge if needed."""
        if not self._tool_providers:
            return
        await self._enter_toolsets(self._tool_providers)
        for provider in self._tool_providers:
            self.tools.add_provider(provider)
        await self._tool_bridge.start()  # Each ACP session reaches it on its own route

    async def __aenter__(self) -> Self:
        """Start the subprocess (or connect to the remote agent) and initialize ACP."""
        await super().__aenter__()
        try:
            await self._connect_backend()
        except BaseException as exc:  # Stop what was started: process, bridge, connection
            await self.__aexit__(type(exc), exc, exc.__traceback__)
            raise
        return self

    async def _connect_backend(self) -> None:
        await self._setup_toolsets()
        try:
            if self._url is not None:
                reader, writer = await self._connect_remote(self._url)
                process: Process | None = None
            else:
                process = await self._start_process()
                assert process.stdout is not None
                assert process.stdin is not None
                reader, writer = process.stdout, process.stdin
            monitor = _Monitor(process)
            await monitor.run(lambda: self._initialize(reader, writer), "ACP initialization")
            # Resume existing session or create new one
            if session_to_load := self._sdk_session_id:
                self._sdk_session_id = None
                result = await monitor.run(
                    lambda: self.load_session(session_to_load), "ACP session resume"
                )
                if result is None:
                    self.log.warning(
                        "Failed to load session, creating new one",
                        session_id=session_to_load,
                    )
                    await monitor.run(self._create_session, "ACP session creation")
            else:
                await monitor.run(self._create_session, "ACP session creation")
        except SubprocessError as e:
            raise RuntimeError(str(e)) from e
        # Only now: until here, the monitor reads stderr itself if the process exits
        if process is not None and process.stderr is not None:
            self._stderr_task = asyncio.create_task(
                self._drain_stderr(process.stderr), name=f"{self.name}-acp-stderr"
            )
        await anyio.sleep(0.3)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Clean up subprocess and connection."""
        await self._exit_toolsets()  # Stop scheduled jobs before the backend goes away
        await self._cleanup()
        await super().__aexit__(exc_type, exc_val, exc_tb)

    async def _resolve_command(self) -> list[str]:
        """Resolve the command to run, either from explicit command or registry."""
        from aclientp.registry import fetch_agent

        if self._command:
            return [self._command, *self._args]
        assert self._registry_id is not None
        agent = await fetch_agent(self._registry_id)
        if agent is None:
            raise RuntimeError(f"Agent {self._registry_id!r} not found in ACP registry")
        launch = await agent.prepare_launch(self._args)
        self._registry_env = launch.env
        return launch.command

    def _process_env(self) -> dict[str, str]:
        """The complete environment of the agent subprocess.

        The user's environment, the registry distribution's variables and ``env_vars``
        (later ones win), without empty credentials (an empty ``ANTHROPIC_API_KEY`` would
        beat the agent's login), the ``drop_env_vars`` and, with ``use_login``, without
        API keys, provider endpoints and provider switches.
        """
        from aclientp.environment import agent_environment

        return agent_environment(
            {**self._registry_env, **self._env_vars},
            use_login=self._use_login,
            drop=self._drop_env_vars,
        )

    async def _start_process(self) -> Process:
        """Start the ACP server subprocess."""
        from agentpool.utils.subprocess_utils import resolve_windows_command

        program, *args = await self._resolve_command()
        cmd = [resolve_windows_command(program), *args]  # npm's .cmd shims on Windows
        self.log.info("Starting ACP subprocess", command=cmd)
        env = self._process_env()
        cwd = str(self._cwd) if self._cwd else None
        self._process = await anyio.open_process(cmd, env=env, cwd=cwd)
        if not self._process.stdin or not self._process.stdout:
            raise RuntimeError("Failed to create subprocess pipes")
        return self._process

    async def _drain_stderr(self, stderr: ByteReceiveStream) -> None:
        """Read the agent's stderr as it comes (a full pipe would block it), into the debug log."""
        pending = b""
        async for chunk in stderr:  # Chunks: a line may be any length
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                self.log.debug("ACP agent", stderr=line[-2000:].decode(errors="replace"))
            pending = pending[-2000:]
        if pending:
            self.log.debug("ACP agent", stderr=pending.decode(errors="replace"))

    async def _connect_remote(self, url: str) -> tuple[ByteReceiveStream, ByteSendStream]:
        """Connect to a remote agent (WebSocket for ws(s)://, else Streamable HTTP)."""
        from aclientp import connect_remote_transport

        self.log.info("Connecting to remote ACP agent", url=url)
        stack = contextlib.AsyncExitStack()
        try:
            transport = connect_remote_transport(url, headers=self._headers)
            reader, writer = await stack.enter_async_context(transport)
        except BaseException:
            await stack.aclose()
            raise
        self._transport_stack = stack
        return reader, writer

    async def _watch_connection_close(self, conn: ClientSideConnection) -> None:
        """Fail any in-flight turn futures if the underlying ACP connection closes."""
        try:
            await conn.wait_closed()
        except asyncio.CancelledError:
            return
        for state in list(self._states.values()):
            if state.turn_done is not None and not state.turn_done.done():
                state.turn_done.set_exception(RuntimeError("ACP connection closed during turn"))
                state.update_event.set()

    def _observe_stream(self, event: StreamEvent) -> None:
        """Track outgoing steer JSON-RPC request IDs and incoming ``idle`` wire epochs."""
        msg = event.message
        if event.direction == "outgoing":
            if msg.get("method") != "session/prompt":
                return
            params = msg.get("params")
            if not isinstance(params, dict):
                return
            key = params.get("idempotencyKey")
            req_id = msg.get("id")
            if (
                isinstance(key, str)
                and isinstance(req_id, int)
                and not isinstance(req_id, bool)
                and (steer := self._outgoing_steers.pop(key, None)) is not None
            ):
                steer.request_id = req_id
                steer.sent.set()
            return
        if msg.get("method") != "session/update":
            return
        params = msg.get("params")
        if not isinstance(params, dict):
            return
        sid = params.get("sessionId")
        update = params.get("update")
        if (
            isinstance(sid, str)
            and isinstance(update, dict)
            and update.get("sessionUpdate") == "state_update"
            and update.get("state") == "idle"
            and (state := self._states.get(sid)) is not None
        ):
            state.idle_epoch += 1

    async def _initialize(self, reader: ByteReceiveStream, writer: ByteSendStream) -> None:
        """Initialize the ACP v2 connection (with v1 compat stream wrapper)."""
        from aclientp.v1_compat import v1_compat_info, wrap_v1_compat
        from aclientp.v2.client import ClientSideConnection

        from agentpool.agents.acp_agent.client_handler import ACPClientHandler

        self._client_handler = ACPClientHandler(self)
        tap = InitializeTap(reader)
        compat_writer, compat_reader = wrap_v1_compat(writer, tap)
        self._connection = ClientSideConnection(
            to_client=self._client_handler,
            input_stream=compat_writer,
            output_stream=compat_reader,
            observers=[self._observe_stream],
        )
        init_response = await self._connection.initialize(self._init_request)
        self._reopens_sessions = tap.finish()
        self._agent_info = init_response.info
        self._caps = init_response.capabilities if is_set(init_response.capabilities) else None
        v1_info = v1_compat_info(init_response)
        self._lists_sessions = v1_info is None or v1_info.supports_list
        self._conn_watcher = asyncio.create_task(self._watch_connection_close(self._connection))
        self.log.info("ACP connection initialized", agent_info=self._agent_info)

    def _apply_initial_commands(
        self, state: ACPSessionState, commands: Sequence[Any] | Any
    ) -> None:
        """Apply initial ``available_commands`` returned on session setup responses."""
        if not is_set(commands) or not commands:
            return
        update = AvailableCommandsUpdate(available_commands=list(commands))
        state.available_commands = update
        if self._client_handler is not None:
            self._client_handler._populate_command_store(update.available_commands)

    async def _prepare_session_bridge(self) -> bool:
        """Expose the acting session's tools on its bridge route (starting the bridge if needed).

        Returns whether the acting session contributes any enabled session tools and the
        remote ACP agent can reach our HTTP bridge.
        """
        env = current_session_environment()
        has_tools = await self._tool_bridge.has_session_tools(env)
        if has_tools and supports(self._caps, "session.mcp.http"):
            await self._tool_bridge.ensure_started()
        if self._tool_bridge.is_running:
            session = self._explicit_session
            route = session.session_id if session is not None else DEFAULT_ROUTE
            await self._tool_bridge.set_route_environment(route, env)
        return has_tools and supports(self._caps, "session.mcp.http")

    def _has_bridge_server(self, mcp_servers: Sequence[McpServer]) -> bool:
        bridge_name = self._tool_bridge.resolved_server_name
        return any(isinstance(s, McpServerHttp) and s.name == bridge_name for s in mcp_servers)

    async def _create_session(self) -> None:
        """Create a new ACP v2 session for the session acting."""
        if not self._connection:
            raise AgentNotInitializedError
        mcp_servers = self._session_mcp_servers()
        initial = self._initial_config_options()
        request = NewSessionRequest(
            cwd=self._resolve_cwd(),
            mcp_servers=mcp_servers or MISSING,
            config_options=initial or MISSING,
        )
        response = await self._connection.new_session(request)
        state = self._open_state(response.session_id)
        state.has_bridge = self._has_bridge_server(mcp_servers)
        if is_set(response.config_options):
            state.config_options = list(response.config_options)
        self._apply_initial_commands(state, response.available_commands)
        await self._apply_config_values(state)
        self.log.info("ACP session created", session_id=state.session_id, model=self.model_name)

    # --- Config option values: the node's defaults and the session's picks ------------

    def _warn_config(self, message: str) -> None:
        """Log a skipped config value (once per agent: it applies to every session)."""
        if message not in self._config_warnings:
            self._config_warnings.add(message)
            self.log.warning(message)

    def _session_picks(self) -> dict[str, str]:
        """Config option values picked for the session acting, by option ID (persisted)."""
        session = self._explicit_session
        return dict(session.overrides.modes) if session is not None else {}

    def _template_options(self) -> list[SessionConfigOption] | None:
        """Config options of an existing ACP session (the node's own, created at connect).

        The agent's sessions offer the same options, so they stand in for those of a
        session whose ACP session doesn't exist yet. None before the first one.
        """
        own = self._states.get(self._own_sdk_session_id) if self._own_sdk_session_id else None
        states = [own] if own is not None else []
        states.extend(self._states.values())
        return next((s.config_options for s in states if s.config_options), None)

    def _config_view(self) -> list[SessionConfigOption]:
        """The config options of the session acting, as its client sees them.

        Those of its ACP session; before that exists (it is created with the first
        prompt), those of the template with the values the session will be created with.
        """
        if (state := self._state) is not None:
            return state.config_options
        if self._explicit_session is None or (template := self._template_options()) is None:
            return []
        values = self._wanted_values(template)
        options = value_options(template)
        return [
            with_value(options[option.config_id], values[option.config_id])
            if option.config_id in values and option.config_id in options
            else option
            for option in template
        ]

    def _wanted_values(self, options: Sequence[SessionConfigOption]) -> dict[str, str]:
        """Values for ``options``: the node's defaults, then the session's picks."""
        defaults = self._config_defaults.resolve(options, self._warn_config)
        return {**defaults, **valid_picks(options, self._session_picks())}

    def _initial_config_options(self) -> list[InitialSessionConfigOption]:
        """Initial config options for a ``session/new`` or ``session/resume`` request."""
        return self._config_defaults.initial_options(
            self._template_options(), self._session_picks(), self._warn_config
        )

    async def _apply_config_values(self, state: ACPSessionState) -> None:
        """Set the values the agent didn't take from the session request.

        Agents that ignore initial config options (or ACP v1 agents) get them with
        ``session/set_config_option``. A value it refuses is logged, not raised: the
        session works with the agent's own value.
        """
        options = value_options(state.config_options)
        for config_id, value in self._wanted_values(state.config_options).items():
            if current_value(options[config_id]) == value:
                continue
            try:
                await self._send_config_option(state, options[config_id], value)
            except Exception as exc:  # noqa: BLE001
                self.log.warning(
                    "ACP agent refused a config option value",
                    config_id=config_id,
                    value=value,
                    error=str(exc),
                )

    async def _send_config_option(
        self, state: ACPSessionState, option: ValueOption, value: str
    ) -> None:
        """Set ``option`` of ``state``'s ACP session to ``value`` on the agent."""
        if self._connection is None:
            raise AgentNotInitializedError
        request: SetConfigOptionBooleanRequest | SetConfigOptionIdRequest
        if isinstance(option, BooleanSessionConfigOption):
            request = SetConfigOptionBooleanRequest(
                session_id=state.session_id, config_id=option.config_id, value=value == "true"
            )
        else:
            request = SetConfigOptionIdRequest(
                session_id=state.session_id, config_id=option.config_id, value=value
            )
        with state.held():
            response = await self._connection.set_session_config_option(request)
        if response and response.config_options:
            state.config_options = list(response.config_options)

    async def close_session(self, session_id: str) -> None:
        """Close an active ACP session on the remote agent."""
        if self._connection is not None:
            await self._connection.close_session(CloseSessionRequest(session_id=session_id))
        self._states.pop(session_id, None)

    def _schedule_closing(self) -> None:
        """Close idle sessions once the run of the turn ending here is over.

        Until then its session counts as busy: turns ending together would each find the
        others busy, and leave them all open.
        """
        runtime = active_runtime(self)

        async def sweep() -> None:
            if runtime is not None:
                await runtime.run_ended()
            self._close_idle_sessions()

        task = asyncio.create_task(sweep())
        self._sweeps.add(task)
        task.add_done_callback(self._sweeps.discard)

    def _close_idle_sessions(self) -> None:
        """Close idle ACP sessions of tasks beyond the limit, least recently used first.

        Those whose task can't be continued (its session left the pool's registry, like a
        worker call's) close whatever the limit. The others resume on their next turn, as
        after a restart. Sessions of a server's clients and the default one stay open.
        """
        if not self._reopens_sessions or self._connection is None:
            return
        # (A turn without history has its state under the ID of its fork, too)
        of_tasks = [s for sid, s in self._states.items() if s.of_task and sid == s.session_id]
        idle = [state for state in of_tasks if self._session_idle(state)]
        registry = self.agent_pool.sessions if self.agent_pool is not None else None
        gone = {
            state.session_id
            for state in idle
            if registry is not None and state.pool_session_id not in registry
        }
        for state in sessions_to_close(
            idle, limit=self._max_task_sessions, open_count=len(of_tasks), gone=gone
        ):
            acp_session_id = state.session_id
            del self._states[acp_session_id]  # Now, so a turn starting meanwhile resumes it
            if state.pool_session_id is not None:
                self._tool_bridge.drop_route(state.pool_session_id)
            closing = asyncio.create_task(self._close_remote_session(acp_session_id))
            self._closing[acp_session_id] = closing
            closing.add_done_callback(lambda _, sid=acp_session_id: self._closing.pop(sid, None))

    def _session_idle(self, state: ACPSessionState) -> bool:
        """Whether nothing of ours or the remote's runs in the session of ``state``."""
        runtime = self._runtimes.get(state.pool_session_id or "")
        ours = runtime is not None and (runtime.running or not runtime.idle)
        return not ours and not state.working

    async def _close_remote_session(self, acp_session_id: str) -> None:
        """Close a session on the remote; a failure only leaves it open there."""
        if self._connection is None:
            return
        self.log.info("Closing an idle ACP session", acp_session_id=acp_session_id)
        try:
            await self._connection.close_session(CloseSessionRequest(session_id=acp_session_id))
        except Exception as exc:  # noqa: BLE001
            self.log.warning(
                "Failed to close an ACP session", acp_session_id=acp_session_id, error=str(exc)
            )

    async def _cleanup(self) -> None:
        """Clean up resources."""
        closing = [*self._sweeps, *self._closing.values()]
        for task in closing:
            task.cancel()
        await asyncio.gather(*closing, return_exceptions=True)
        if self._conn_watcher is not None:
            self._conn_watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._conn_watcher
            self._conn_watcher = None
        if self._tool_bridge._mcp is not None:
            await self._tool_bridge.stop()
        self._client_handler = None
        self._outgoing_steers.clear()
        self._states.clear()
        if self._connection:
            try:
                await self._connection.close()
            except Exception:
                self.log.exception("Error closing ACP connection")
            self._connection = None
        if self._transport_stack is not None:
            try:
                await self._transport_stack.aclose()
            except Exception:
                self.log.exception("Error closing remote ACP transport")
            self._transport_stack = None

        if self._process and self._process.returncode is not None:  # Exited by itself
            self._process = None
        if self._process:
            try:
                self._process.terminate()
                await asyncio.wait_for(self._process.wait(), timeout=5.0)
            except TimeoutError:
                self._process.kill()
                await self._process.wait()
            except Exception:
                self.log.exception("Error terminating ACP process")
            self._process = None
        if self._stderr_task is not None:  # After the process: it may still log while exiting
            self._stderr_task.cancel()
            await asyncio.gather(self._stderr_task, return_exceptions=True)
            self._stderr_task = None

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
        from agentpool.agents.acp_agent.acp_converters import (
            convert_to_acp_content,
            to_finish_reason,
            to_run_usage,
        )
        from agentpool.agents.acp_agent.stream_adapter import AcpAgentStreamedResponse
        from agentpool.messaging.messages import TokenCost

        effective_input_provider = input_provider or self._input_provider
        run_context = self.get_context(data=deps, input_provider=effective_input_provider)
        if not self._connection:
            raise AgentNotInitializedError
        has_session_tools = await self._prepare_session_bridge()
        # The session's ACP session: new, or resumed in this connection (after a restart)
        if self._sdk_session_id is None:
            await self._create_session()
        elif self._sdk_session_id not in self._states:
            await self._load_acp_session(self._sdk_session_id, replay=False)
        elif has_session_tools and not self._states[self._sdk_session_id].has_bridge:
            if self._reopens_sessions:
                await self._load_acp_session(self._sdk_session_id, replay=False)
            else:
                self.log.warning("The agent can't reopen its session: its tools aren't offered")
        state = self._state
        assert state is not None
        state.last_used = time.monotonic()
        state.input_provider = effective_input_provider
        run_session_id = session_id or self.session_id
        assert run_session_id is not None

        run_id = str(uuid.uuid4())
        state.clear()
        reconstructor = MessageReconstructor(
            initial_prompts=prompts,
            model_name=self.model_name,
            provider_name=self._provider_type,
        )
        yield RunStartedEvent(session_id=run_session_id, run_id=run_id, agent_name=self.name)
        if self.storage:
            await self.storage.update_sdk_session_id(run_session_id, state.session_id)
        final_blocks = convert_to_acp_content(prompts)
        # Handle ephemeral execution (fork session if store_history=False)
        acp_session_id = state.session_id
        if not store_history:
            fork_response = await self._connection.fork_session(
                ForkSessionRequest(
                    session_id=state.session_id,
                    cwd=self._resolve_cwd(),
                    mcp_servers=self._session_mcp_servers() or MISSING,
                )
            )
            acp_session_id = fork_response.session_id
            self._states[acp_session_id] = state  # Its updates are this turn's
            self.log.debug("Forked session", parent=state.session_id, fork=acp_session_id)

        # Register the per-turn future BEFORE calling session/prompt so a fast
        # idle state_update arriving concurrently with the prompt ack is never missed.
        turn_done: asyncio.Future[IdleStateSessionUpdate] = (
            asyncio.get_running_loop().create_future()
        )
        state.turn_done = turn_done
        state.active_turn_session_id = acp_session_id

        route = state.pool_session_id if state.pool_session_id is not None else DEFAULT_ROUTE
        bridge_context = self._tool_bridge.set_run_context(
            run_context, prompt=prompts, route=route, track_tool_starts=True
        )
        idles: list[IdleStateSessionUpdate] = []

        async def _on_idle(
            idle: IdleStateSessionUpdate, current_epoch: int
        ) -> tuple[bool, list[RichAgentStreamEvent[str]]]:
            idles.append(idle)
            candidates = [
                s
                for s in list(state.pending_steers)
                if not s.emitted and (s.answered_epoch is None or s.answered_epoch > current_epoch)
            ]
            if not candidates:
                return False, []
            for steer in candidates:
                if (
                    steer.answered_epoch is None
                    and steer.task is not None
                    and not steer.task.done()
                ):
                    await self._send_cancel_for_steer(steer)
            tasks = [s.task for s in candidates if s.task is not None]
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

            extra_events: list[RichAgentStreamEvent[str]] = []
            continue_turn = False
            for steer in candidates:
                if steer.message_id is not None:
                    if steer.answered_epoch is not None and steer.answered_epoch <= current_epoch:
                        if (ev := state.emit_steer_inserted(steer)) is not None:
                            extra_events.append(ev)
                    else:
                        continue_turn = True
                else:
                    state.remove_pending_steer(steer)
                    if steer.withdrawing:
                        steer.handle.mark_withdrawn()
                    elif steer.handle.mark_not_inserted() and steer.fallback_to_queue:
                        self.queue_prompt(steer.text, session_id=run_session_id)

            if not continue_turn:
                return False, extra_events

            stop_reason = idle.stop_reason if is_set(idle.stop_reason) else None
            idle_error = idle.error if is_set(idle.error) else None
            if stop_reason == "error" or idle_error is not None:
                extra_events.append(self._idle_error_event(idle_error, run_id))
            return True, extra_events

        streamed_response = AcpAgentStreamedResponse(
            provider_name="acp",
            state=state,
            update_event=state.update_event,
            turn_done=turn_done,
            agent_name=self.name,
            session_id=run_session_id,
            on_idle=_on_idle,
        )

        try:
            if self._cancelled:
                # Interrupted before the prompt went out: the cancel reached an idle remote
                # agent and did nothing there, so don't start its turn at all
                raise asyncio.CancelledError  # noqa: TRY301 (the cancel path below)
            self.log.debug("Starting streaming prompt", num_blocks=len(final_blocks))
            async with bridge_context as bridge_route:
                initial_resp = await self._connection.prompt(
                    PromptRequest(
                        session_id=acp_session_id,
                        prompt=final_blocks,
                        idempotency_key=run_id,
                    )
                )
                state.initial_message_id = initial_resp.message_id
                async with merge_queue_into_iterator(
                    streamed_response, self._event_queue
                ) as merged_events:
                    # On interrupt, keep draining: the remote agent flushes its last updates
                    # and ends the turn with idle state_update (stopReason "cancelled").
                    async for merged in merged_events:
                        # Bridge tools report progress on their own channel: after the start
                        for event in state.tool_event_order.feed(merged):
                            if isinstance(event, ToolCallStartEvent):
                                bridge_route.note_tool_start(
                                    event.tool_call_id, event.tool_name, event.raw_input
                                )
                            if isinstance(event, SteerInsertedEvent):
                                reconstructor.add_user_prompt(event.text)
                            else:
                                reconstructor.observe(event)
                            yield event
                    for event in state.tool_event_order.flush():
                        if isinstance(event, SteerInsertedEvent):
                            reconstructor.add_user_prompt(event.text)
                        else:
                            reconstructor.observe(event)
                        yield event
        except asyncio.CancelledError:
            self.log.info("Stream cancelled via task cancellation")
            self._cancelled = True
            if not turn_done.done():
                turn_done.cancel()
        finally:
            for steer in list(state.pending_steers):
                self._outgoing_steers.pop(steer.steer_id, None)
                if steer.task is not None and not steer.task.done():
                    steer.task.cancel()
                if not steer.emitted:
                    if steer.withdrawing:
                        steer.handle.mark_withdrawn()
                    else:
                        steer.handle.mark_not_inserted()
            state.clear_turn_steers()
            state.turn_done = None
            state.active_turn_session_id = None
            if acp_session_id != state.session_id:
                self._states.pop(acp_session_id, None)  # The ephemeral fork is done
                with contextlib.suppress(Exception):
                    await self._connection.close_session(
                        CloseSessionRequest(session_id=acp_session_id)
                    )
            self._schedule_closing()

        if not turn_done.done() or turn_done.cancelled():
            reconstructor.flush()
            message = ChatMessage[str](
                content=reconstructor.text_content,
                role="assistant",
                name=self.name,
                message_id=message_id or str(uuid.uuid4()),
                session_id=run_session_id,
                parent_id=user_msg.message_id,
                model_name=self.model_name,
                messages=reconstructor.model_messages,
                finish_reason="stop",
            )
            yield StreamCompleteEvent(message=message)
            return

        idle = turn_done.result()
        stop_reason = idle.stop_reason if is_set(idle.stop_reason) else None
        idle_error = idle.error if is_set(idle.error) else None
        finish_reason: FinishReason
        if stop_reason == "error" or idle_error is not None:
            yield self._idle_error_event(idle_error, run_id)
            finish_reason = "error"
        else:
            finish_reason = to_finish_reason(stop_reason)

        reconstructor.flush(finish_reason=finish_reason)
        text_content = reconstructor.text_content
        final_idles = idles or [idle]
        # The turn's model calls come as token_usage updates. Agents that don't send those
        # yet report on the idle state (a field ACP removed); one in transition sends
        # both, for the same tokens: the updates win.
        usage_updates = [to_run_usage(t.usage) for t in state.turn_token_usage] or [
            to_run_usage(i.usage) for i in final_idles if is_set(i.usage) and i.usage is not None
        ]
        if usage_updates:
            usage = RunUsage()
            for turn_usage in usage_updates:
                usage.incr(turn_usage)
            # ACP doesn't say how many model requests these are: as many as it answered with
            usage.requests = sum(isinstance(m, ModelResponse) for m in reconstructor.model_messages)
            cost_info = TokenCost.from_usage(usage, self.model_name or "unknown")
        else:
            usage, cost_info = calculate_usage_from_parts(
                input_parts=prompts,
                response_parts=reconstructor.all_response_parts,
                text_content=text_content,
                model_name=self.model_name,
            )

        message = ChatMessage[str](
            content=text_content,
            role="assistant",
            name=self.name,
            message_id=message_id or str(uuid.uuid4()),
            session_id=run_session_id,
            parent_id=user_msg.message_id,
            model_name=self.model_name,
            messages=reconstructor.model_messages,
            finish_reason=finish_reason,
            usage=usage,
            cost_info=cost_info,
        )
        yield StreamCompleteEvent(message=message)

    def _model_option(self) -> SelectSessionConfigOption | None:
        """Return the remote agent's model selector config option, if any."""
        return next(
            (
                opt
                for opt in self._config_view()
                if isinstance(opt, SelectSessionConfigOption)
                and is_set(opt.category)
                and opt.category == "model"
            ),
            None,
        )

    @property
    def model_name(self) -> str | None:
        """Get the model name in a consistent format."""
        return option.current_value if (option := self._model_option()) else None

    def is_backend_command(self, name: str) -> bool:
        """The remote agent's commands run on it: ``/name args`` goes to it as the prompt."""
        commands = self._state.available_commands if self._state else None
        return commands is not None and any(c.name == name for c in commands.available_commands)

    async def set_model(self, model: str) -> None:
        """Update the model for the current session via ACP v2 config options."""
        option = self._model_option()
        await self._set_mode(model, option.config_id if option else "model")

    async def set_auto_approve(self, auto_approve: bool) -> None:
        """Set auto-approve mode for permission requests.

        Args:
            auto_approve: If True, automatically approve all permission requests.
                         If False, forward to callback/input_provider.
        """
        self.auto_approve = auto_approve
        self.log.info("Auto-approve mode changed", auto_approve=auto_approve)

    async def steer(
        self,
        message: str,
        *,
        interrupt: bool = False,
        session_id: str | None = None,
        fallback_to_queue: bool = True,
    ) -> SteerHandle:
        """Steer a running turn natively when the remote advertises ``delivery.steer``."""
        runtimes = self._runtimes_of(session_id)
        with activate(self, runtimes[0]) if runtimes else contextlib.nullcontext():
            acp_session_id = self._sdk_session_id
        state = self._states.get(acp_session_id) if acp_session_id else None
        if (
            self.capabilities.native_steer
            and self._connection is not None
            and state is not None
            and (target_session_id := state.active_turn_session_id) is not None
        ):
            if interrupt:
                if fallback_to_queue:
                    self.queue_prompt(message, session_id=session_id)
                await self.interrupt(session_id=session_id)
                return SteerHandle.resolved("not_inserted")
            return await self._send_native_steer(
                state,
                target_session_id,
                message,
                session_id=session_id,
                fallback_to_queue=fallback_to_queue,
            )
        if not fallback_to_queue:
            return SteerHandle.resolved("not_inserted")
        return await super().steer(
            message,
            interrupt=interrupt,
            session_id=session_id,
            fallback_to_queue=fallback_to_queue,
        )

    async def _send_cancel_for_steer(self, steer: PendingSteer) -> None:
        """Send ``$/cancel_request`` at most once for ``steer``."""
        if steer.cancel_sent or steer.request_id is None or self._connection is None:
            return
        steer.cancel_sent = True
        try:
            await self._connection.connection.cancel_request(steer.request_id)
        except Exception:  # noqa: BLE001
            self.log.debug(
                "Failed to send $/cancel_request for steer",
                steer_id=steer.steer_id,
                request_id=steer.request_id,
            )

    async def _wait_steer_sent_or_done(self, steer: PendingSteer) -> None:
        """Wait until ``steer`` has been written to the wire or its request task ended."""
        if steer.sent.is_set() or steer.task is None or steer.task.done():
            return
        sent_waiter = asyncio.create_task(steer.sent.wait())
        try:
            await asyncio.wait({sent_waiter, steer.task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            sent_waiter.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sent_waiter

    async def _withdraw_steer(self, state: ACPSessionState, steer: PendingSteer) -> bool:
        """Withdraw ``steer`` via ``$/cancel_request``; return True if guaranteed not inserted."""
        steer.withdrawing = True
        if steer.message_id is not None:
            return False
        task = steer.task
        assert task is not None
        if task.done():
            result = task.result() if not task.cancelled() else None
            return result is None
        await self._wait_steer_sent_or_done(steer)
        if steer.message_id is not None:
            return False
        if not task.done():
            await self._send_cancel_for_steer(steer)
        result = await asyncio.shield(task)
        if result is not None or steer.message_id is not None:
            return False
        state.remove_pending_steer(steer)
        return True

    async def _run_steer_request(
        self,
        state: ACPSessionState,
        steer: PendingSteer,
        request: PromptRequest,
    ) -> PromptResponse | None:
        """Run one ``session/prompt(delivery="steer")`` request until response or cancellation."""
        assert self._connection is not None

        def _on_answered(raw_msg: dict[str, Any]) -> None:
            result = raw_msg.get("result")
            if isinstance(result, dict) and isinstance(mid := result.get("messageId"), str):
                state.record_steer_answered(steer, mid)

        try:
            raw = await self._connection.connection.send_request(
                "session/prompt",
                to_wire(request),
                on_answered=_on_answered,
            )
            response = PromptResponse.model_validate(raw)
        except RequestError as exc:
            if exc.code == REQUEST_CANCELLED:
                self.log.debug("Steer withdrawn on remote ACP agent", steer_id=steer.steer_id)
            else:
                self.log.warning(
                    "Remote ACP agent rejected steer",
                    steer_id=steer.steer_id,
                    code=exc.code,
                    error=str(exc),
                )
            return None
        except ConnectionError, asyncio.CancelledError:
            return None
        except Exception:
            self.log.exception("Unexpected error during ACP steer request", steer_id=steer.steer_id)
            return None
        if steer.message_id is None:
            state.record_steer_answered(steer, response.message_id)
        if not steer.emitted and response.message_id not in state.seen_user_message_ids:
            state.add_steer_marker(steer)
        return response

    async def _send_native_steer(
        self,
        state: ACPSessionState,
        target_session_id: str,
        message: str,
        *,
        session_id: str | None,
        fallback_to_queue: bool,
    ) -> SteerHandle:
        """Send ``session/prompt(delivery="steer")`` on ``target_session_id`` as a task."""
        steer_id = str(uuid.uuid4())
        steer: PendingSteer
        handle = SteerHandle(
            steer_id=steer_id,
            withdraw=lambda: self._withdraw_steer(state, steer),
        )
        steer = PendingSteer(
            steer_id=steer_id,
            text=message,
            handle=handle,
            fallback_to_queue=fallback_to_queue,
        )
        state.pending_steers.append(steer)
        self._outgoing_steers[steer_id] = steer

        request = PromptRequest(
            session_id=target_session_id,
            prompt=[TextContent(text=message)],
            delivery="steer",
            idempotency_key=steer_id,
        )
        steer.task = asyncio.create_task(
            self._run_steer_request(state, steer, request),
            name=f"acp-steer-{steer_id[:8]}",
        )
        steer.task.add_done_callback(lambda _: state.steer_answered_event.set())
        await self._wait_steer_sent_or_done(steer)

        if steer.task.done() and steer.message_id is None:
            self._outgoing_steers.pop(steer_id, None)
            state.remove_pending_steer(steer)
            if steer.withdrawing:
                handle.mark_withdrawn()
            elif handle.mark_not_inserted() and fallback_to_queue:
                self.queue_prompt(message, session_id=session_id)
        return handle

    async def _withdraw_pending_steers_for_interrupt(self, state: ACPSessionState) -> None:
        """Withdraw pending remote steers before ``session/cancel`` so they don't start Turn 2."""
        to_cancel = [
            s
            for s in list(state.pending_steers)
            if s.message_id is None and s.task is not None and not s.task.done()
        ]
        if not to_cancel:
            return
        for steer in to_cancel:
            await self._send_cancel_for_steer(steer)
        tasks = [s.task for s in to_cancel if s.task is not None]
        if tasks:
            await asyncio.wait(tasks, timeout=CANCEL_GRACE_PERIOD)
        for steer in to_cancel:
            if steer.task is not None and steer.task.done() and steer.message_id is None:
                state.remove_pending_steer(steer)
                if steer.withdrawing:
                    steer.handle.mark_withdrawn()
                else:
                    steer.handle.mark_not_inserted()

    async def _interrupt(self) -> None:
        """Cancel the remote prompt turn, forcing it if the agent does not comply in time."""
        state = self._state  # Of the session being interrupted
        if self._connection and state is not None:
            await self._withdraw_pending_steers_for_interrupt(state)
            cancel_session_id = state.active_turn_session_id or state.session_id
            try:
                await self._connection.cancel(
                    CancelSessionNotification(session_id=cancel_session_id)
                )
                self.log.info("Sent cancel notification to ACP server")
            except Exception:
                self.log.exception("Failed to send cancel notification to ACP server")

        if state is not None and (turn_done := state.turn_done) and not turn_done.done():
            # Graceful: the agent should end the turn with state_update idle ("cancelled")
            done, _ = await asyncio.wait({turn_done}, timeout=CANCEL_GRACE_PERIOD)
            if done:
                return
            turn_done.cancel()
            state.update_event.set()
            self.log.warning("ACP agent ignored session/cancel, cancelled turn wait")
        if self._current_stream_task and not self._current_stream_task.done():
            self._current_stream_task.cancel()

    async def get_available_models(self) -> list[ModelInfo] | None:
        """Get available models from the ACP session state."""
        from agentpool.llm.model_info import ModelInfo

        if not (option := self._model_option()):
            return None
        choices = [
            choice
            for item in option.options
            for choice in ([item] if isinstance(item, SessionConfigSelectOption) else item.options)
        ]
        return [
            ModelInfo(
                id=c.value,
                name=c.name,
                description=c.description if is_set(c.description) else None,
            )
            for c in choices
        ]

    async def get_auth_status(self) -> AuthStatus:
        """Forward ``auth/status`` to the remote agent if it supports it."""
        from agentpool.agents.acp_agent.acp_converters import acp_to_native_auth_status
        from agentpool.agents.auth import AuthStatus

        if not (self._connection and supports(self._caps, "auth.status")):
            return AuthStatus(state="unknown")
        try:
            response = await self._connection.auth_status(AuthStatusRequest())
        except Exception:
            self.log.exception("Failed to get auth status from ACP agent")
            return AuthStatus(state="unknown")
        return acp_to_native_auth_status(response)

    def _idle_error_event(self, error: Error | None, run_id: str) -> RunErrorEvent:
        """The failure an ``idle`` state with ``stopReason: "error"`` reports.

        A ``-32003`` (Quota exceeded) error keeps the limit it names.
        """
        from agentpool.agents.acp_agent.acp_converters import acp_to_native_quota_exceeded

        if error is None:
            return RunErrorEvent(message="ACP turn failed", run_id=run_id, agent_name=self.name)
        return RunErrorEvent(
            message=error.message,
            code=str(error.code),
            run_id=run_id,
            agent_name=self.name,
            quota_exceeded=acp_to_native_quota_exceeded(error),
        )

    async def get_quota_status(self) -> QuotaStatus | None:
        """Forward ``quota/status`` to the remote agent if it advertises ``quota``.

        Its ``quota/status_update`` notifications arrive through ``receive_quota``.

        Raises:
            RequestError: The remote agent could not get its quota data
        """
        from agentpool.agents.acp_agent.acp_converters import acp_to_native_quota

        if not (self._connection and supports(self._caps, "quota")):
            return None
        response = await self._connection.quota_status(QuotaStatusRequest())
        status = acp_to_native_quota(response.pools)
        await self._set_quota(status)
        return status

    async def receive_quota(self, status: QuotaStatus) -> None:
        """A ``quota/status_update`` of the remote agent: its new snapshot."""
        await self._set_quota(status)

    async def get_modes(self) -> list[ModeCategory]:
        """Get available modes from the ACP v2 session config options.

        A session whose ACP session doesn't exist yet sees the options of the node's
        own session with the values it will be created with (see ``_config_view``).
        """
        from agentpool.agents.acp_agent.acp_converters import to_native_modes

        return to_native_modes(self._config_view())

    async def _set_mode(self, mode_id: str | bool, category_id: str) -> None:
        """Forward a config option / mode change to the remote ACP v2 server.

        Within a session it is also kept on the session (``SessionOverrides.modes``,
        stored with it), so it is set again when the session is resumed. Before the
        session's ACP session exists, it is only kept: the session is created with it.
        """
        state = self._state
        if not self._connection or (state is None and self._explicit_session is None):
            raise RuntimeError("Not connected to ACP server")

        # Boolean options are exposed as categories with the values "true" and "false"
        if isinstance(mode_id, bool):
            mode_id = str(mode_id).lower()
        available_modes = await self.get_modes()
        matching_category = next((c for c in available_modes if c.id == category_id), None)
        if matching_category is None:
            # Also allow addressing a config option by its semantic category (e.g. "mode")
            matching_category = next(
                (c for c in available_modes if c.category == category_id), None
            )
        if matching_category is None:
            available_cats = {c.id for c in available_modes}
            raise UnknownCategoryError(category_id, sorted(available_cats))

        valid_ids = {str(m.value) for m in matching_category.available_modes}
        if mode_id not in valid_ids:
            raise UnknownModeError(mode_id, sorted(valid_ids))

        target_config_id = matching_category.id
        option = value_options(self._config_view()).get(target_config_id)
        if option is None:
            raise UnknownCategoryError(category_id, sorted(c.id for c in available_modes))
        is_boolean = isinstance(option, BooleanSessionConfigOption)
        if state is not None:
            await self._send_config_option(state, option, mode_id)
        if self._set_session_mode(target_config_id, mode_id):
            await self._save_session_overrides()
        await self.update_state(
            config_id=target_config_id,
            value_id=(mode_id == "true") if is_boolean else mode_id,
        )

    async def list_sessions(
        self,
        *,
        cwd: str | None = None,
        limit: int | None = None,
    ) -> list[SessionData]:
        """List sessions from the remote ACP server."""
        from agentpool.sessions.models import SessionData

        if not self._connection:
            raise RuntimeError("Not connected to ACP server")
        if not self._lists_sessions:  # a v1 agent without sessionCapabilities.list
            return []
        listed: dict[str, SessionInfo] = {}
        cursor: str | None = None
        cursors: set[str | None] = set()
        try:
            while limit is None or len(listed) < limit:
                cursors.add(cursor)
                response = await self._connection.list_sessions(
                    ListSessionsRequest(
                        cwd=cwd if cwd is not None else MISSING,
                        cursor=cursor if cursor is not None else MISSING,
                    )
                )
                known = len(listed)
                listed |= {session.session_id: session for session in response.sessions}
                cursor = response.next_cursor if is_set(response.next_cursor) else None
                # A page can be empty (an agent that filters by folder after cutting the pages),
                # but one with sessions that are all known, or a known cursor, goes in circles
                circles = cursor in cursors or (response.sessions and len(listed) == known)
                if not cursor or circles:
                    break
        except Exception as e:
            if isinstance(e, RequestError) and e.code == METHOD_NOT_FOUND:
                self.log.debug("ACP server does not support session/list")
                self._lists_sessions = False
            else:
                self.log.exception("Failed to list sessions from ACP server")
            if not listed:
                return []
        result: list[SessionData] = []
        for acp_session in listed.values():
            raw_updated_at = acp_session.updated_at if is_set(acp_session.updated_at) else None
            updated_at = get_updated_at(raw_updated_at)
            meta = (
                acp_session.field_meta
                if is_set(acp_session.field_meta) and acp_session.field_meta
                else {}
            )
            created_at = updated_at
            if meta_created := meta.get("created_at"):
                created_at = get_updated_at(meta_created)
            raw_title = acp_session.title if is_set(acp_session.title) else None
            session_data = SessionData(
                session_id=acp_session.session_id,
                agent_name=self.name,
                cwd=acp_session.cwd,
                created_at=created_at,
                last_active=updated_at,
                pool_id=meta.get("pool_id"),
                project_id=meta.get("project_id"),
                parent_id=meta.get("parent_id"),
                version=meta.get("version", "1"),
                metadata={"title": raw_title} if raw_title else {},
            )
            result.append(session_data)
        self._sessions_cache = result
        if limit is not None:
            result = result[:limit]
        return result

    async def start_new_session(self) -> None:
        """Start a fresh session on the remote ACP server."""
        await super().start_new_session()
        if self._connection is None:
            self._sdk_session_id = None
        else:
            await self._create_session()

    async def _load_acp_session(
        self, acp_session_id: str, *, replay: bool = True
    ) -> list[SessionUpdate]:
        """Resume ``acp_session_id`` as the ACP session of the session acting.

        When ``replay`` is True, requests full replay via ``replay_from=ReplayFromStart()``
        and returns the updates replayed up to ``replay_complete``.
        """
        if not self._connection:
            raise AgentNotInitializedError
        # However long that takes: a close arriving after the resume would end the session
        if (closing := self._closing.get(acp_session_id)) is not None:
            await asyncio.wait([closing])
        mcp_servers = self._session_mcp_servers()
        initial = self._initial_config_options()
        previous_id, previous_state = self._sdk_session_id, self._states.get(acp_session_id)
        state = self._open_state(acp_session_id)
        state.has_bridge = self._has_bridge_server(mcp_servers)
        with state.held():  # Not closed as idle meanwhile
            if replay:
                state.start_load()
            try:
                response = await self._connection.resume_session(
                    ResumeSessionRequest(
                        session_id=acp_session_id,
                        cwd=self._resolve_cwd(),
                        mcp_servers=mcp_servers or MISSING,
                        replay_from=ReplayFromStart() if replay else MISSING,
                        config_options=initial or MISSING,
                    )
                )
            except BaseException:  # The session acting keeps the ACP session it had
                state.finish_load()
                if previous_state is not None:
                    self._states[acp_session_id] = previous_state
                else:
                    self._states.pop(acp_session_id, None)
                self._sdk_session_id = previous_id
                raise
            raw_updates = state.finish_load()
            if replay and not state.replay_complete:
                self.log.debug(
                    "Session resume ended without replay_complete",
                    session_id=acp_session_id,
                    updates_received=len(raw_updates),
                )
            state.clear()  # Replayed, not the next turn's
            if is_set(response.config_options):
                state.config_options = list(response.config_options)
            self._apply_initial_commands(state, response.available_commands)
            await self._apply_config_values(state)
        return raw_updates

    async def load_session(self, session_id: str) -> SessionData | None:
        """Resume a session of the remote ACP server for the session acting, with its history.

        Args:
            session_id: A pool session ID, whose ACP session is stored as its
                ``sdk_session_id``, or the ID of an ACP session listed from the server
        """
        from agentpool.agents.acp_agent.acp_converters import acp_notifications_to_messages
        from agentpool.sessions.models import SessionData
        from agentpool.utils.time_utils import get_now

        if not self._connection:
            self.log.error("Cannot load session: not connected to ACP server")
            return None
        storage = self.storage
        pool_session = await storage.load_session(session_id) if storage is not None else None
        # The ACP server knows only its own session IDs, never the pool's
        acp_session_id = (
            pool_session.sdk_session_id
            if pool_session is not None and pool_session.sdk_session_id
            else session_id
        )
        try:
            raw_updates = await self._load_acp_session(acp_session_id, replay=True)
        except Exception:
            self.log.exception("Failed to resume session from ACP server", session_id=session_id)
            return None
        if raw_updates:
            messages = acp_notifications_to_messages(
                raw_updates,
                session_id=session_id,
                agent_name=self.name,
                model_name=self.model_name,
            )
            self._history.chat_messages.clear()  # The session acting's
            self._history.chat_messages.extend(messages)
            self.log.info("Restored session", session_id=session_id, msg_count=len(messages))
        self.log.info("Session resumed from ACP server", session_id=acp_session_id)

        def find_in_cache(sid: str) -> SessionData | None:
            if self._sessions_cache is None:
                return None
            return next((s for s in self._sessions_cache if s.session_id == sid), None)

        if session_info := find_in_cache(acp_session_id):
            return session_info
        try:
            await self.list_sessions()
            if session_info := find_in_cache(acp_session_id):
                return session_info
        except Exception:  # noqa: BLE001
            self.log.debug("Could not fetch session metadata", session_id=acp_session_id)
        now = get_now()
        return SessionData(
            session_id=session_id,
            agent_name=self.name,
            cwd=self._resolve_cwd(),
            sdk_session_id=acp_session_id,
            last_active=now,
            created_at=now,
        )


if __name__ == "__main__":

    async def main() -> None:
        async with ACPAgent(command="claude-agent-acp") as agent:
            async for event in agent.run_stream("hello"):
                print(event)

    asyncio.run(main())
