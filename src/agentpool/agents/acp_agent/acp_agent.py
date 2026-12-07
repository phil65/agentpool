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
from datetime import datetime
from importlib.metadata import metadata as pkg_metadata
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self
import uuid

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
    PromptSuggestionsCapabilities,
    ReplayFromStart,
    ResumeSessionRequest,
    SelectSessionConfigOption,
    SessionConfigSelectOption,
    SetConfigOptionBooleanRequest,
    SetConfigOptionIdRequest,
    is_set,
    supports,
)
import anyio
from pydantic import MISSING

from agentpool.agents.acp_agent.session_state import PROTOCOL_VERSION, ACPSessionState
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.capabilities import AgentCapabilities as RuntimeCapabilities
from agentpool.agents.events import RunErrorEvent, RunStartedEvent, StreamCompleteEvent
from agentpool.agents.events.reconstructor import MessageReconstructor
from agentpool.agents.exceptions import (
    AgentNotInitializedError,
    UnknownCategoryError,
    UnknownModeError,
)
from agentpool.log import get_logger
from agentpool.mcp_server.tool_bridge import DEFAULT_ROUTE
from agentpool.messaging import ChatMessage
from agentpool.utils.streams import merge_queue_into_iterator
from agentpool.utils.subprocess_utils import SubprocessError, run_with_process_monitor
from agentpool.utils.token_breakdown import calculate_usage_from_parts


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
    from types import TracebackType

    from aclientp.schema.v2 import (
        AgentCapabilities,
        IdleStateSessionUpdate,
        McpServer,
        RequestPermissionRequest,
        RequestPermissionResponse,
        SessionUpdate,
    )
    from aclientp.v2.client import ClientSideConnection
    from anyio.abc import ByteReceiveStream, ByteSendStream, Process
    from exxec import ExecutionEnvironment
    from pydantic_ai import FinishReason, UserContent
    from slashed import BaseCommand
    from tokonomics.model_discovery.model_info import ModelInfo

    from agentpool.agents.acp_agent.client_handler import ACPClientHandler
    from agentpool.agents.auth import AuthStatus
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.modes import ModeCategory
    from agentpool.common_types import AnyEventHandlerType
    from agentpool.delegation import AgentPool
    from agentpool.hooks import AgentHooks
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

    def __init__(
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
            env_vars: Environment variables for the subprocess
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
        self._connection: ClientSideConnection | None = None
        self._conn_watcher: asyncio.Task[None] | None = None
        self._client_handler: ACPClientHandler | None = None
        self._agent_info: Implementation | None = None
        self._caps: AgentCapabilities | None = None
        self._sdk_session_id = session_id
        self._states: dict[str, ACPSessionState] = {}
        """State of each session of the ACP server we use, by its ID."""
        self._extra_mcp_servers: list[McpServer] = []
        self._sessions_cache: list[SessionData] | None = None
        # Create bridge (not started yet) - pass injection_manager for mid-run injection support
        self._tool_bridge = ToolManagerBridge(node=self)

    # --- Sessions of the ACP server ----------------------------------------------------

    def _resolve_cwd(self) -> str:
        """Return an absolute working directory path for ACP v2 session requests."""
        if not self._cwd:
            return str(Path.cwd())
        path = Path(self._cwd)
        return self._cwd if path.is_absolute() else str(path.resolve())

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
        )
        self._states[acp_session_id] = state
        self._sdk_session_id = acp_session_id
        return state

    def _session_mcp_servers(self) -> list[McpServer]:
        """MCP servers of an ACP session of the session acting (the bridge on its route)."""
        from agentpool.agents.acp_agent.acp_converters import mcp_config_to_acp
        from agentpool.agents.acp_agent.helpers import filter_servers_by_capabilities

        servers: list[McpServer] = [*self._extra_mcp_servers]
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

        For nested ACP agents: a server session forwards its own to its client. Without a
        callback for the session, the latest one set is used (or the input provider).
        """
        self._permission_callbacks.pop(session_id, None)
        if callback is not None:
            self._permission_callbacks[session_id] = callback

    def permission_callback(self, session_id: str | None) -> PermissionCallback | None:
        """Where to forward the permission requests of pool session ``session_id``."""
        if (callback := self._permission_callbacks.get(session_id)) is not None:
            return callback
        if session_id is None and self._permission_callbacks:
            return next(reversed(self._permission_callbacks.values()))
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
        )

    async def _setup_toolsets(self) -> None:
        """Initialize toolsets and start bridge if needed."""
        if not self._tool_providers:
            return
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
        await anyio.sleep(0.3)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Clean up subprocess and connection."""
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
        self._env_vars = {**agent.dist.env, **self._env_vars}
        return await agent.prepare(self._args)

    async def _start_process(self) -> Process:
        """Start the ACP server subprocess."""
        cmd = await self._resolve_command()
        self.log.info("Starting ACP subprocess", command=cmd)
        env = {**os.environ, **self._env_vars}
        cwd = str(self._cwd) if self._cwd else None
        self._process = await anyio.open_process(cmd, env=env, cwd=cwd)
        if not self._process.stdin or not self._process.stdout:
            raise RuntimeError("Failed to create subprocess pipes")
        return self._process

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

    async def _initialize(self, reader: ByteReceiveStream, writer: ByteSendStream) -> None:
        """Initialize the ACP v2 connection (with v1 compat stream wrapper)."""
        from aclientp.v1_compat import wrap_v1_compat
        from aclientp.v2.client import ClientSideConnection

        from agentpool.agents.acp_agent.client_handler import ACPClientHandler

        self._client_handler = ACPClientHandler(self)
        compat_writer, compat_reader = wrap_v1_compat(writer, reader)
        self._connection = ClientSideConnection(
            to_client=self._client_handler,
            input_stream=compat_writer,
            output_stream=compat_reader,
        )
        init_response = await self._connection.initialize(self._init_request)
        self._agent_info = init_response.info
        self._caps = init_response.capabilities if is_set(init_response.capabilities) else None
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

    async def _create_session(self) -> None:
        """Create a new ACP v2 session for the session acting."""
        if not self._connection:
            raise AgentNotInitializedError
        mcp_servers = self._session_mcp_servers()
        request = NewSessionRequest(
            cwd=self._resolve_cwd(),
            mcp_servers=mcp_servers or MISSING,
        )
        response = await self._connection.new_session(request)
        state = self._open_state(response.session_id)
        if is_set(response.config_options):
            state.config_options = list(response.config_options)
        self._apply_initial_commands(state, response.available_commands)
        self.log.info("ACP session created", session_id=state.session_id, model=self.model_name)

    async def close_session(self, session_id: str) -> None:
        """Close an active ACP session on the remote agent."""
        if self._connection is not None:
            await self._connection.close_session(CloseSessionRequest(session_id=session_id))
        self._states.pop(session_id, None)

    async def _cleanup(self) -> None:
        """Clean up resources."""
        if self._conn_watcher is not None:
            self._conn_watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._conn_watcher
            self._conn_watcher = None
        if self._tool_bridge._mcp is not None:
            await self._tool_bridge.stop()
        self._extra_mcp_servers.clear()
        self._client_handler = None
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
        # The session's ACP session: new, or resumed in this connection (after a restart)
        if self._sdk_session_id is None:
            await self._create_session()
        elif self._sdk_session_id not in self._states:
            await self._load_acp_session(self._sdk_session_id, replay=False)
        state = self._state
        assert state is not None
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
        bridge_context = self._tool_bridge.set_run_context(run_context, prompt=prompts, route=route)
        streamed_response = AcpAgentStreamedResponse(
            provider_name="acp",
            state=state,
            update_event=state.update_event,
            turn_done=turn_done,
            agent_name=self.name,
            session_id=run_session_id,
        )

        try:
            self.log.debug("Starting streaming prompt", num_blocks=len(final_blocks))
            await self._connection.prompt(
                PromptRequest(
                    session_id=acp_session_id,
                    prompt=final_blocks,
                    idempotency_key=run_id,
                )
            )
            async with (
                bridge_context,
                merge_queue_into_iterator(streamed_response, self._event_queue) as merged_events,
            ):
                # On interrupt, keep draining: the remote agent flushes its last updates
                # and ends the turn with idle state_update (stopReason "cancelled").
                async for merged in merged_events:
                    # Bridge tools report progress on their own channel: after the start
                    for event in state.tool_event_order.feed(merged):
                        reconstructor.observe(event)
                        yield event
                for event in state.tool_event_order.flush():
                    reconstructor.observe(event)
                    yield event
        except asyncio.CancelledError:
            self.log.info("Stream cancelled via task cancellation")
            self._cancelled = True
            if not turn_done.done():
                turn_done.cancel()
        finally:
            state.turn_done = None
            state.active_turn_session_id = None
            if acp_session_id != state.session_id:
                self._states.pop(acp_session_id, None)  # The ephemeral fork is done
                with contextlib.suppress(Exception):
                    await self._connection.close_session(
                        CloseSessionRequest(session_id=acp_session_id)
                    )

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
            err_msg = idle_error.message if idle_error is not None else "ACP turn failed"
            err_code = str(idle_error.code) if idle_error is not None else None
            yield RunErrorEvent(
                message=err_msg,
                code=err_code,
                run_id=run_id,
                agent_name=self.name,
            )
            finish_reason = "error"
        else:
            finish_reason = to_finish_reason(stop_reason)

        reconstructor.flush(finish_reason=finish_reason)
        text_content = reconstructor.text_content
        if is_set(idle.usage) and idle.usage is not None:
            usage = to_run_usage(idle.usage)
            cost_info = await TokenCost.from_usage(
                usage=usage,
                model=self.model_name or "unknown",
                provider=self._provider_type,
            )
        else:
            usage, cost_info = await calculate_usage_from_parts(
                input_parts=prompts,
                response_parts=reconstructor.all_response_parts,
                text_content=text_content,
                model_name=self.model_name,
                provider=self._provider_type,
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
        if not self._state:
            return None
        return next(
            (
                opt
                for opt in self._state.config_options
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

    async def _interrupt(self) -> None:
        """Cancel the remote prompt turn, forcing it if the agent does not comply in time."""
        state = self._state  # Of the session being interrupted
        if self._connection and state is not None:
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
        from tokonomics.model_discovery.model_info import ModelInfo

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

    async def get_modes(self) -> list[ModeCategory]:
        """Get available modes from the ACP v2 session config options."""
        from agentpool.agents.acp_agent.acp_converters import to_native_modes

        if not self._state:
            return []
        return to_native_modes(self._state.config_options)

    async def _set_mode(self, mode_id: str | bool, category_id: str) -> None:
        """Forward a config option / mode change to the remote ACP v2 server."""
        if not self._connection or not self._sdk_session_id or not self._state:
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
        is_boolean = any(
            isinstance(o, BooleanSessionConfigOption) and o.config_id == target_config_id
            for o in self._state.config_options
        )
        request: SetConfigOptionBooleanRequest | SetConfigOptionIdRequest
        if is_boolean:
            request = SetConfigOptionBooleanRequest(
                session_id=self._sdk_session_id,
                config_id=target_config_id,
                value=mode_id == "true",
            )
        else:
            request = SetConfigOptionIdRequest(
                session_id=self._sdk_session_id,
                config_id=target_config_id,
                value=mode_id,
            )
        response = await self._connection.set_session_config_option(request)
        if response and response.config_options:
            self._state.config_options = list(response.config_options)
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
        try:
            response = await self._connection.list_sessions(
                ListSessionsRequest(cwd=cwd if cwd is not None else MISSING)
            )
        except Exception:
            self.log.exception("Failed to list sessions from ACP server")
            return []
        else:
            result: list[SessionData] = []
            for acp_session in response.sessions:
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
        mcp_servers = self._session_mcp_servers()
        previous_id, previous_state = self._sdk_session_id, self._states.get(acp_session_id)
        state = self._open_state(acp_session_id)
        if replay:
            state.start_load()
        try:
            response = await self._connection.resume_session(
                ResumeSessionRequest(
                    session_id=acp_session_id,
                    cwd=self._resolve_cwd(),
                    mcp_servers=mcp_servers or MISSING,
                    replay_from=ReplayFromStart() if replay else MISSING,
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
