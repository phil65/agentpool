"""Codex agent - wraps Codex app-server via JSON-RPC protocol."""

import asyncio
from contextlib import nullcontext, suppress
from contextvars import Context
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, ClassVar, Self, assert_never, cast
from uuid import uuid4

import anyenv
from codexed.models import (
    CollaborationMode,
    CommandExecutionRequestApprovalParams,
    CommandExecutionRequestApprovalResponse,
    FileChangeRequestApprovalParams,
    McpServerElicitationResponse,
    PermissionsRequestApprovalParams,
    Personality,
    ReasoningEffort,
    SandboxMode,
    Settings,
    SkillRequestApprovalParams,
)
from codexed.models.v2_protocol import SkillsChangedMessage
from pydantic import TypeAdapter
from pydantic_ai import RunUsage

from agentpool.agents.backend_position import BackendPosition
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.capabilities import AgentCapabilities
from agentpool.agents.codex_agent.codex_converters import (
    approval_response,
    codex_thread_options,
    elicitation_action,
    mcp_config_to_codex,
    mcp_tool_approval,
    options_taken_by,
    to_auth_status,
    to_finish_reason,
    to_model_info,
    to_sandbox_policy,
    to_session_data,
    turns_to_chat_messages,
    user_content_to_codex,
)
from agentpool.agents.codex_agent.notices import event_notice, notice_thread
from agentpool.agents.codex_agent.own_turns import OwnTurn, OwnTurns, is_spoken, user_text
from agentpool.agents.codex_agent.permission_rules import (
    command_prefix,
    is_allowed,
    proposed_rules,
)
from agentpool.agents.codex_agent.slash_commands import (
    REVIEW_COMMANDS,
    SkillCommand,
    create_command,
    find_command,
)
from agentpool.agents.codex_agent.stream_adapter import CodexStreamedResponse
from agentpool.agents.codex_agent.subagents import CodexSubagents, thread_of
from agentpool.agents.events import (
    NoticeEvent,
    RunErrorEvent,
    RunStartedEvent,
    SteerInsertedEvent,
    StreamCompleteEvent,
    UserMessageEvent,
)
from agentpool.agents.events.reconstructor import MessageReconstructor
from agentpool.agents.exceptions import AgentNotInitializedError, UnsupportedOperationError
from agentpool.agents.prompt_injection import SteerHandle
from agentpool.agents.runtime import RunRecord, activate, active_runtime
from agentpool.log import get_logger
from agentpool.mcp_server.tool_bridge import DEFAULT_ROUTE
from agentpool.messaging import ChatMessage
from agentpool.sessions.environment import (
    current_instructions,
    current_session_environment,
    instructions_update,
    use_session_environment,
)
from agentpool.tools.decisions import Approve, Deny, PermissionRule
from agentpool.utils.streams.helpers import closing, empty_stream, merge_queue_into_iterator


if TYPE_CHECKING:
    from collections.abc import AsyncIterable, AsyncIterator, Callable, Mapping, Sequence
    from types import TracebackType

    from codexed import CodexClient, ModeKind, Session
    from codexed.models import (
        CodexEvent,
        HttpMcpServer,
        McpServerConfig,
        McpServerElicitationRequestParams,
        Model,
        ToolRequestUserInputParams,
        ToolRequestUserInputResponse,
        TurnError,
    )
    from codexed.models.v2_protocol import McpServerStatusUpdatedNotification
    from codexed.models.v2_types import McpServerStartupState, ReasoningSummary
    from codexed.request_handlers import ApprovalParams, ApprovalResponse
    from exxec import ExecutionEnvironment
    from pydantic_ai import UserContent

    from agentpool.agents.agent_tasks import RunningTask
    from agentpool.agents.auth import AuthStatus
    from agentpool.agents.codex_agent.slash_commands import CodexCommand
    from agentpool.agents.codex_agent.subagents import SubagentItem
    from agentpool.agents.context import AgentContext
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.modes import ConfigOption
    from agentpool.agents.quota import QuotaStatus
    from agentpool.agents.realtime import RealtimeCall
    from agentpool.common_types import AnyEventHandlerType, MCPServerStatus, StrPath
    from agentpool.delegation import AgentPool
    from agentpool.hooks import AgentHooks
    from agentpool.llm.model_info import ModelInfo
    from agentpool.messaging import MessageHistory
    from agentpool.messaging.compaction import CompactionPipeline
    from agentpool.models.codex_agents import ApprovalPolicy, CodexAgentConfig
    from agentpool.resource_providers import ResourceProvider
    from agentpool.sessions import Session as PoolSession
    from agentpool.sessions.environment import SessionEnvironment
    from agentpool.sessions.models import SessionData
    from agentpool.ui.base import InputProvider
    from agentpool_config.events import EventConfig
    from agentpool_config.mcp_server import MCPServerConfig


logger = get_logger(__name__)

MCP_START_TIMEOUT = 30.0
"""Seconds a turn waits for our own MCP bridge (configured servers: ``init_timeout``)."""

MCP_REPORT_TIMEOUT = 2.0
"""Seconds a thread's first turn waits for Codex to tell that it starts its MCP servers."""

CONTEXT_POLL_SECONDS = 0.05
"""How often a request of a turn Codex started looks whether the turn is followed."""

QUOTA_TTL = 300.0
"""Seconds a rate limits read is reused (notifications update it meanwhile)."""


@dataclass(frozen=True, kw_only=True)
class ThreadOwner:
    """Whose turns run on a thread, for those Codex starts there itself."""

    session: PoolSession | None
    """None: the agent's default session."""
    environment: SessionEnvironment | None
    input_provider: InputProvider | None = None
    deps: Any = None


async def _interrupt_any(session: Session, turn_id: str) -> None:
    """Interrupt the turn running on the thread, whatever its ID (Codex takes "" for that)."""
    await session.turn_interrupt("")


class CodexAgent[TDeps = None, OutputDataT = str](BaseAgent[TDeps, OutputDataT]):
    """Agent running a Codex app-server (through codexed's CodexClient).

    Turns run on a Codex thread per session, all over one app-server; agentpool
    toolsets are exposed to Codex through an MCP bridge, which each thread reaches on its
    session's route (Codex connects MCP servers per thread). Settings set within a
    session (``use_session``) are that session's.
    """

    AGENT_TYPE: ClassVar = "codex"
    CAPABILITIES: ClassVar[AgentCapabilities] = AgentCapabilities(
        native_steer=True,
        structured_output=True,
        multimodal_input=True,
        live_model_discovery=True,
        native_compaction=True,
        native_fork=True,
        concurrent_sessions=True,
        session_instructions=True,  # The thread's developer instructions, changes per turn
        session_tools=True,  # Served per session on the tool bridge's route
        background_events=True,  # Turns Codex starts itself, subagents between turns
        realtime=True,  # thread/realtime/*, over WebRTC
        quota=True,  # account/rateLimits/read, kept current by account/rateLimits/updated
    )

    def __init__(  # noqa: PLR0915
        self,
        *,
        deps_type: type[TDeps] | None = None,
        name: str | None = None,
        description: str | None = None,
        display_name: str | None = None,
        model: str | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        base_instructions: str | None = None,
        developer_instructions: str | None = None,
        agent_pool: AgentPool[Any] | None = None,
        enable_logging: bool = True,
        mcp_servers: Sequence[str | MCPServerConfig] | None = None,
        env: ExecutionEnvironment | StrPath | None = None,
        input_provider: InputProvider | None = None,
        env_vars: dict[str, str] | None = None,
        output_type: type[OutputDataT] = str,  # type: ignore[assignment]  # ty:ignore[invalid-parameter-default]
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        hooks: AgentHooks | None = None,
        session_id: str | None = None,
        toolsets: list[ResourceProvider] | None = None,
        approval_policy: ApprovalPolicy | None = None,
        sandbox: SandboxMode | None = None,
        personality: Personality | None = None,
        collaboration_mode: ModeKind = "default",
        reasoning_summary: ReasoningSummary | None = "auto",
        thread_options: Mapping[str, Any] | None = None,
        event_configs: Sequence[EventConfig] | None = None,
        executable: str | None = None,
    ) -> None:
        """Initialize Codex agent.

        Args:
            name: Agent name
            deps_type: Type of dependencies for the agent
            description: Agent description
            display_name: Human-readable display name
            model: Model to use, as the app-server lists it (e.g., "gpt-6.2-sol")
            reasoning_effort: Reasoning effort level ("low", "medium", "high", "xhigh")
            base_instructions: Base system instructions for the session
            developer_instructions: Developer-provided instructions
            agent_pool: Agent pool for coordination
            enable_logging: Whether to enable database logging
            mcp_servers: MCP server configurations
            env: Execution environment
            input_provider: Provider for user input
            env_vars: Environment variables for the agent
            output_type: Output type for structured responses (default: str)
            event_handlers: Event handlers for this agent
            hooks: Agent hooks for pre/post tool execution
            session_id: Session/thread ID to resume on connect (avoids reconnect overhead)
            toolsets: Resource providers for tools to expose via MCP bridge
            approval_policy: Approval policy ("never", "on-request", "untrusted")
            sandbox: Sandbox mode ("read-only", "workspace-write", "danger-full-access")
            personality: Personality preset (none, friendly, pragmatic)
            collaboration_mode: Whether Codex works ("default") or only plans ("plan")
            reasoning_summary: How much of its thinking the model summarizes ("auto",
                "concise", "detailed", "none"; None: as in Codex's own config)
            thread_options: ``thread/start`` parameters passed through (those agentpool
                doesn't set itself; also on resume and fork, where Codex takes them)
            event_configs: Event trigger configurations
            executable: Path to the ``codex`` binary (default: ``codex`` from PATH)
        """
        from agentpool.mcp_server.tool_bridge import ToolManagerBridge
        from agentpool_config.mcp_server import BaseMCPServerConfig

        super().__init__(
            name=name or "codex",
            deps_type=deps_type,
            description=description,
            display_name=display_name,
            agent_pool=agent_pool,
            enable_logging=enable_logging,
            env=env,
            input_provider=input_provider,
            output_type=output_type,
            event_handlers=event_handlers,
            hooks=hooks,
            event_configs=event_configs,
        )

        # Codex settings
        self._base_instructions = base_instructions
        self._developer_instructions = developer_instructions
        self._own_approval_policy: ApprovalPolicy = approval_policy or "never"
        self._toolsets = toolsets or []
        self._env_vars = env_vars or {}
        self._executable = executable or "codex"
        # Client state
        self._client: CodexClient | None = None
        self._models: list[Model] | None = None
        """The app-server's models, once asked for."""
        self._rate_limits_read_at = float("-inf")
        """Monotonic time of the last account/rateLimits/read."""
        self._sdk_session_id = session_id
        self._sessions: dict[str, Session] = {}
        """Threads open in this client, by thread ID."""
        self._thread_routes: dict[str, str] = {}
        """Bridge route of each open thread (its session's; see ``ToolManagerBridge``)."""
        self._adapters: dict[str, CodexStreamedResponse] = {}
        """Stream of the turn running on each thread."""
        self._subagents = CodexSubagents(new_adapter=self._subagent_adapter)
        """Codex's own subagents: threads started by the sessions' threads."""
        self._own_turns = OwnTurns(start=self._start_own_turn)
        """Turns Codex started on the sessions' threads itself."""
        self._thread_owners: dict[str, ThreadOwner] = {}
        """Who used each open thread last."""
        self._thread_events: asyncio.Queue[CodexEvent | str | asyncio.Event] = asyncio.Queue()
        """Events outside the sessions' turns (a thread ID: that subagent became known; an
        ``asyncio.Event`` is set once all before it is handled)."""
        self._held_notices: dict[str, list[CodexEvent]] = {}
        """Notices about threads not known yet."""
        self._thread_events_task: asyncio.Task[None] | None = None
        self._mcp_status: dict[str, dict[str, McpServerStartupState]] = {}
        """How far each thread's MCP servers are, as Codex reports it."""
        self._mcp_unasked: dict[str, bool] = {}
        """Whether each open thread runs the configured servers' tools without asking."""
        self._thread_tools: dict[str, tuple[tuple[str, str, str], ...]] = {}
        """The session tools on the bridge when each open thread connected to it."""
        self._thread_modes: dict[str, ModeKind] = {}
        """The collaboration mode each thread was told (it keeps it), or may be in."""
        self._commands: dict[str, CodexCommand] = {}
        """Codex's commands by name: its reviewer, and the skills it found."""
        self._mcp_progress = asyncio.Event()
        """Set when that changes (or a turn waiting for it should stop waiting)."""
        self._thread_instructions: dict[str, str] = {}
        """The session's instructions as each thread has them (its developer instructions,
        then updates; a thread resumed here counts as having none)."""
        self._external_mcp_servers = [
            BaseMCPServerConfig.from_string(s) if isinstance(s, str) else s
            for s in mcp_servers or []
        ]
        # Extra MCP servers in Codex format (e.g., tool bridge)
        self._extra_mcp_servers: list[tuple[str, McpServerConfig]] = []
        # Settings of the agent; a session's own where set within it (see the properties)
        self._own_model: str | None = model
        self._own_effort: ReasoningEffort | None = reasoning_effort
        self._own_sandbox: SandboxMode | None = sandbox
        self._own_personality: Personality | None = personality
        self._own_collaboration_mode: ModeKind = collaboration_mode
        self._reasoning_summary: ReasoningSummary | None = reasoning_summary
        self._thread_options = codex_thread_options(thread_options or {})
        self._tool_bridge = ToolManagerBridge(node=self)

    # --- Settings: per session when set within one (``use_session``), else the agent's ---

    @property
    def _approval_policy(self) -> ApprovalPolicy:
        value = self._session_mode("mode")
        return cast("ApprovalPolicy", value) if value is not None else self._own_approval_policy

    @_approval_policy.setter
    def _approval_policy(self, value: ApprovalPolicy) -> None:
        if not self._set_session_mode("mode", value):
            self._own_approval_policy = value

    @property
    def _current_effort(self) -> ReasoningEffort | None:
        value = self._session_mode("thought_level")
        return value if value is not None else self._own_effort

    @_current_effort.setter
    def _current_effort(self, value: ReasoningEffort) -> None:
        if not self._set_session_mode("thought_level", value):
            self._own_effort = value

    @property
    def _current_sandbox(self) -> SandboxMode | None:
        value = self._session_mode("sandbox")
        return cast("SandboxMode", value) if value is not None else self._own_sandbox

    @_current_sandbox.setter
    def _current_sandbox(self, value: SandboxMode) -> None:
        if not self._set_session_mode("sandbox", value):
            self._own_sandbox = value

    @property
    def _current_personality(self) -> Personality | None:
        value = self._session_mode("personality")
        return cast("Personality", value) if value is not None else self._own_personality

    @_current_personality.setter
    def _current_personality(self, value: Personality) -> None:
        if not self._set_session_mode("personality", value):
            self._own_personality = value

    @property
    def _collaboration_mode(self) -> ModeKind:
        value = self._session_mode("collaboration_mode")
        return cast("ModeKind", value) if value is not None else self._own_collaboration_mode

    @_collaboration_mode.setter
    def _collaboration_mode(self, value: ModeKind) -> None:
        if not self._set_session_mode("collaboration_mode", value):
            self._own_collaboration_mode = value

    @property
    def _current_model(self) -> str | None:
        return self._session_model() or self._own_model

    @_current_model.setter
    def _current_model(self, value: str) -> None:
        if not self._set_session_model(value):
            self._own_model = value

    # --- Threads -----------------------------------------------------------------------

    @property
    def _route(self) -> str:
        """Bridge route of the session acting (its ID; the default session's plain URL)."""
        session = self._explicit_session
        return session.session_id if session is not None else DEFAULT_ROUTE

    def _thread_mcp_servers(self) -> dict[str, McpServerConfig]:
        """MCP servers of a thread of the session acting: ours, the bridge on its route.

        All of them: a thread's ``mcp_servers`` replaces the ones given to the client.
        """
        configured = dict(mcp_config_to_codex(c) for c in self._external_mcp_servers)
        if self._approval_policy == "never":
            # Else Codex rejects what it can't ask for: every tool not annotated read-only
            for server in configured.values():
                server.default_tools_approval_mode = "approve"
        servers = dict(self._extra_mcp_servers) | configured
        if self._tool_bridge._actual_port is not None:
            servers[self._tool_bridge.resolved_server_name] = self._bridge_server(self._route)
        return servers

    def _bridge_server(self, route: str) -> HttpMcpServer:
        """The bridge as Codex MCP server, on ``route``.

        Its tools run without Codex asking: they are agentpool's, configured for this
        agent. Codex would ask for every tool not annotated read-only, and under approval
        policy ``never`` reject them instead.
        """
        from codexed.models import HttpMcpServer as CodexHttpMcpServer

        url = self._tool_bridge.url_for(route)
        return CodexHttpMcpServer(
            url=url,
            http_headers=self._tool_bridge.headers,
            default_tools_approval_mode="approve",
        )

    def _open_thread(self, session: Session, mcp_servers: Mapping[str, McpServerConfig]) -> None:
        """Make ``session`` (a started or resumed thread) the thread of the session acting."""
        bridge = self._tool_bridge.resolved_server_name
        tools = self._tool_bridge.route(self._route).last_tool_signature
        self._thread_tools[session.thread_id] = (tools or ()) if bridge in mcp_servers else ()
        self._mcp_unasked[session.thread_id] = any(
            server.default_tools_approval_mode == "approve"
            for name, server in mcp_servers.items()
            if name != bridge
        )
        self._sdk_session_id = session.thread_id
        self._sessions[session.thread_id] = session
        self._thread_routes[session.thread_id] = self._route
        # Codex may go on by itself at once (a resumed thread with a goal)
        owner = self._thread_owners.get(session.thread_id)
        if owner is None or owner.session is not self._explicit_session:  # Else reopened
            self._thread_owners[session.thread_id] = ThreadOwner(
                session=self._explicit_session, environment=current_session_environment()
            )
        self._release_notices(session.thread_id)

    async def _prepare_session_bridge(self) -> bool:
        """Expose the acting session's tools on its bridge route (starting the bridge if needed).

        Returns whether the acting session contributes any enabled session tools.
        """
        env = current_session_environment()
        has_tools = await self._tool_bridge.has_session_tools(env)
        if has_tools:
            await self._tool_bridge.ensure_started()
        if self._tool_bridge.is_running:
            await self._tool_bridge.set_route_environment(self._route, env)
        return has_tools

    async def _resume_thread(self, thread_id: str) -> Session:
        """Resume ``thread_id`` for the session acting (its MCP servers on its route)."""
        if self._client is None:
            raise AgentNotInitializedError
        servers = self._thread_mcp_servers()
        session = await self._client.thread_resume(
            thread_id,
            mcp_servers=servers,
            **options_taken_by(self._client.thread_resume, self._thread_options),
        )
        self._open_thread(session, servers)
        return session

    async def _apply_mcp_approvals(self, thread_id: str) -> None:
        """Make the thread's MCP servers follow an approval policy changed since it opened.

        Whether Codex asks for their tools is part of the thread's config, not of a turn, and
        an open thread keeps its config: close and resume it.

        Raises:
            UnsupportedOperationError: The thread can't be resumed, and would go on running
                tools without asking
        """
        unasked = self._mcp_unasked.get(thread_id, False)
        if self._client is None or unasked == (self._approval_policy == "never"):
            return
        if not any(config.enabled for config in self._external_mcp_servers):
            return
        session = self._sessions[thread_id]
        if session.response.thread.ephemeral:
            if unasked:
                reason = "an ephemeral thread keeps running its MCP tools unasked: start a new one"
                raise UnsupportedOperationError(self.name, "tighten the approval policy", reason)
            return  # Codex rejects them, as it did before
        await session.unsubscribe()
        self._mcp_status.pop(thread_id, None)  # They start anew
        await self._resume_thread(thread_id)

    async def _thread_context(self, thread_id: str | None) -> AgentContext[Any] | None:
        """Context of the turn ``thread_id`` works for: a subagent asks in its parent's."""
        if thread_id is None:
            return self._run_context(None)
        while (root := self._subagents.root(thread_id)) not in self._thread_routes:
            if self._client is None:
                break  # Never connected: the default session's thread isn't known either
            # A subagent whose start the turn's stream hasn't got to yet: ask Codex
            parent = (await self._client.thread_read(root)).thread.parent_thread_id
            if parent is None:
                return None  # Nobody's we know: not for any running turn to decide
            thread_id = parent
        await self._thread_events_handled()
        # A turn Codex just started itself gets its context as soon as it is followed
        while (ctx := self._run_context(root)) is None:
            if (own_turn := self._own_turns.get(root)) is None:
                return None
            if self._own_turns.run(own_turn).done():
                return None  # It failed before it could ask
            await asyncio.sleep(CONTEXT_POLL_SECONDS)
        return ctx

    def _run_context(self, thread_id: str | None) -> AgentContext[Any] | None:
        """Context of the turn running on ``thread_id`` (of a session).

        Without a thread (skill approvals don't name one), the only turn running, if
        just one is.
        """
        if thread_id is not None:
            route = self._thread_routes.get(thread_id, DEFAULT_ROUTE)
            return self._tool_bridge.context(route)
        running = [
            ctx
            for route in set(self._thread_routes.values())
            if (ctx := self._tool_bridge.context(route)) is not None
        ]
        return running[0] if len(running) == 1 else None

    @classmethod
    def from_config(
        cls,
        config: CodexAgentConfig,
        *,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        input_provider: InputProvider | None = None,
        agent_pool: AgentPool[Any] | None = None,
        deps_type: type[TDeps] | None = None,
    ) -> Self:
        """Create agent from configuration.

        All config values are extracted here and passed to the constructor.
        """
        from agentpool.utils.result_utils import to_type

        # Resolve output type from config
        responses = agent_pool.manifest.responses if agent_pool is not None else None
        resolved_output_type = to_type(config.output_type or str, responses)
        # Merge config-level handlers with provided handlers
        config_handlers = config.get_event_handlers()
        merged_handlers: list[AnyEventHandlerType] = [*config_handlers, *(event_handlers or [])]
        # Extract toolsets from config
        return cls(
            # Identity
            name=config.name,
            deps_type=deps_type,
            description=config.description,
            display_name=config.display_name,
            # Codex settings
            model=config.model,
            env=config.get_execution_environment(),
            reasoning_effort=config.reasoning_effort,
            base_instructions=config.base_instructions,
            developer_instructions=config.developer_instructions,
            approval_policy=config.approval_policy,
            sandbox=config.sandbox,
            personality=config.personality,
            collaboration_mode=config.collaboration_mode,
            reasoning_summary=config.reasoning_summary,
            thread_options=config.thread_options,
            executable=config.executable,
            env_vars=config.env_vars,
            # MCP and toolsets
            mcp_servers=config.get_mcp_servers(),
            toolsets=config.get_tool_providers(),
            # Runtime
            event_handlers=merged_handlers or None,
            input_provider=input_provider,
            agent_pool=agent_pool,
            output_type=resolved_output_type,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            hooks=config.hooks.get_agent_hooks(),
            event_configs=list(config.triggers),
        )

    async def _setup_toolsets(self) -> None:
        """Setup toolsets and start the tool bridge."""
        if not self._toolsets:
            return
        await self._enter_toolsets(self._toolsets)
        # Add toolset providers to tool manager
        for provider in self._toolsets:
            self.tools.add_provider(provider)
        # Start bridge to expose tools via MCP
        await self._tool_bridge.start()
        # Add bridge's MCP server config to extra servers
        if self._tool_bridge._actual_port is None:
            raise RuntimeError("Bridge not started - call start() first")
        bridge_config = (self._tool_bridge.resolved_server_name, self._bridge_server(DEFAULT_ROUTE))
        self._extra_mcp_servers.append(bridge_config)

    async def __aenter__(self) -> Self:
        """Start Codex client and create or resume thread."""
        await super().__aenter__()
        try:
            await self._connect_backend()
        except BaseException as exc:  # Stop what was started: client, bridge
            await self.__aexit__(type(exc), exc, exc.__traceback__)
            raise
        return self

    async def _connect_backend(self) -> None:
        from codexed import CodexClient

        await self._setup_toolsets()
        # Collect MCP servers: extra (bridge) + configured servers
        # Build dict mapping server name -> McpServerConfig (Codex type)
        mcp_servers_dict = dict(self._extra_mcp_servers) | dict(
            mcp_config_to_codex(c) for c in self._external_mcp_servers
        )
        # Create and connect client with MCP servers and elicitation callback
        self._client = CodexClient(
            codex_command=self._executable,
            env_vars=self._env_vars or None,
            mcp_servers=mcp_servers_dict,
            on_user_input=self._on_user_input,
            on_mcp_elicitation=self._on_mcp_elicitation,
            on_approval=self._on_approval,
        )
        self._client.add_event_listener(self._on_codex_event)
        self._thread_events_task = asyncio.create_task(
            self._handle_thread_events(), name=f"codex-thread-events-{self.name}"
        )
        await self._client.__aenter__()
        cwd = str(self.env.cwd or Path.cwd())
        # Resume existing session or start new thread
        if self._sdk_session_id:
            # Resume the specified thread
            session = await self._resume_thread(self._sdk_session_id)
            thread = session.response.thread
            self.log.info("Codex thread resumed", sdk_session_id=thread.id, cwd=cwd)
            # Restore conversation history from resumed thread
            chat_messages = turns_to_chat_messages(thread.turns, thread.id)
            self.conversation.chat_messages.clear()
            self.conversation.chat_messages.extend(chat_messages)
            self.log.info("Restored conversation history", turn_count=len(thread.turns))
        else:
            await self._start_thread()
        await self._load_commands()

    # --- Commands ----------------------------------------------------------------------

    def is_backend_command(self, name: str) -> bool:
        """Codex's reviewer and skills run as turns (see ``slash_commands``)."""
        return name in self._commands

    async def _load_commands(self) -> None:
        """Offer Codex's reviewer and the skills it finds, instead of those offered before."""
        from codexed.exceptions import CodexRequestError

        if self._client is None:
            return
        try:
            cwds = [str(self.env.cwd or Path.cwd())]
            skills = await self._client.skills.list_skills(cwds=cwds)
        except CodexRequestError as e:
            self.log.warning("Codex skills unavailable", error=str(e))
            skills = []
        found: list[CodexCommand] = [
            *REVIEW_COMMANDS,
            *(SkillCommand.of(skill) for skill in skills if skill.enabled),
        ]
        commands: dict[str, CodexCommand] = {}
        for command in found:  # agentpool's own commands and the reviewer keep their names
            taken = self._command_store.get_command(command.name) is not None
            if command.name not in commands and (command.name in self._commands or not taken):
                commands[command.name] = command
        for name in self._commands.keys() - commands.keys():
            self._command_store.unregister_command(name)
        for name, command in commands.items():
            if self._commands.get(name) != command:
                self._command_store.register_command(create_command(command), replace=True)
        self._commands = commands

    # --- Turns -------------------------------------------------------------------------

    def _turn_mode(self, session: Session) -> CollaborationMode | None:
        """The collaboration mode to start a turn with (None: the thread has it already)."""
        mode = self._collaboration_mode
        if mode == "default" and self._thread_mode(session) == "default":
            return None  # Never planned: Codex's own config decides model and effort
        effort = self._current_effort or session.response.reasoning_effort
        settings = Settings(model=self.model_name, reasoning_effort=effort)
        return CollaborationMode(mode=mode, settings=settings)

    def _thread_mode(self, session: Session) -> ModeKind:
        """The collaboration mode the thread is in."""
        if (mode := self._thread_modes.get(session.thread_id)) is not None:
            return mode
        resumed = session.response.collaboration_mode
        return resumed.mode if resumed is not None else "default"

    async def _start_thread(self) -> None:
        """Start a new Codex thread for the session acting."""
        if self._client is None:
            raise AgentNotInitializedError
        cwd = str(self.env.cwd or Path.cwd())
        # The session's instructions (working directory, the client's) with the agent's own;
        # later changes go into the prompt of the next turn (see _stream_events)
        instructions = current_instructions()
        developer = "\n\n".join(p for p in (self._developer_instructions, instructions) if p)
        servers = self._thread_mcp_servers()
        session = await self._client.thread_start(
            cwd=cwd,
            model=self._current_model,
            base_instructions=self._base_instructions,
            developer_instructions=developer or None,
            sandbox=self._current_sandbox,
            approval_policy=self._approval_policy,
            personality=self._current_personality,
            mcp_servers=servers,
            **self._thread_options,
        )
        self._open_thread(session, servers)
        self._thread_instructions[session.thread_id] = instructions
        self.log.info("Codex thread started", sdk_session_id=session.thread_id, cwd=cwd)

    async def _ensure_thread(self) -> str:
        """Open the thread of the session acting, as its next turn needs it.

        Returns:
            Its ID
        """
        await self._prepare_session_bridge()
        session_tools = self._tool_bridge.route(self._route).last_tool_signature or ()
        # The session's thread: new, or resumed in this client (e.g. after a restart)
        if self._sdk_session_id is None:
            await self._start_thread()
        elif self._sdk_session_id not in self._sessions:
            await self._resume_thread(self._sdk_session_id)
        elif session_tools != self._thread_tools.get(self._sdk_session_id, ()):
            # Codex lists a server's tools when it connects, and ignores that they changed
            existing = self._sessions[self._sdk_session_id]
            if existing.response.thread.ephemeral:
                self.log.warning("An ephemeral thread keeps the tools it started with")
                await self._apply_mcp_approvals(self._sdk_session_id)
            else:
                # Forgotten first: if resuming fails, the next turn tries it again
                del self._sessions[self._sdk_session_id]
                self._mcp_status.pop(self._sdk_session_id, None)  # They start anew
                await existing.unsubscribe()
                await self._resume_thread(self._sdk_session_id)
        else:
            await self._apply_mcp_approvals(self._sdk_session_id)
        thread_id = self._sdk_session_id
        assert thread_id is not None
        return thread_id

    async def start_new_session(self) -> None:
        """Start a fresh Codex thread instead of continuing the current one."""
        await super().start_new_session()
        if self._client is None:
            self._sdk_session_id = None
        else:
            await self._start_thread()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Clean up Codex client."""
        await self._exit_toolsets()  # Stop scheduled jobs before the backend goes away
        await self._cleanup()
        await super().__aexit__(exc_type, exc_val, exc_tb)

    async def _on_approval(self, data: ApprovalParams) -> ApprovalResponse:
        """Ask the user to approve a command, file change or permissions for Codex."""
        self.log.debug("Permission request")
        thread_id = None if isinstance(data, SkillRequestApprovalParams) else data.thread_id
        ctx = await self._thread_context(thread_id)
        if ctx is None:
            raise RuntimeError("Permission callback invoked outside of an active run")
        # What the user decides on, named so a decision for the session covers its kind
        tool_name: str
        tool_input: dict[str, Any]
        match data:
            case CommandExecutionRequestApprovalParams(command=command, cwd=cwd, reason=reason):
                tool_name = "command_execution"
                tool_input = {"command": command, "cwd": cwd, "reason": reason}
                if (network := data.network_approval_context) is not None:
                    tool_input["network"] = f"{network.protocol}://{network.host}"
            case FileChangeRequestApprovalParams(grant_root=root, reason=reason):
                tool_name = "file_change"
                tool_input = {"grant_root": root, "reason": reason}
            case PermissionsRequestApprovalParams(permissions=permissions, reason=reason):
                tool_name = "request_permissions"
                requested = permissions.model_dump(exclude_none=True)
                tool_input = {"permissions": requested, "cwd": data.cwd, "reason": reason}
            case SkillRequestApprovalParams(skill_name=skill):
                tool_name = f"skill:{skill}"
                tool_input = {"skill": skill}
            case _ as unreachable:
                assert_never(unreachable)
        call_ctx = replace(
            ctx, tool_name=tool_name, tool_call_id=data.item_id, tool_input=tool_input
        )
        if isinstance(data, CommandExecutionRequestApprovalParams):
            return await self._approve_command(call_ctx, data)
        decision = await call_ctx.decide_tool()
        if isinstance(decision, Deny) and decision.stop:
            call_ctx.stop_turn()
        return approval_response(data, decision)

    async def _approve_command(
        self, ctx: AgentContext[Any], data: CommandExecutionRequestApprovalParams
    ) -> CommandExecutionRequestApprovalResponse:
        """Ask the user to approve a command or a host, offering the rules Codex proposes."""
        session = ctx.session
        if (
            session is not None
            and session.overrides.tool_decisions.get(ctx.tool_name or "") != "deny"
            and is_allowed(data, session.overrides.command_prefixes)
        ):
            return CommandExecutionRequestApprovalResponse(decision="accept")
        rules = proposed_rules(data)
        decision = await replace(ctx, rules=tuple(rules)).decide_tool()
        match decision:
            case Approve(rule=PermissionRule() as rule):
                prefix = command_prefix(data)
                if rule.lifetime == "session" and prefix is not None and session is not None:
                    session.overrides.command_prefixes.append(prefix)
                    await self._save_session_overrides(session)  # Kept across a restart
                return CommandExecutionRequestApprovalResponse(decision=rules[rule])
            case Deny(stop=True):
                ctx.stop_turn()
            case _:
                pass
        return CommandExecutionRequestApprovalResponse(decision=elicitation_action(decision))

    async def _on_mcp_elicitation(
        self, data: McpServerElicitationRequestParams
    ) -> McpServerElicitationResponse:
        """Ask the user for what an MCP server of Codex requests."""
        from mcp.types import ErrorData

        ctx = await self._thread_context(data.thread_id)
        if ctx is None:
            raise RuntimeError("MCP elicitation callback invoked outside of an active run")
        if (call := mcp_tool_approval(data)) is not None:  # No form: a tool to approve
            # Codex keeps it with the server's configuration: not for servers we give it
            keeps = call.can_allow_always and data.server_name not in self._thread_mcp_servers()
            for_good = PermissionRule(
                subject=f"every `{call.tool_name}` call",
                lifetime="always",
                where="(in Codex's configuration)",
            )
            call_ctx = replace(
                ctx,
                tool_name=call.tool_name,
                tool_input=call.tool_input,
                rules=(for_good,) if keeps else (),
            )
            decision = await call_ctx.decide_tool(call.description)
            if isinstance(decision, Deny) and decision.stop:
                call_ctx.stop_turn()
            persist = isinstance(decision, Approve) and decision.rule is not None
            return McpServerElicitationResponse(
                action=elicitation_action(decision), meta={"persist": "always"} if persist else None
            )
        provider = ctx.get_input_provider()
        mcp_request = data.to_mcp()
        with self.awaiting_user():
            result = await provider.get_elicitation(mcp_request)
        if isinstance(result, ErrorData):
            return McpServerElicitationResponse(action="cancel")
        return McpServerElicitationResponse(action=result.action, content=result.content)

    async def _on_user_input(
        self,
        params: ToolRequestUserInputParams,
    ) -> ToolRequestUserInputResponse:
        """Handle user input requests from Codex server.

        Converts Codex's ToolRequestUserInputParams to MCP ElicitRequestFormParams,
        delegates to the input provider's get_elicitation(), and converts back.

        Args:
            params: User input request with questions

        Returns:
            ToolRequestUserInputResponse with answers
        """
        from codexed.models import (
            ToolRequestUserInputAnswer as _Answer,
            ToolRequestUserInputResponse as _Response,
        )
        from mcp.types import ElicitRequestFormParams, ElicitResult, ErrorData

        if (run_context := await self._thread_context(params.thread_id)) is None:
            raise RuntimeError("User input callback invoked outside of an active run")

        input_provider = run_context.get_input_provider()
        answers: dict[str, _Answer] = {}
        for question in params.questions:
            # Build a JSON schema property for this question
            props = {question.id: question.to_schema_property()}
            schema = {"type": "object", "properties": props, "required": [question.id]}
            # Build display message from header + question
            message = (
                f"{question.header}: {question.question}" if question.header else question.question
            )
            mcp_params = ElicitRequestFormParams(message=message, requested_schema=schema)
            with self.awaiting_user():
                result = await input_provider.get_elicitation(
                    mcp_params, tool_call_id=params.item_id
                )

            match result:
                case ErrorData():
                    answers[question.id] = _Answer(answers=[])
                    continue
                case ElicitResult(action="accept", content=content) if content:
                    raw_value = content.get(question.id)
                    match raw_value:
                        case list():
                            answers[question.id] = _Answer(answers=raw_value)
                        case None:
                            answers[question.id] = _Answer(answers=[])
                        case str() | int() | float() | bool():
                            answers[question.id] = _Answer(answers=[str(raw_value)])
                        case _ as unknown_type:
                            assert_never(unknown_type)
                case ElicitResult():
                    # User declined or cancelled
                    answers[question.id] = _Answer(answers=[])
                case _ as unreachable:
                    assert_never(unreachable)

        return _Response(answers=answers)

    async def reconnect_mcp_server(self, name: str) -> None:
        """Reload Codex's MCP servers: Codex reloads them all, not one alone.

        Raises:
            KeyError: If Codex has no MCP server ``name``
            UnsupportedOperationError: If Codex isn't connected
        """
        if self._client is None:
            raise UnsupportedOperationError(
                self.name, "reload MCP servers", "Codex isn't connected"
            )
        if name not in (servers := await self.get_mcp_server_info()):
            msg = f"No MCP server {name!r} (known: {', '.join(sorted(servers)) or 'none'})"
            raise KeyError(msg)
        await self._client.mcp_server_refresh()

    async def set_mcp_server_enabled(self, name: str, enabled: bool) -> None:
        """Not supported: Codex's app-server can't switch one MCP server on or off."""
        operation = f"{'enable' if enabled else 'disable'} MCP server {name!r}"
        reason = "Codex's app-server only reloads all MCP servers"
        raise UnsupportedOperationError(self.name, operation, reason)

    async def get_mcp_server_info(self) -> dict[str, MCPServerStatus]:
        """Get MCP server status from connected Codex client.

        Queries live status including tools, resources, and auth when
        the client is connected. Falls back to config-based reporting.
        """
        from agentpool.common_types import MCPServerStatus

        result: dict[str, MCPServerStatus] = {}
        if self._client:
            try:
                response = await self._client.mcp_server_status_list()
            except Exception:  # noqa: BLE001
                pass
            else:
                for server in response.data:
                    result[server.name] = MCPServerStatus(
                        name=server.name,
                        status="connected" if server.tools else "disconnected",
                        server_name=server.name,
                    )
                return result
        # Fallback: report from config
        for name, _cfg in self._extra_mcp_servers:
            result[name] = MCPServerStatus(name=name, status="connected")
        return result

    async def _cleanup(self) -> None:
        """Clean up resources."""
        # Stop tool bridge if it was started
        if self._tool_bridge._mcp is not None:
            await self._tool_bridge.stop()
        self._extra_mcp_servers.clear()
        if (task := self._thread_events_task) is not None:
            self._thread_events_task = None
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        await self._own_turns.clear()
        self._thread_owners.clear()
        if self._client:
            try:
                await self._client.__aexit__(None, None, None)
            except Exception:
                self.log.exception("Error closing Codex client")
            self._client = None
        self._sdk_session_id = None
        self._models = None
        self._rate_limits_read_at = float("-inf")
        self._sessions.clear()
        self._thread_routes.clear()
        self._adapters.clear()
        self._subagents.clear()
        self._thread_events = asyncio.Queue()
        self._mcp_status.clear()
        self._mcp_unasked.clear()
        self._thread_tools.clear()
        self._held_notices.clear()
        self._thread_instructions.clear()
        self._thread_modes.clear()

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
    ) -> AsyncIterator[RichAgentStreamEvent[OutputDataT]]:
        """Stream events from Codex turn execution."""
        from agentpool.agents.events import PlanUpdateEvent, ToolCallStartEvent
        from agentpool.messaging.messages import TokenCost

        if not self._client:
            raise AgentNotInitializedError
        own_turn: OwnTurn | None = None
        if (runtime := active_runtime(self)) is not None:
            own_turn = runtime.take_backend_turn()
        # A turn that runs already leaves its thread as it is
        thread_id = await self._ensure_thread() if own_turn is None else own_turn.thread_id
        self._thread_owners[thread_id] = ThreadOwner(
            session=self._explicit_session,
            environment=current_session_environment(),
            input_provider=input_provider,
            deps=deps,
        )
        call = find_command(prompts, self._commands) if own_turn is None else None
        review = call.review_target() if call is not None else None
        sent = call.skill_prompts(prompts) if call is not None else prompts
        current = current_instructions()
        started = self._thread_instructions.get(thread_id, "")
        # Changed since the thread started (a review takes no prompt: the next turn gets it)
        if (
            review is None
            and own_turn is None
            and (update := instructions_update(started, current)) is not None
        ):
            prompts = [update, *prompts]
            sent = [update, *sent]
            self._thread_instructions[thread_id] = current

        input_items = list(user_content_to_codex(sent))
        if call is not None and (skill := call.skill_input()) is not None:
            input_items.append(skill)
        # Generate IDs if not provided
        run_id = str(uuid4())
        final_message_id = message_id or str(uuid4())
        final_session_id = session_id or self.session_id
        # Ensure session_id is set (should always be from base class)
        if final_session_id is None:
            raise ValueError("session_id must be set")
        yield RunStartedEvent(session_id=final_session_id, run_id=run_id)
        if own_turn is None and (late := await self._wait_for_mcp_servers(thread_id)):
            yield NoticeEvent(
                title=f"MCP servers still starting: {', '.join(late)}",
                severity="warning",
                description="This turn may have to do without their tools.",
            )
        # Persist SDK session ID to storage for cross-referencing
        if self.storage:
            await self.storage.update_sdk_session_id(final_session_id, thread_id)
        # Stream turn events with bridge context set
        # (one Codex started for a goal has no prompt)
        reconstructor = MessageReconstructor(
            initial_prompts=prompts or None, model_name=self.model_name
        )
        # Pass output type directly - adapter handles conversion to JSON schema
        # Resolve input provider: explicit parameter overrides agent default
        effective_input_provider = input_provider or self._input_provider
        run_context = self.get_context(data=deps, input_provider=effective_input_provider)
        session = self._sessions[thread_id]
        turn_mode = self._turn_mode(session) if review is None and own_turn is None else None
        # What the user said is shown with the turn; its prompt is in the history already
        prompt_shown = own_turn is None or own_turn.request is None
        raw_stream: AsyncIterator[CodexEvent]
        if runtime is not None and runtime.cancelled:
            raw_stream = empty_stream()  # Interrupted while the thread or its servers started
        elif own_turn is not None:
            client = self._client
            raw_stream = own_turn.stream(lambda: client.dispatch.closed_error)
        elif review is not None:
            raw_stream = session.review_stream(review)
        else:
            turn_stream = session.turn_stream(
                input_items,
                model=self._current_model,
                effort=self._current_effort,
                approval_policy=self._approval_policy,
                sandbox_policy=self._current_sandbox,
                output_schema=None if self._output_type in (str, None) else self._output_type,
                personality=self._current_personality,
                summary=self._reasoning_summary,
                collaboration_mode=turn_mode,
            )
            raw_stream = self._joined_by_own_turn(thread_id, turn_stream)
        adapter = CodexStreamedResponse(
            provider_name="codex",
            stream=raw_stream,
            # A review's items name another turn than the one running: interrupt what runs
            interrupt=session.turn_interrupt
            if review is None
            else partial(_interrupt_any, session),
            cwd=session.response.cwd,
            on_subagent=self._on_subagent,
            # A turn for a goal has no prompt, one spoken is told apart
            initial_user_seen=own_turn is not None
            and (own_turn.request is None or is_spoken(own_turn.request)),
        )
        self._adapters[thread_id] = adapter
        bridge_context = self._tool_bridge.set_run_context(
            run_context, prompt=prompts, route=self._route, track_tool_starts=True
        )
        try:
            async with (
                bridge_context as bridge_route,
                # Events of our tools (on the bridge), of subagents, and notices
                merge_queue_into_iterator(
                    self._with_subagents(adapter), self._event_queue
                ) as merged_events,
            ):
                async for native_event in merged_events:
                    if isinstance(native_event, ToolCallStartEvent):
                        bridge_route.note_tool_start(
                            native_event.tool_call_id,
                            native_event.tool_name,
                            native_event.raw_input,
                        )
                    if isinstance(native_event, UserMessageEvent) and not prompt_shown:
                        prompt_shown = True
                    elif isinstance(native_event, SteerInsertedEvent | UserMessageEvent):
                        reconstructor.add_user_prompt(native_event.text)
                    else:
                        reconstructor.observe(native_event)
                    yield native_event
                    if isinstance(native_event, PlanUpdateEvent) and self.agent_pool:
                        self.agent_pool.todos.replace_all(native_event.entries)

        except Exception as e:
            self.log.exception("Error during Codex turn", error=str(e))
            yield RunErrorEvent(message=str(e), run_id=run_id, agent_name=self.name)
            raise
        finally:
            adapter.finish_steers()
            if turn_mode is not None and adapter._current_turn_id is not None:
                self._thread_modes[thread_id] = turn_mode.mode  # The turn started with it
            self._adapters.pop(thread_id, None)  # The thread's turn is over
            if not self._adapters and not self._subagents.running:
                self._subagents.drop_early()

        # Emit completion event
        reconstructor.flush()
        final_text = reconstructor.text_content
        cost_info: TokenCost | None = None
        run_usage = RunUsage()

        if (usage := adapter.turn_usage) is not None:  # All of the turn's model requests
            run_usage = usage
            # What the API would bill (ChatGPT plans don't bill turns)
            cost_info = TokenCost.total(
                TokenCost.from_usage(request, self.model_name or "", "openai")
                for request in adapter.request_usages
            )
        # Parse structured output if output_type is not str
        final_content: OutputDataT
        if self._output_type not in (str, None) and adapter.turn_error is None:
            try:  # The last message: commentary before it is plain text
                parsed = anyenv.load_json(adapter.final_response or final_text)
                final_content = TypeAdapter(self._output_type).validate_python(parsed)
            except (anyenv.JsonLoadError, ValueError) as e:
                msg = "Failed to parse structured output, returning raw text"
                self.log.warning(msg, error=str(e), output_type=self._output_type)
                final_content = final_text  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
        else:
            final_content = final_text  # type: ignore[assignment]  # ty:ignore[invalid-assignment]

        turn_id = adapter._current_turn_id
        position = BackendPosition(thread_id, turn_id) if turn_id is not None else None
        complete_msg: ChatMessage[OutputDataT] = ChatMessage(
            content=final_content,
            role="assistant",
            message_id=final_message_id,
            session_id=final_session_id,
            parent_id=user_msg.message_id,  # The turn's prompt (like every agent's answer)
            cost_info=cost_info,
            usage=run_usage,
            model_name=self.model_name,
            messages=reconstructor.model_messages,
            finish_reason=to_finish_reason(s) if (s := adapter._turn_status) else None,
            metadata=position.metadata() if position is not None else {},
        )

        if adapter._turn_status == "failed" and (error := adapter.turn_error) is not None:
            yield self._turn_error_event(error, run_id)
        yield StreamCompleteEvent[OutputDataT](message=complete_msg)

    def _turn_error_event(self, error: TurnError, run_id: str) -> RunErrorEvent:
        """The failure of a turn; ``usageLimitExceeded`` names the exhausted limit."""
        from agentpool.agents.quota import QuotaStatus

        info = error.codex_error_info
        code = info if isinstance(info, str) else None
        quota_exceeded = None
        if info == "usageLimitExceeded":
            quota = self._quota if self._quota is not None else QuotaStatus()
            quota_exceeded = quota.exceeded(error.message)
        return RunErrorEvent(
            message=error.message,
            code=code,
            run_id=run_id,
            agent_name=self.name,
            quota_exceeded=quota_exceeded,
        )

    @property
    def model_name(self) -> str:
        """The selected model, else the one Codex chose for the session's thread."""
        if (model := self._current_model) is not None:
            return model
        thread_id = self._sdk_session_id
        session = self._sessions.get(thread_id) if thread_id is not None else None
        return session.response.model if session is not None else "unknown"

    def to_structured[NewOutputDataT](
        self,
        output_type: type[NewOutputDataT],
    ) -> CodexAgent[TDeps, NewOutputDataT]:
        """Configure agent for structured output.

        Codex supports structured output via output_schema parameter in turn_stream.
        This method sets the output type which will be converted to JSON schema
        and passed to Codex on each turn.

        Args:
            output_type: Pydantic model type for structured responses

        Returns:
            Self (mutates in place)
        """
        from agentpool.utils.result_utils import to_type

        self.log.debug("Setting result type", output_type=output_type)
        self._output_type = to_type(output_type)  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
        return self  # type: ignore[return-value]  # ty:ignore[invalid-explicit-return]

    async def set_model(self, model: str) -> None:
        """Set the model for this agent."""
        await self._set_mode(model, "model")

    async def set_approval_policy(self, policy: ApprovalPolicy) -> None:
        """Set the approval policy for tool execution.

        Args:
            policy: Approval policy - "never", "on-request", or "untrusted"
        """
        await self._set_mode(policy, "mode")

    async def steer(
        self,
        message: str,
        *,
        interrupt: bool = False,
        session_id: str | None = None,
        fallback_to_queue: bool = True,
    ) -> SteerHandle:
        """Steer an active Codex turn natively via ``turn/steer``.

        When a Codex turn is in progress, delivers ``message`` directly into the active
        turn with ``expected_turn_id``. With ``interrupt=True``, interrupts the current
        generation and queues ``message`` for immediate execution. Outside an active
        turn (or if ``turn/steer`` is rejected because the turn ended or is not
        steerable), falls back to the base injection behavior when ``fallback_to_queue``
        is True, or returns a resolved ``"not_inserted"`` handle.
        """
        from codexed.exceptions import CodexRequestError

        runtimes = self._runtimes_of(session_id)
        with activate(self, runtimes[0]) if runtimes else nullcontext():  # That session's
            thread_id = self._sdk_session_id
        if (
            self._client
            and thread_id
            and (adapter := self._adapters.get(thread_id))
            and (turn_id := adapter._current_turn_id)
        ):
            session = self._sessions[thread_id]
            if interrupt:
                self.queue_prompt(message, session_id=session_id)
                await adapter.request_interrupt()
                return SteerHandle.resolved("not_inserted")
            handle = adapter.register_steer(message)
            try:
                await session.turn_steer(message, expected_turn_id=turn_id)
            except CodexRequestError as exc:
                self.log.debug("Codex turn/steer rejected", turn_id=turn_id, error=str(exc))
                adapter.discard_steer(handle)
            return handle
        if not fallback_to_queue:
            return SteerHandle.resolved("not_inserted")
        return await super().steer(
            message,
            interrupt=interrupt,
            session_id=session_id,
            fallback_to_queue=fallback_to_queue,
        )

    async def compact(
        self,
        pipeline: CompactionPipeline | None = None,
        *,
        session: PoolSession | None = None,
    ) -> tuple[int, int]:
        """Compact the Codex thread of ``session`` (or the default one) natively.

        Raises:
            UnsupportedOperationError: Without a thread open in this client.
        """
        from agentpool.agents.exceptions import UnsupportedOperationError

        with self.use_session(session):
            thread_id = self._sdk_session_id
            history = self._history
        if (
            self._client is not None
            and thread_id is not None
            and (sdk_session := self._sessions.get(thread_id)) is not None
        ):
            before = len(history.get_history())
            await sdk_session.compact_start()
            return (before, before)
        reason = "only a session whose thread is open, once one is running"
        raise UnsupportedOperationError(self.name, "compact", reason)

    async def _fork_backend(
        self, source: PoolSession | None, target: PoolSession | None, at: ChatMessage[Any] | None
    ) -> None:
        """Fork the Codex thread of ``source`` for ``target``, up to the turn of answer ``at``.

        The forked thread reaches the bridge on the route of ``target``. The thread
        ``target`` had before (a rewind) stays as it was, closed.
        """
        from codexed.exceptions import CodexRequestError

        with self.use_session(source):
            thread_id = self._sdk_session_id
        turn_id: str | None = None
        if at is not None:
            if (position := BackendPosition.of(at)) is None:
                reason = "the message isn't the answer of a turn whose Codex turn is known"
                raise UnsupportedOperationError(self.name, "go on from this message", reason)
            thread_id, turn_id = position.session_id, position.position
        if self._client is None or thread_id is None:
            reason = "only a session that has a thread, once Codex is connected"
            raise UnsupportedOperationError(self.name, "fork this", reason)
        with self.use_session(target):
            replaced = self._sdk_session_id
            servers = self._thread_mcp_servers()
            try:
                forked = await self._client.thread_fork(
                    thread_id,
                    last_turn_id=turn_id,
                    exclude_turns=True,
                    mcp_servers=servers,
                    **options_taken_by(self._client.thread_fork, self._thread_options),
                )
            except CodexRequestError as e:  # E.g. the thread was deleted, or is ephemeral
                raise UnsupportedOperationError(self.name, "fork this", str(e)) from e
            self._thread_instructions[forked.thread_id] = self._thread_instructions.get(
                thread_id, ""
            )
            # Codex doesn't tell the mode the thread was in at that turn: have the next turn
            # tell its own, also when that is the default one
            self._thread_modes[forked.thread_id] = "plan"
            self._open_thread(forked, servers)
        if replaced is not None:
            await self._close_thread(replaced)

    async def _restart_backend(self, session: PoolSession | None) -> None:
        """Leave the thread of ``session``: its next turn starts a new one."""
        with self.use_session(session):
            replaced = self._sdk_session_id
            self._sdk_session_id = None
        if replaced is not None:
            await self._close_thread(replaced)

    async def _close_thread(self, thread_id: str) -> None:
        """Let go of a thread no session runs on any more (Codex keeps it)."""
        from codexed.exceptions import CodexRequestError

        route = self._thread_routes.pop(thread_id, None)
        if (
            route is not None
            and route not in self._thread_routes.values()
            and self._tool_bridge.context(route) is None
        ):
            self._tool_bridge.drop_route(route)
        self._thread_tools.pop(thread_id, None)
        self._thread_instructions.pop(thread_id, None)
        self._mcp_status.pop(thread_id, None)
        self._mcp_unasked.pop(thread_id, None)
        self._thread_modes.pop(thread_id, None)
        self._thread_owners.pop(thread_id, None)
        if (session := self._sessions.pop(thread_id, None)) is not None:
            try:
                await session.unsubscribe()
            except CodexRequestError as e:  # Codex closed it already
                self.log.debug("Closing a Codex thread failed", thread=thread_id, error=str(e))

    async def _interrupt(self) -> None:
        """Interrupt the session's Codex turn (``turn/interrupt``), also one not started yet."""
        self._mcp_progress.set()  # A turn still waiting for MCP servers checks for it
        thread_id = self._sdk_session_id  # Of the session being interrupted
        if self._client and thread_id and (adapter := self._adapters.get(thread_id)):
            try:
                await adapter.request_interrupt()
                self.log.info("Codex turn interrupted", sdk_session_id=thread_id)
            except Exception:
                self.log.exception("Failed to interrupt Codex turn")
        elif thread_id and (own_turn := self._own_turns.get(thread_id)):  # Not followed yet
            await self._interrupt_own_turn(own_turn)

    async def get_available_models(self) -> list[ModelInfo] | None:
        """Get available models from Codex server.

        Returns:
            List of ModelInfo for available models, or None if not connected
            or the request failed
        """
        if not self._client:
            self.log.warning("Cannot get models: client not connected")
            return None

        try:
            response = await self._client.model_list()
        except Exception:
            self.log.exception("Failed to fetch models from Codex")
            return None
        self._models = response.data
        return [to_model_info(i) for i in response.data]

    async def _load_models(self) -> None:
        """Make sure the app-server's models are known (once; needs the connection)."""
        if self._models is None and self._client is not None:
            await self.get_available_models()

    def _model_info(self) -> Model | None:
        """What the app-server told about the selected model (None: nothing yet)."""
        name = self.model_name
        models = self._models or []
        return next((model for model in models if name in (model.model, model.id)), None)

    async def _set_mode(self, mode_id: str | bool, category_id: str) -> None:
        await super()._set_mode(mode_id, category_id)
        await self._update_thread_settings()
        thread_id = self._sdk_session_id
        runtime = self._runtime
        if thread_id is None or thread_id not in self._sessions or runtime.running:
            return  # The next turn of ours sees to it
        owner = self._thread_owners.get(thread_id)
        # Outside a turn, maybe also outside the session's environment: reopening needs it
        environment = current_session_environment() or (owner.environment if owner else None)
        async with runtime.no_turn():
            try:
                with use_session_environment(environment):
                    await self._apply_mcp_approvals(thread_id)
            except UnsupportedOperationError as e:  # The next turn of ours says so
                self.log.warning("Codex's own turns keep the approval policy", error=str(e))

    async def _update_thread_settings(self) -> None:
        """Tell Codex the settings of the session acting, for the turns it starts itself.

        Ours bring theirs along.
        """
        from codexed.exceptions import CodexError
        from codexed.models.v2_protocol import ThreadSettingsUpdateParams

        thread_id = self._sdk_session_id
        if self._client is None or thread_id is None or thread_id not in self._sessions:
            return
        session = self._sessions[thread_id]
        sandbox = self._current_sandbox
        mode = self._turn_mode(session)
        params = ThreadSettingsUpdateParams(
            thread_id=thread_id,
            model=self._current_model,
            effort=self._current_effort,
            approval_policy=self._approval_policy,
            sandbox_policy=to_sandbox_policy(sandbox) if sandbox is not None else None,
            summary=self._reasoning_summary,
            collaboration_mode=mode,
        )
        try:
            await self._client.dispatch.send_request("thread/settings/update", params)
        except CodexError as e:
            self.log.warning("Codex didn't take the thread's settings", error=str(e))
        else:
            if mode is not None:
                self._thread_modes[thread_id] = mode.mode

    async def get_quota_status(self) -> QuotaStatus:
        """Get the ChatGPT plan's quota (no pools when signed in with an API key).

        Read from the app-server at most every ``QUOTA_TTL`` seconds; in between, its
        ``account/rateLimits/updated`` notifications keep the snapshot current.
        """
        from codexed.exceptions import CodexRequestError

        from agentpool.agents.codex_agent.quota import to_quota_status
        from agentpool.agents.quota import QuotaStatus

        if not self._client:
            return self._quota or QuotaStatus()
        stale = time.monotonic() - self._rate_limits_read_at >= QUOTA_TTL
        if self._quota is not None and not stale:
            return self._quota
        account = self._client.account
        try:
            await account.rate_limits_read()  # Fills account.rate_limits_by_limit_id
        except CodexRequestError as e:
            # E.g. "chatgpt authentication required" for API keys: no plan quota
            self.log.debug("Codex rate limits unavailable", error=str(e))
            status = QuotaStatus()
        else:
            status = to_quota_status(account.rate_limits_by_limit_id)
        self._rate_limits_read_at = time.monotonic()
        await self._set_quota(status)
        return status

    async def _on_codex_event(self, event: CodexEvent) -> None:
        """``account/rateLimits/updated``: the new quota snapshot.

        codexed has merged the sparse update into its buckets before listeners get it.
        """
        from codexed.models import (
            AccountRateLimitsUpdatedMessage,
            McpServerStartupStatusUpdatedNotification,
        )

        from agentpool.agents.codex_agent.quota import to_quota_status

        if isinstance(event, McpServerStartupStatusUpdatedNotification):
            self._note_mcp_startup(event.params)
        if not isinstance(event, AccountRateLimitsUpdatedMessage):
            # Not here: this is the client's read loop, which nothing may hold up
            self._thread_events.put_nowait(event)
        elif self._client is not None:
            await self._set_quota(to_quota_status(self._client.account.rate_limits_by_limit_id))

    def _note_mcp_startup(self, data: McpServerStatusUpdatedNotification) -> None:
        if data.thread_id is not None:
            self._mcp_status.setdefault(data.thread_id, {})[data.name] = data.status
            self._mcp_progress.set()

    async def _wait_for_mcp_servers(self, thread_id: str) -> list[str]:
        """Wait until the MCP servers we gave the thread are up (or failed).

        Codex starts them in the background and a turn begins without the tools of those
        not ready yet: a thread's first turn would miss them.

        Returns:
            The servers still starting after their ``init_timeout``
        """
        runtime = active_runtime(self)
        ours = {name for name, config in self._thread_mcp_servers().items() if config.enabled}
        status = self._mcp_status.setdefault(thread_id, {})
        if not ours <= status.keys():
            # Codex tells that it starts them around the time it answers the thread's start
            await self._mcp_progress_until(lambda: ours <= status.keys(), MCP_REPORT_TIMEOUT)
            if runtime is not None and runtime.cancelled:
                return []
            for name in ours - status.keys():  # It doesn't: never wait for them again
                status[name] = "cancelled"

        def starting() -> list[str]:
            return sorted(name for name in ours if status[name] == "starting")

        timeouts = [c.init_timeout for c in self._external_mcp_servers if c.enabled]
        timeout = max(timeouts, default=MCP_START_TIMEOUT)
        await self._mcp_progress_until(lambda: not starting(), timeout)
        return [] if runtime is not None and runtime.cancelled else starting()

    async def _mcp_progress_until(self, done: Callable[[], bool], timeout: float) -> None:
        """Wait for ``done``, at most ``timeout`` seconds or until the turn is interrupted."""
        runtime = active_runtime(self)
        with suppress(TimeoutError):
            async with asyncio.timeout(timeout):
                while not done() and not (runtime is not None and runtime.cancelled):
                    self._mcp_progress.clear()
                    await self._mcp_progress.wait()

    async def _handle_thread_events(self) -> None:
        """Handle what Codex reports outside our turns: its own turns, subagents, warnings."""
        while True:
            event = await self._thread_events.get()
            if isinstance(event, asyncio.Event):
                event.set()
                continue
            try:
                await self._handle_thread_event(event)
            except Exception:
                self.log.exception("Handling a Codex event failed")

    async def _handle_thread_event(self, event: CodexEvent | str) -> None:
        if isinstance(event, str):  # A subagent became known: what it did before that
            async for converted in self._subagents.convert(event):
                await self._deliver(converted, self._subagents.root(event))
            return
        if isinstance(event, SkillsChangedMessage):
            await self._load_commands()
            return
        thread_id = thread_of(event)
        if thread_id is None:
            if (notice := event_notice(event)) is None:
                return
            about = notice_thread(event)
            root = self._subagents.root(about) if about is not None else None
            if root is None or root in self._thread_routes:
                await self._deliver(notice, root)
            else:  # A thread just starting, or a subagent nobody named yet
                self._held_notices.setdefault(root, []).append(event)
        elif self._subagents.get(thread_id) is not None:
            async for converted in self._subagents.convert(thread_id, event):
                await self._deliver(converted, self._subagents.root(thread_id))
        elif thread_id in self._thread_routes:
            self._own_turns.handle(thread_id, event)
        elif self._adapters or self._subagents.running:
            self._subagents.hold(thread_id, event)

    # --- Turns Codex starts itself -------------------------------------------------------

    def _start_own_turn(self, turn: OwnTurn) -> asyncio.Task[None]:
        """Run ``turn`` as a turn of its thread's session (as no part of any running one)."""
        return asyncio.create_task(
            self._run_own_turn(turn), name=f"codex-own-turn-{turn.turn_id}", context=Context()
        )

    async def _run_own_turn(self, turn: OwnTurn) -> None:
        """Run a turn Codex started, passing its events on as :attr:`background_event`."""
        if (owner := self._thread_owners.get(turn.thread_id)) is None:
            return  # Closed meanwhile
        runtime = self.runtime(owner.session)
        request = turn.request
        text = user_text(request) if request is not None else ""
        record: RunRecord[Any] = RunRecord()
        started = completed = False

        async def emit(event: RichAgentStreamEvent[Any]) -> None:
            session_id = self.session_id if owner.session is None else owner.session.session_id
            background = BaseAgent.BackgroundEvent(
                agent_name=self.name, session_id=session_id, event=event, own_turn=True
            )
            await self.background_event.emit(background)

        async def end() -> None:
            """Every start gets its end, also if the turn failed or was cancelled."""
            message = ChatMessage[Any](content="", role="assistant", name=self.name)
            await emit(StreamCompleteEvent(message=message, turn=record.turn))

        try:
            with use_session_environment(owner.environment):
                stream = runtime.run_stream(
                    *([text] if text else []),
                    backend_turn=turn,
                    record=record,
                    user_message_id=request.id if request is not None else None,
                    input_provider=owner.input_provider,
                    deps=owner.deps,
                )
                async with closing(stream) as events:
                    async for event in events:
                        if isinstance(event, RunStartedEvent):
                            started, completed = True, False
                        await emit(event)
                        completed = completed or isinstance(event, StreamCompleteEvent)
        except Exception:
            self.log.exception("Running a turn Codex started failed", turn_id=turn.turn_id)
        finally:
            try:
                if self._own_turns.get(turn.thread_id) is turn:  # Not followed to its end
                    await self._interrupt_own_turn(turn)
            finally:
                if started and not completed:
                    await end()

    async def start_realtime(
        self,
        offer: str,
        *,
        input_provider: InputProvider | None = None,
        deps: Any = None,
        **kwargs: Any,
    ) -> RealtimeCall:
        """Start a voice call on the thread of the session acting (opened if needed).

        Raises:
            RealtimeError: Codex didn't take it (e.g. a usage limit, an invalid offer)
        """
        from agentpool.agents.codex_agent.realtime import CodexRealtimeCall

        runtime = self._runtime
        thread_id = self._sdk_session_id
        if thread_id is None or thread_id not in self._sessions or not runtime.running:
            async with runtime.no_turn():  # Else a turn may be opening it too
                thread_id = await self._ensure_thread()
        self._thread_owners[thread_id] = ThreadOwner(
            session=self._explicit_session,
            environment=current_session_environment(),
            input_provider=input_provider,
            deps=deps,
        )
        await self._update_thread_settings()
        return await CodexRealtimeCall.start(self._sessions[thread_id], offer)

    async def _interrupt_own_turn(self, turn: OwnTurn) -> None:
        from codexed.exceptions import CodexError

        if (session := self._sessions.get(turn.thread_id)) is None:
            return
        try:
            await session.turn_interrupt(turn.turn_id)
        except CodexError as e:  # It ended meanwhile, or the app-server is gone
            self.log.debug("Interrupting a turn Codex started failed", error=str(e))

    async def _joined_by_own_turn(
        self, thread_id: str, stream: AsyncIterator[CodexEvent]
    ) -> AsyncIterator[CodexEvent]:
        """A turn we start, with the beginning of the one it went into if Codex had started one."""
        first = True
        async with closing(stream) as events:
            async for event in events:
                if first:
                    first = False
                    await self._thread_events_handled()  # What Codex reported before it
                for early in self._own_turns.join(thread_id, event):
                    yield early
                yield event

    async def _thread_events_handled(self) -> None:
        """Wait until the events that came in outside our turns so far are handled."""
        if self._thread_events_task is not None:
            handled = asyncio.Event()
            self._thread_events.put_nowait(handled)
            await handled.wait()

    async def _deliver(self, event: RichAgentStreamEvent[Any], thread_id: str | None) -> None:
        """Emit ``event`` for the session of ``thread_id`` (None: the one whose turn runs)."""
        if thread_id is not None and thread_id not in self._thread_routes:
            self.log.debug("Codex event of a closed thread", thread_id=thread_id)
            return
        route = self._thread_routes[thread_id] if thread_id is not None else None
        runtimes = [self._default_runtime] if route == DEFAULT_ROUTE else self._runtimes_of(route)
        if not runtimes:  # Its session is done with, and waits for nothing
            self.log.debug("Codex event without a session", thread_id=thread_id)
            return
        with activate(self, runtimes[0]):
            await self.emit_event(event)

    def _on_subagent(self, item: SubagentItem, thread_id: str) -> None:
        """An item of ``thread_id`` names subagents: show what their threads do."""
        for subagent in self._subagents.add(item, thread_id):
            self._thread_events.put_nowait(subagent)
            self._release_notices(subagent)

    def _release_notices(self, thread_id: str) -> None:
        """Show the notices about a thread that is known now."""
        for event in self._held_notices.pop(thread_id, []):
            self._thread_events.put_nowait(event)

    async def _with_subagents(
        self, events: AsyncIterable[RichAgentStreamEvent[Any]]
    ) -> AsyncIterator[RichAgentStreamEvent[Any]]:
        """A turn's events; it ends once what came in meanwhile is handled.

        Else the turn could end without knowing of a subagent that still works for it.
        """
        async with closing(aiter(events)) as turn:
            async for event in turn:
                yield event
        await self._thread_events_handled()

    def _subagent_adapter(self, thread_id: str) -> CodexStreamedResponse:
        """The adapter for a turn of a subagent's thread (fed event by event)."""
        session = self._sessions.get(self._subagents.root(thread_id))  # Works in its folder
        return CodexStreamedResponse(
            provider_name="codex",
            stream=empty_stream(),
            cwd=session.response.cwd if session is not None else None,
            on_subagent=self._on_subagent,
        )

    async def _stop_task(self, task: RunningTask) -> None:
        """Interrupt the turn of a subagent's thread."""
        subagent = self._subagents.get(task.task_id)
        if self._client is None or subagent is None or subagent.turn_id is None:
            reason = "no subagent of Codex runs it"
            raise UnsupportedOperationError(self.name, f"stop task {task.task_id!r}", reason)
        await self._client.turn_interrupt(subagent.thread_id, subagent.turn_id)

    async def get_auth_status(self) -> AuthStatus:
        """Get the account the Codex app-server is using."""
        from agentpool.agents.auth import AuthStatus

        if not self._client:
            return AuthStatus(state="unknown")
        try:
            response = await self._client.account.read()
        except Exception:
            self.log.exception("Failed to read Codex account")
            return AuthStatus(state="unknown")
        return to_auth_status(response)

    @property
    def config_options(self) -> Sequence[ConfigOption[Self]]:
        """Approval policy, collaboration mode, reasoning effort, sandbox, personality, model."""
        from agentpool.agents.codex_agent.config_options import CONFIG_OPTIONS

        return CONFIG_OPTIONS

    async def list_sessions(
        self,
        *,
        cwd: str | None = None,
        limit: int | None = None,
    ) -> list[SessionData]:
        """List threads ("sessions") from Codex server."""
        if not self._client:
            return []
        try:
            response = await self._client.thread_list(limit=limit)
        except Exception:
            self.log.exception("Failed to list Codex threads")
            return []
        else:
            default_cwd = self.env.cwd or str(Path.cwd())  # For threads without one
            result = [
                to_session_data(i, agent_name=self.name, cwd=default_cwd) for i in response.data
            ]
            # Apply cwd filter (Codex doesn't support cwd filter in request)
            if cwd is not None:
                result = [s for s in result if s.cwd == cwd]
            return result

    async def has_backend_session(self, session_id: str) -> bool:
        """Whether the Codex server has a thread ``session_id`` (read, not resumed)."""
        from codexed.exceptions import CodexRequestError

        if not self._client:
            return False
        try:
            await self._client.thread_read(session_id)
        except CodexRequestError:  # No such thread (or not a thread ID)
            return False
        return True

    async def load_session(self, session_id: str) -> SessionData | None:
        """Load and resume a thread from Codex server.

        Resumes the specified thread on the Codex server, making it the active thread
        for this agent. The conversation history is managed by the Codex server.

        Args:
            session_id: A pool session ID (as ACP `session/load` passes it), whose thread
                is stored as its `sdk_session_id`, or the ID of a thread listed from the
                Codex server

        Returns:
            SessionData if thread was resumed successfully, None otherwise
        """
        if not self._client:
            self.log.error("Cannot load session: Codex client not initialized")
            return None
        storage = self.storage
        pool_session = await storage.load_session(session_id) if storage is not None else None
        # Codex knows only its own thread IDs, never the pool's
        thread_id = (
            pool_session.sdk_session_id
            if pool_session is not None and pool_session.sdk_session_id
            else session_id
        )
        try:
            session = await self._resume_thread(thread_id)
        except Exception:
            self.log.exception(
                "Failed to resume Codex thread", session_id=session_id, thread_id=thread_id
            )
            return None
        thread = session.response.thread
        self.log.info("Thread resumed from Codex server", sdk_session_id=thread.id)
        # Convert turns to ChatMessages and populate the session's history
        if thread.turns:
            chat_messages = turns_to_chat_messages(thread.turns, thread.id)
            self._history.chat_messages.clear()
            self._history.chat_messages.extend(chat_messages)
            self.log.info(
                "Restored conversation history",
                session_id=session_id,
                turn_count=len(thread.turns),
                message_count=len(chat_messages),
            )
        cwd = self.env.cwd or str(Path.cwd())
        return to_session_data(thread, agent_name=self.name, cwd=cwd)
