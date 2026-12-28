"""ClaudeCodeAgent - Native Claude Agent SDK integration."""

import asyncio
import contextlib
from contextlib import nullcontext
from contextvars import Context, ContextVar
from dataclasses import replace
from decimal import Decimal
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, assert_never, cast
import uuid

import anyio
from pydantic import TypeAdapter, ValidationError
from pydantic_ai import RunUsage, TextContent

from agentpool.agents.backend_position import BackendPosition
from agentpool.agents.backend_turns import TurnOwner, run_backend_turn
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.capabilities import AgentCapabilities
from agentpool.agents.claude_code_agent.cli_process import CliProcess
from agentpool.agents.claude_code_agent.converters import (
    MANAGED_SDK_OPTIONS,
    claude_sdk_options,
    convert_mcp_servers_to_sdk_format,
    decision_to_native,
    mcp_tool_filters,
    strip_mcp_prefix,
    to_auth_status,
    to_finish_reason,
    to_mcp_server_status,
    to_prompt_input,
    to_run_usage,
    to_turn_error,
)
from agentpool.agents.claude_code_agent.idle_compaction import IdleCompaction
from agentpool.agents.claude_code_agent.idle_watch import IdleWatcher, OwnTurn
from agentpool.agents.claude_code_agent.notices import RateLimitNotices
from agentpool.agents.claude_code_agent.permission_rules import EDIT_TOOLS, proposed_rules
from agentpool.agents.claude_code_agent.slash_commands import create_claude_code_command
from agentpool.agents.claude_code_agent.steering import RunSteering, run_messages
from agentpool.agents.events import RunErrorEvent, RunStartedEvent, StreamCompleteEvent
from agentpool.agents.events.reconstructor import MessageReconstructor
from agentpool.agents.exceptions import AgentNotInitializedError, UnsupportedOperationError
from agentpool.agents.runtime import activate
from agentpool.common_types import MCPServerStatus
from agentpool.log import get_logger
from agentpool.mcp_server.tool_bridge import DEFAULT_ROUTE
from agentpool.messaging import ChatMessage
from agentpool.messaging.messages import TokenCost
from agentpool.sessions.environment import (
    current_instructions,
    current_session_environment,
    instructions_update,
    use_session_environment,
)
from agentpool.sessions.models import SessionData
from agentpool.tools.decisions import Approve
from agentpool.utils.streams import merge_queue_into_iterator
from agentpool.utils.time_utils import get_now


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Generator, Mapping, Sequence
    from types import TracebackType

    from anthropic.types.beta import BetaUsage
    from clawd_code_sdk import (
        AgentDefinition,
        ClaudeSDKClient,
        McpServerConfig,
        PermissionMode,
        PermissionResult,
        ToolPermissionContext,
    )
    from clawd_code_sdk.models import (
        AskUserQuestionInput,
        ReasoningEffort,
        SDKControlElicitationRequest,
        StopReason,
        ToolInput,
    )
    from clawd_code_sdk.models.messages import RateLimitInfo, ResultMessage
    from clawd_code_sdk.models.permissions import PermissionUpdate
    from clawd_code_sdk.models.server_info import (
        ClaudeCodeCommandInfo,
        ClaudeCodeModelInfo,
        ClaudeCodeServerInfo,
    )
    from exxec import ExecutionEnvironment
    from mcp.types import ElicitResult
    from pydantic_ai import FinishReason, UserContent
    from slashed import BaseCommand

    from agentpool.agents.agent_tasks import RunningTask, TaskOutput
    from agentpool.agents.auth import AuthStatus
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.modes import ConfigOption
    from agentpool.agents.prompt_injection import SteerHandle
    from agentpool.agents.quota import QuotaStatus
    from agentpool.agents.runtime import SessionRuntime
    from agentpool.common_types import (
        AnyEventHandlerType,
        SimpleJsonType,
        StrPath,
        SystemPromptInput,
    )
    from agentpool.delegation import AgentPool
    from agentpool.hooks import AgentHooks
    from agentpool.llm.model_info import ModelInfo
    from agentpool.messaging import MessageHistory
    from agentpool.messaging.compaction import CompactionPipeline
    from agentpool.models.claude_code_agents import ClaudeCodeAgentConfig, SettingSource, ToolName
    from agentpool.resource_providers import ResourceProvider
    from agentpool.sessions import Session
    from agentpool.tools.decisions import PermissionRule
    from agentpool.ui.base import InputProvider
    from agentpool_config.events import EventConfig
    from agentpool_config.mcp_server import MCPServerConfig

logger = get_logger(__name__)

_IN_PLACE: ContextVar[bool] = ContextVar("claude_code_in_place", default=False)
"""Set while an unstored turn must run on the session itself instead of a fork."""

# Commands that do not work through the SDK, as Zed's adapter filters them
# (https://github.com/agentclientprotocol/claude-agent-acp/blob/main/src/slash-commands.ts)
UNSUPPORTED_COMMANDS = frozenset({
    # "cost",
    "keybindings-help",
    "login",
    "logout",
    "output-style:new",
    "release-notes",
    "todos",
})


_PLAN_TOOLS = frozenset({"EnterPlanMode", "ExitPlanMode"})
"""Tools that switch the CLI's mode once allowed."""

TITLE_CONTEXT_CHARS = 1000
"""How much text a title is generated from (the CLI reads no more either)."""
MAX_PROMPT_TITLE = 60
"""Longest prompt that is its own session's title when the CLI finds it too short."""

QUOTA_TTL = 300.0
"""Seconds a ``get_usage`` result serves ``get_quota_status`` (events update it)."""
"""Seconds a get_usage result is reused (rate limit events update it meanwhile)."""


class ClaudeCodeAgent[TDeps = None, TResult = str](BaseAgent[TDeps, TResult]):
    """Agent running the Claude Code CLI through clawd-code-sdk's ClaudeSDKClient.

    This provides native integration with Claude Code, enabling:
    - Bidirectional streaming for interactive conversations
    - Tool permission handling via can_use_tool callback
    - Full access to Claude Code's capabilities (file ops, terminals, etc.)
    - Steering user messages into a running turn (:meth:`steer`)

    The agent manages:
    - ClaudeSDKClient lifecycle (connects in the background on enter, disconnects on exit)
    - Event conversion from Claude SDK to agentpool events
    - Tool confirmation via input provider
    - agentpool toolsets, exposed to the CLI through an MCP bridge
    - The CLI's models, permission mode, effort and fast mode as config options
    """

    AGENT_TYPE: ClassVar = "claude"
    CAPABILITIES: ClassVar[AgentCapabilities] = AgentCapabilities(
        native_steer=True,
        structured_output=True,
        multimodal_input=True,
        live_model_discovery=True,
        native_compaction=True,  # /compact (it also compacts on its own)
        native_fork=True,  # The SDK copies the CLI's transcript, up to the message
        background_events=True,
        concurrent_sessions=True,  # A CLI process per session (see cli_process)
        session_instructions=True,  # The process's system prompt, changes with the next turn
        session_tools=True,  # Served per session on the tool bridge's route
        quota=True,  # get_usage, kept current by the rate limit events of the stream
    )
    TITLES_OWN_SESSIONS: ClassVar = True

    def __init__(  # noqa: PLR0915
        self,
        *,
        name: str | None = None,
        deps_type: type[TDeps] | None = None,
        description: str | None = None,
        display_name: str | None = None,
        allowed_tools: list[ToolName | str] | None = None,
        disallowed_tools: list[ToolName | str] | None = None,
        system_prompt: SystemPromptInput | Sequence[SystemPromptInput] | None = None,
        include_builtin_system_prompt: bool = True,
        model: str | None = "opus",
        max_turns: int | None = None,
        max_budget_usd: float | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        permission_mode: PermissionMode | None = None,
        mcp_servers: Sequence[MCPServerConfig] | None = None,
        env_vars: dict[str, str] | None = None,
        add_dir: list[str] | None = None,
        builtin_tools: list[ToolName | str] | None = None,
        fallback_model: str | None = None,
        setting_sources: list[SettingSource] | None = None,
        use_subscription: bool = False,
        prompt_suggestions: bool = False,
        max_processes: int = 8,
        enable_tool_search: bool | int | Literal["auto"] | None = None,
        idle_compaction: bool = True,
        sdk_options: Mapping[str, Any] | None = None,
        executable: str | None = None,
        env: ExecutionEnvironment | StrPath | None = None,
        input_provider: InputProvider | None = None,
        agent_pool: AgentPool[Any] | None = None,
        enable_logging: bool = True,
        event_configs: Sequence[EventConfig] | None = None,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        output_type: type[TResult] | None = None,
        builtin_subagents: dict[str, AgentDefinition] | None = None,
        commands: Sequence[BaseCommand] | None = None,
        hooks: AgentHooks | None = None,
        session_id: str | None = None,
        toolsets: list[ResourceProvider] | None = None,
    ) -> None:
        """Initialize ClaudeCodeAgent.

        Args:
            name: Agent name
            deps_type: Type of dependencies for the agent
            description: Agent description
            display_name: Display name for UI
            allowed_tools: List of allowed tool names
            disallowed_tools: List of disallowed tool names
            system_prompt: System prompt - string or list (appended to builtin by default)
            include_builtin_system_prompt: If True, the builtin system prompt is included.
            model: Model to use (e.g., "opus", "sonnet", "claude-opus-5-5")
            max_turns: Maximum conversation turns
            max_budget_usd: Maximum budget to consume in dollars
            reasoning_effort: Reasoning effort level (adaptive thinking depth)
            permission_mode: Permission mode ("default", "acceptEdits", "plan", "bypassPermissions")
            mcp_servers: External MCP servers to connect to (internal format, converted at runtime)
            env_vars: Environment variables for the agent process
            add_dir: Additional directories to allow tool access to
            builtin_tools: Available tools from built-in set. Special: "LSP" for code intelligence,
                           "Chrome" for browser control
            fallback_model: Fallback model when default is overloaded
            setting_sources: Setting sources to load ("user", "project", "local")
            use_subscription: Force Claude subscription usage instead of API key
            prompt_suggestions: Predict the next user prompt after each turn
            max_processes: Most CLI processes of sessions besides the default one kept
                running (one per session served); idle ones beyond it are closed, least
                recently used first
            enable_tool_search: Control MCP tool search (True/False/"auto"/threshold)
            idle_compaction: Compact an idle session shortly before its prompt cache expires
            sdk_options: SDK options passed through (``ClaudeAgentOptions`` fields agentpool
                doesn't set itself; values converted to the SDK's types)
            executable: Path to the ``claude`` binary (default: the SDK finds it)
            env: Execution environment
            input_provider: Provider for user input/confirmations
            agent_pool: Agent pool for multi-agent coordination
            enable_logging: Whether to enable logging
            event_configs: Event configuration
            event_handlers: Event handlers for streaming events
            output_type: Type for structured output (uses JSON schema)
            builtin_subagents: Subagent definitions for Claude Code's Agent tool
            commands: Slash commands
            hooks: Lifecycle hooks for intercepting agent behavior
            session_id: Session ID to resume on connect (avoids reconnect overhead)
            toolsets: Resource providers for tools to expose via MCP bridge
        """
        from agentpool.agents.claude_code_agent.hook_manager import ClaudeCodeHookManager
        from agentpool.agents.sys_prompts import SystemPrompts
        from agentpool.mcp_server.tool_bridge import ToolManagerBridge
        from agentpool.storage import StorageManager
        from agentpool_storage.claude_provider import ClaudeStorageProvider

        super().__init__(
            name=name or "claude_code",
            description=description,
            deps_type=deps_type,
            display_name=display_name,
            agent_pool=agent_pool,
            enable_logging=enable_logging,
            event_configs=event_configs,
            env=env,
            input_provider=input_provider,
            output_type=output_type or str,  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
            event_handlers=event_handlers,
            commands=commands,
            hooks=hooks,
        )
        # What the CLI stored itself, by its session IDs: only read. Our sessions are in
        # the pool's storage (``self.storage``), like every agent's.
        self._claude_history = StorageManager(providers=[ClaudeStorageProvider()])
        self._subagents = builtin_subagents
        self._allowed_tools = allowed_tools
        self._disallowed_tools = disallowed_tools
        self._include_builtin_system_prompt = include_builtin_system_prompt
        # Initialize SystemPrompts manager
        prompt_manager = agent_pool.prompt_manager if agent_pool else None
        self.sys_prompts = SystemPrompts(system_prompt, prompt_manager=prompt_manager)
        self._own_model = model
        self._max_turns = max_turns
        self._max_budget_usd = max_budget_usd
        self._own_effort: ReasoningEffort | None = reasoning_effort
        self._own_permission_mode: PermissionMode = permission_mode or "default"
        self._max_processes = max_processes
        self._external_mcp_servers = list(mcp_servers) if mcp_servers else []
        self._env_vars = env_vars
        self._add_dir = add_dir
        self._builtin_tools = builtin_tools
        self._fallback_model = fallback_model
        self._setting_sources = setting_sources
        self._use_subscription = use_subscription
        self._prompt_suggestions = prompt_suggestions
        self._enable_tool_search = enable_tool_search
        self._idle_compaction_enabled = idle_compaction
        self._sdk_options = claude_sdk_options(sdk_options or {})
        self._executable = executable
        self._toolsets = toolsets or []
        # CLI processes: one per session (see cli_process)
        self._processes: dict[str, CliProcess] = {}
        """The CLI process of each session, by its key (``""``: the default session's)."""
        self._closing_tasks: set[asyncio.Task[None]] = set()
        """Closing idle processes beyond the limit (started when one goes idle)."""
        self._quota_read_at = float("-inf")
        """Monotonic time of the last ``get_usage`` (the quota snapshot's poll)."""
        self._last_rate_limit: RateLimitInfo | None = None
        """The latest ``rate_limit_event``: its extra usage state survives a poll."""
        self._server_info: ClaudeCodeServerInfo | None = None
        """What the CLI reported at connect: models, commands, account, fast mode state."""
        self._own_fast_mode: bool | None = None
        """Fast mode as chosen (``None``: as the CLI's settings have it)."""
        self._context_windows: dict[str, int] = {}
        self._cli_command_names: set[str] = set()
        """Names of the CLI's commands in the command store."""
        """Context window per concrete model ID (``claude-opus-5-5``), as the CLI reported it."""
        """(monotonic time of the last get_usage, limits) cache."""
        self._sdk_session_id = session_id
        self._rate_limit_notices = RateLimitNotices()  # Across turns: once per state
        # ToolBridge state for exposing toolsets via MCP
        self._tool_bridge = ToolManagerBridge(node=self)
        self._mcp_servers: dict[str, McpServerConfig] = {}  # Claude SDK MCP server configs
        self._mcp_tool_filters = mcp_tool_filters(self._external_mcp_servers)
        self._hook_manager = ClaudeCodeHookManager(
            agent_name=self.name,
            agent_hooks=self.hooks,
            injections=lambda: self._turn_runtime().injections,
            set_mode=self._set_mode,
            env=self.env,
            mcp_filters=self._mcp_tool_filters,
        )

    # --- Settings: per session when set within one (``use_session``), else the agent's ---

    @property
    def _model(self) -> str | None:
        return self._session_model() or self._own_model

    @_model.setter
    def _model(self, value: str) -> None:
        if not self._set_session_model(value):
            self._own_model = value

    @property
    def _effort(self) -> ReasoningEffort | None:
        value = self._session_mode("thought_level")
        return cast("ReasoningEffort", value) if value is not None else self._own_effort

    @_effort.setter
    def _effort(self, value: ReasoningEffort) -> None:
        if not self._set_session_mode("thought_level", value):
            self._own_effort = value

    @property
    def _permission_mode(self) -> PermissionMode:
        value = self._session_mode("mode")
        return cast("PermissionMode", value) if value is not None else self._own_permission_mode

    @_permission_mode.setter
    def _permission_mode(self, value: PermissionMode) -> None:
        if not self._set_session_mode("mode", value):
            self._own_permission_mode = value

    @property
    def _fast_mode(self) -> bool | None:
        value = self._session_mode("fast")
        return value == "on" if value is not None else self._own_fast_mode

    @_fast_mode.setter
    def _fast_mode(self, value: bool) -> None:
        if not self._set_session_mode("fast", "on" if value else "off"):
            self._own_fast_mode = value

    # --- CLI processes: one per session ----------------------------------------------

    @property
    def _route(self) -> str:
        """Key of the session acting: its ID (its bridge route), ``""`` for the default."""
        session = self._explicit_session
        return session.session_id if session is not None else DEFAULT_ROUTE

    @property
    def _process(self) -> CliProcess | None:
        """The CLI process of the session acting, once it has one."""
        return self._processes.get(self._route)

    def _new_process(self) -> CliProcess:
        """A process record for the session acting (not connected yet)."""
        compaction = (
            IdleCompaction(
                compact=self._compact_idle,
                is_busy=self._is_cli_busy,
                settings=self._cli_settings,
                env={**os.environ, **(self._env_vars or {})},
            )
            if self._idle_compaction_enabled
            else None
        )
        process = CliProcess(self._route, idle_watch=IdleWatcher(self), idle_compaction=compaction)
        self._processes[process.key] = process
        return process

    def _proc(self) -> CliProcess:
        """The CLI process of the session acting, created (unconnected) if it has none."""
        return self._process or self._new_process()

    @property
    def _client(self) -> ClaudeSDKClient | None:
        """The SDK client of the session acting's CLI process."""
        process = self._process
        return process.client if process is not None else None

    @_client.setter
    def _client(self, client: ClaudeSDKClient | None) -> None:
        self._proc().client = client

    @property
    def _connection_task(self) -> asyncio.Task[None] | None:
        process = self._process
        return process.connection_task if process is not None else None

    @_connection_task.setter
    def _connection_task(self, task: asyncio.Task[None] | None) -> None:
        self._proc().connection_task = task

    @property
    def _idle_watch(self) -> IdleWatcher:
        """Reads what the CLI sends between runs (see idle_watch)."""
        return self._proc().idle_watch

    @property
    def _idle_compaction(self) -> IdleCompaction | None:
        process = self._process
        return process.idle_compaction if process is not None else None

    @property
    def _steering(self) -> RunSteering | None:
        """Messages steered into the running turn (None outside of runs)."""
        process = self._process
        return process.steering if process is not None else None

    @_steering.setter
    def _steering(self, steering: RunSteering | None) -> None:
        self._proc().steering = steering

    @property
    def _open_user_inputs(self) -> int:
        """Permission requests and questions waiting for the user."""
        process = self._process
        return process.open_user_inputs if process is not None else 0

    @_open_user_inputs.setter
    def _open_user_inputs(self, count: int) -> None:
        self._proc().open_user_inputs = count

    @property
    def _pre_plan_mode(self) -> PermissionMode:
        """The mode that approving a plan (ExitPlanMode) returns to."""
        process = self._process
        mode = process.pre_plan_mode if process is not None else None
        return mode if mode is not None else "default"

    @_pre_plan_mode.setter
    def _pre_plan_mode(self, mode: PermissionMode) -> None:
        self._proc().pre_plan_mode = mode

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

    async def _open_process(self) -> CliProcess:
        """Start the CLI process of the session acting (resuming its Claude session).

        Connected in the background from within the session's context, which the SDK's
        callbacks and the idle watcher inherit. Then idle processes beyond the limit close.
        """
        await self._prepare_session_bridge()
        process = self._proc()
        process.last_used = time.monotonic()
        formatted_prompt = await self.sys_prompts.format_system_prompt(self)
        # The session's instructions (working directory, the client's) go into the system
        # prompt; later changes into the prompt of the next turn (see _stream_turn)
        process.instructions = current_instructions()
        system_prompt = "\n\n".join(p for p in (formatted_prompt, process.instructions) if p)
        process.has_bridge = self._tool_bridge.is_running
        process.client = self._get_client(system_prompt=system_prompt)
        process.connection_task = asyncio.create_task(self._do_connect())
        self._schedule_closing(keep=process)
        return process

    def _schedule_closing(self, *, keep: CliProcess) -> None:
        """Close idle processes beyond the limit, in a task of its own.

        Not in the caller's (a turn's): a process's SDK client belongs to the task that
        connected it, and disconnecting it elsewhere can cancel the disconnecting task.
        """
        task = asyncio.create_task(self._close_idle_processes(keep=keep))
        self._closing_tasks.add(task)
        task.add_done_callback(self._closing_tasks.discard)

    async def _close_process(self, process: CliProcess) -> None:
        """Disconnect ``process`` (its session resumes its Claude session on its next turn)."""
        if process.idle_compaction is not None:
            await process.idle_compaction.close()
        for task in (process.title_task, process.connection_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        process.title_task = process.connection_task = None
        await process.idle_watch.cancel_own_turn()
        await process.idle_watch.stop()
        if (client := process.client) is not None:
            process.client = None
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001
                self.log.warning("Error disconnecting Claude Code client", key=process.key)
        if self._processes.get(process.key) is process:  # Not one opened meanwhile
            del self._processes[process.key]
            if self._tool_bridge.context(process.key) is None:  # Not reconnecting in a turn
                self._tool_bridge.drop_route(process.key)

    async def _close_idle_processes(self, *, keep: CliProcess) -> None:
        """Close idle processes of explicit sessions beyond ``max_processes``, oldest first.

        The default session's process doesn't count, and ``keep`` (just opened) stays.
        """
        explicit = [p for p in self._processes.values() if p.key != DEFAULT_ROUTE]
        idle = sorted((p for p in explicit if p.idle and p is not keep), key=lambda p: p.last_used)
        for process in idle[: max(0, len(explicit) - self._max_processes)]:
            self.log.info("Closing an idle CLI process", session_id=process.key)
            await self._close_process(process)

    @classmethod
    def from_config(
        cls,
        config: ClaudeCodeAgentConfig,
        *,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        input_provider: InputProvider | None = None,
        agent_pool: AgentPool[Any] | None = None,
        deps_type: type[TDeps] | None = None,
    ) -> Self:
        """Create a ClaudeCodeAgent from a config object.

        All config values are extracted here and passed to the constructor.
        """
        from agentpool.models.manifest import AgentsManifest
        from agentpool.utils.result_utils import to_type

        # Get manifest from pool or create empty one
        manifest = agent_pool.manifest if agent_pool is not None else AgentsManifest()
        # Resolve output type from config
        resolved_output_type = to_type(t, manifest.responses) if (t := config.output_type) else None
        from agentpool.agents.sys_prompts import resolve_system_prompt_configs

        sys_prompts = resolve_system_prompt_configs(
            config.system_prompt,
            config_file_path=config.config_file_path,
            agent_pool=agent_pool,
            agent_name=config.name,
        )
        # Merge config-level handlers with provided handlers
        config_handlers = config.get_event_handlers()
        merged_handlers: list[AnyEventHandlerType] = [*config_handlers, *(event_handlers or [])]
        return cls(
            # Identity
            name=config.name,
            description=config.description,
            deps_type=deps_type,
            display_name=config.display_name,
            # Claude Code settings
            allowed_tools=config.allowed_tools,
            disallowed_tools=config.disallowed_tools,
            system_prompt=sys_prompts or None,
            env=config.get_execution_environment(),
            include_builtin_system_prompt=config.include_builtin_system_prompt,
            model=config.model,
            max_turns=config.max_turns,
            max_budget_usd=config.max_budget_usd,
            reasoning_effort=config.reasoning_effort,
            permission_mode=config.permission_mode,
            mcp_servers=config.get_mcp_servers(),
            env_vars=config.env_vars,
            add_dir=config.add_dir,
            builtin_subagents=config.get_subagent_configs(),
            builtin_tools=config.builtin_tools,
            fallback_model=config.fallback_model,
            setting_sources=config.setting_sources,
            use_subscription=config.use_subscription,
            prompt_suggestions=config.prompt_suggestions,
            max_processes=config.max_processes,
            enable_tool_search=config.enable_tool_search,
            idle_compaction=config.idle_compaction,
            sdk_options=config.sdk_options,
            executable=config.executable,
            # Toolsets
            toolsets=config.get_tool_providers() if config.tools else [],
            # Runtime
            event_configs=list(config.triggers),
            event_handlers=merged_handlers or None,
            input_provider=input_provider,
            agent_pool=agent_pool,
            output_type=resolved_output_type,  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
            hooks=config.hooks.get_agent_hooks(),
        )

    async def _setup_toolsets(self) -> None:
        """Initialize toolsets from config and create bridge if needed.

        Creates providers from toolset configs, adds them to the tool manager,
        and starts an MCP bridge to expose them to Claude Code via the SDK's
        native MCP support. Also converts external MCP servers to SDK format.
        """
        # Convert external MCP servers to SDK format first
        if self._external_mcp_servers:
            external_configs = convert_mcp_servers_to_sdk_format(self._external_mcp_servers)
            self._mcp_servers.update(external_configs)
            self.log.info("External MCP servers configured", server_count=len(external_configs))

        if not self._toolsets:
            return
        await self._enter_toolsets(self._toolsets)
        # Add toolset providers to tool manager
        for provider in self._toolsets:
            self.tools.add_provider(provider)
        await self._tool_bridge.start()
        # Get Claude SDK-compatible MCP config and merge into our servers dict
        if self._tool_bridge._actual_port is None:
            raise RuntimeError("Bridge not started - call start() first")

        # Use HTTP transport to preserve _meta field with claudecode/toolUseId
        # SDK transport drops _meta in Claude Agent SDK's query.py
        # Bridge tools are the agent's own core tools: never defer them behind
        # tool search (whose refresh path is also where Claude Code's
        # list_changed handling is least reliable).
        # Each process reaches it on its session's route (see _process_mcp_servers)
        self.log.info("Toolsets initialized", toolset_count=len(self._toolsets))

    @property
    def model_name(self) -> str | None:
        """Get the requested model name."""
        return self._model

    async def get_mcp_server_info(self) -> dict[str, MCPServerStatus]:
        """Get information about configured MCP servers."""
        result: dict[str, MCPServerStatus] = {}
        # Try live status from connected client
        if self._client:
            try:
                await self.ensure_initialized()
                mcp_servers = await self._client.get_mcp_status()
            except Exception:  # noqa: BLE001
                pass
            else:
                return {s.name: to_mcp_server_status(s) for s in mcp_servers}
        # Fallback: report from config
        for name, config in self._mcp_servers.items():
            result[name] = MCPServerStatus(name=name, status="connected", server_type=config.type)
        return result

    async def _stop_task(self, task: RunningTask) -> None:
        """Stop a task through the CLI process of the session that started it."""
        await self._task_client(task).stop_task(task.task_id)

    async def _task_output(self, task: RunningTask) -> TaskOutput:
        """Read a task's output so far from the CLI process of its session."""
        from agentpool.agents.agent_tasks import TaskOutput

        result = await self._task_client(task).get_task_output(task.task_id)
        return TaskOutput(
            output=result.output, total_bytes=result.total_bytes, truncated=result.truncated
        )

    def _task_client(self, task: RunningTask) -> ClaudeSDKClient:
        """The SDK client of the CLI process running ``task`` (its session is active)."""
        if (client := self._client) is None:
            reason = "the CLI process of its session is gone"
            raise UnsupportedOperationError(self.name, f"act on task {task.task_id!r}", reason)
        return client

    async def reconnect_mcp_server(self, name: str) -> None:
        """Reconnect the CLI's MCP server ``name``, in every session's CLI process."""
        for client in await self._mcp_clients(name):
            await client.mcp_reconnect(name)

    async def set_mcp_server_enabled(self, name: str, enabled: bool) -> None:
        """Enable or disable the CLI's MCP server ``name``, in every session's CLI process."""
        for client in await self._mcp_clients(name):
            await client.mcp_toggle(name, enabled=enabled)

    async def _mcp_clients(self, name: str) -> list[ClaudeSDKClient]:
        """The CLI processes' clients to act on MCP server ``name`` with.

        Connects the acting session's process if none runs yet.

        Raises:
            KeyError: If the CLI has no MCP server ``name``
            UnsupportedOperationError: If no CLI process could be started
        """
        if name not in (servers := await self.get_mcp_server_info()):
            msg = f"No MCP server {name!r} (known: {', '.join(sorted(servers)) or 'none'})"
            raise KeyError(msg)
        clients = [p.client for p in self._processes.values() if p.client is not None]
        if not clients:
            await self.ensure_initialized()
            if (client := self._client) is not None:
                clients = [client]
        if not clients:
            raise UnsupportedOperationError(
                self.name, f"act on MCP server {name!r}", "the CLI isn't running"
            )
        return clients

    def _get_client(
        self,
        *,
        system_prompt: str | None = None,
        fork_session: bool = False,
    ) -> ClaudeSDKClient:
        """Build the SDK client with options from the runtime state.

        Args:
            system_prompt: Pre-formatted system prompt from SystemPrompts manager
            fork_session: Whether to fork the session
        """
        from clawd_code_sdk import ClaudeAgentOptions, ClaudeSDKClient
        from clawd_code_sdk.models import NewSession, ResumeSession

        # Check builtin_tools for special tools that need extra handling
        builtin_tools = self._builtin_tools or []
        # Build environment variables
        env = dict(self._env_vars or {})
        env["CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK"] = "1"
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        if "LSP" in builtin_tools:
            env["ENABLE_LSP_TOOL"] = "1"
        if self._use_subscription:  # Force subscription usage by clearing API key
            env["ANTHROPIC_API_KEY"] = ""
        session = (
            ResumeSession(session_id=self._sdk_session_id, fork=fork_session)
            if self._sdk_session_id
            else NewSession()
        )
        managed: dict[str, Any] = dict(
            cwd=self.env.cwd,
            allowed_tools=self._allowed_tools or [],
            disallowed_tools=[*(self._disallowed_tools or []), *self._mcp_tool_filters.disallowed],
            system_prompt=system_prompt,
            include_builtin_system_prompt=self._include_builtin_system_prompt,
            model=self._model,
            max_turns=self._max_turns,
            max_budget_usd=self._max_budget_usd,
            effort=self._effort,
            permission_mode=self._permission_mode,
            env=env,
            agents=self._subagents,
            add_dirs=self._add_dir or [],
            tools=self._builtin_tools,
            fallback_model=self._fallback_model,
            prompt_suggestions=self._prompt_suggestions,
            enable_tool_search=self._enable_tool_search,
            on_permission=self._on_permission,
            on_user_question=self._on_user_question,
            on_elicitation=self._on_elicitation,
            output_schema=self._output_type if self._output_type is not str else None,
            mcp_servers=self._process_mcp_servers(),
            hooks=self._hook_manager.build_hooks(),
            setting_sources=self._setting_sources,
            chrome="Chrome" in builtin_tools,
            session=session,
            stderr=lambda line: logger.debug("claude_cli_stderr", output=line),
            allow_dangerously_skip_permissions=True,
            cli_path=self._executable,
        )
        assert managed.keys() <= MANAGED_SDK_OPTIONS, managed.keys() - MANAGED_SDK_OPTIONS
        # Show what subagents write and think, not only their tool calls
        defaults = {"forward_subagent_text": True}
        opts = ClaudeAgentOptions(**managed, **(defaults | self._sdk_options))
        return ClaudeSDKClient(opts)

    async def _on_permission(
        self,
        tool_name: str,
        input_data: ToolInput | dict[str, Any],
        context: ToolPermissionContext,
    ) -> PermissionResult:
        """Handle the CLI's permission requests (what its permission mode leaves open)."""
        from clawd_code_sdk import PermissionResultAllow, PermissionResultDeny
        from clawd_code_sdk.models.permissions import ModePermissionUpdate

        input_dict = cast(dict[str, Any], input_data)
        tc_id = context.tool_use_id
        display_name = strip_mcp_prefix(tool_name)
        self.log.debug("Permission request", tool_name=display_name, tool_call_id=tc_id)
        if tool_name.startswith(f"mcp__{self._tool_bridge.resolved_server_name}__"):
            # A client function tool (served on the bridge): the client itself runs it
            route_tool = await self._tool_bridge.route_tool(self._route, display_name)
            if route_tool is not None and route_tool.source == "client":
                return PermissionResultAllow()
        if (run_context := self._tool_bridge.context(self._route)) is None:
            raise RuntimeError("Permission callback invoked outside of an active run")
        ctx = replace(
            run_context,
            tool_call_id=tc_id,
            tool_input=input_dict,
            tool_name=display_name,
        )
        # The CLI applies the permission mode itself and only asks for what the mode
        # leaves open (in plan mode: ExitPlanMode), so most requests go to the user.
        match self._permission_mode:
            case "bypassPermissions":
                return PermissionResultAllow()
            case "acceptEdits" if display_name in EDIT_TOOLS:
                return PermissionResultAllow()
            case "default" | "acceptEdits" | "plan" | "delegate" | "dontAsk" | "auto":
                pass
            case _ as unreachable:
                assert_never(unreachable)
        rules: dict[PermissionRule, list[PermissionUpdate]] = {}
        # The plan mode tools have a mode to follow instead
        if not context.auto_mode_unchecked and display_name not in _PLAN_TOOLS:
            rules = proposed_rules(
                context.suggestions,
                tool_name=display_name,
                cwd=self.env.cwd,
                may_accept_edits=self._permission_mode == "default",
                setting_sources=self._setting_sources,
            )
        with self._awaiting_user():
            # Auto mode's check didn't run: the CLI takes an allow for this call only
            once_only = context.auto_mode_unchecked
            decision = await replace(ctx, rules=tuple(rules), once_only=once_only).decide_tool()
        permission = decision_to_native(decision, display_name)
        if isinstance(permission, PermissionResultDeny):
            return permission
        # Plan mode tools change the CLI's mode once allowed: follow it.
        match display_name:
            case "ExitPlanMode":
                mode = self._pre_plan_mode
                update = ModePermissionUpdate(type="setMode", mode=mode, destination="session")
                permission = PermissionResultAllow(
                    updated_input=permission.updated_input, updated_permissions=[update]
                )
                await self._follow_permission_mode(mode)
            case "EnterPlanMode":
                await self._follow_permission_mode("plan")
            case _ if isinstance(decision, Approve) and decision.rule is not None:
                updates = rules[decision.rule]
                permission = PermissionResultAllow(
                    updated_input=permission.updated_input, updated_permissions=updates
                )
                for mode_update in updates:
                    if isinstance(mode_update, ModePermissionUpdate):
                        await self._follow_permission_mode(mode_update.mode)
        return permission

    def _remember_permission_mode(self, mode: PermissionMode) -> None:
        """Store ``mode``, and the mode to return to when it enters plan mode."""
        if mode == "plan" and self._permission_mode != "plan":
            self._pre_plan_mode = self._permission_mode
        self._permission_mode = mode

    async def _follow_permission_mode(self, mode: PermissionMode) -> None:
        """Adopt a mode the CLI switched to by itself and announce it."""
        self._remember_permission_mode(mode)
        await self.update_state(config_id="mode", value_id=mode)

    async def _on_user_question(
        self,
        input_data: AskUserQuestionInput,
        context: ToolPermissionContext,
    ) -> PermissionResult:
        """Handle AskUserQuestion elicitation requests."""
        from agentpool.agents.claude_code_agent.elicitation import handle_clarifying_questions

        ctx = self._tool_bridge.context(self._route)
        if ctx is None:
            raise RuntimeError("User question callback invoked outside of an active run")
        with self._awaiting_user():
            return await handle_clarifying_questions(
                agent_ctx=ctx, input_data=input_data, context=context
            )

    def _turn_runtime(self) -> SessionRuntime[Any, Any]:
        """Runtime of the turn running on the CLI.

        The SDK runs callbacks (hooks, permissions) in its own tasks, which inherit the
        process's session but not the turn's context: its runtime comes with the turn's
        context on the session's bridge route.
        """
        run_context = self._tool_bridge.context(self._route)
        if run_context is not None and run_context.runtime is not None:
            return run_context.runtime
        return self._runtime

    async def _on_elicitation(self, request: SDKControlElicitationRequest) -> ElicitResult:
        """Handle MCP elicitation requests."""
        from mcp.types import ElicitResult, ErrorData

        if (run_context := self._tool_bridge.context(self._route)) is None:
            raise RuntimeError("Elicitation callback invoked outside of an active run")
        input_provider = run_context.get_input_provider()
        params = request.to_mcp()
        with self._awaiting_user():
            response = await input_provider.get_elicitation(params=params)
        match response:
            case ElicitResult() as result:
                return result
            case ErrorData():
                return ElicitResult(action="decline")
            case _ as unreachable_:
                assert_never(unreachable_)

    @contextlib.contextmanager
    def _awaiting_user(self) -> Generator[None]:
        """Count a request that waits for the user (steering then waits for it too)."""
        self._open_user_inputs += 1
        try:
            with self.awaiting_user():
                yield
        finally:
            self._open_user_inputs -= 1

    async def steer(
        self,
        message: str,
        *,
        interrupt: bool = False,
        session_id: str | None = None,
        fallback_to_queue: bool = True,
    ) -> SteerHandle:
        """Send the user's message into the running turn (Claude Code's own steering).

        By default the CLI takes it in at the next step boundary (priority ``next``): after
        the running tool call, within the same cycle. With ``interrupt`` it ends the
        generation in progress (``now``), unless a permission request or question waits
        for the user. Outside of a run, the base behavior applies (or returns a resolved
        ``"not_inserted"`` handle when ``fallback_to_queue=False``).
        """
        from agentpool.agents.prompt_injection import SteerHandle

        runtimes = self._runtimes_of(session_id)
        with activate(self, runtimes[0]) if runtimes else nullcontext():  # That session's
            steering = self._steering
            open_user_inputs = self._open_user_inputs
        if steering is None or steering.closed:
            if not fallback_to_queue:
                return SteerHandle.resolved("not_inserted")
            return await super().steer(
                message,
                interrupt=interrupt,
                session_id=session_id,
                fallback_to_queue=fallback_to_queue,
            )
        cut_in = interrupt and not open_user_inputs
        return await steering.send(message, priority="now" if cut_in else "next")

    def _process_mcp_servers(self) -> dict[str, McpServerConfig]:
        """MCP servers of the session acting's process: the bridge on its route."""
        from clawd_code_sdk.models import McpHttpServerConfig

        servers = dict(self._mcp_servers)
        if self._tool_bridge._actual_port is not None:
            # Use HTTP transport to preserve _meta field with claudecode/toolUseId. Bridge
            # tools are the agent's own core tools: never defer them behind tool search.
            url = self._tool_bridge.url_for(self._route)
            headers = self._tool_bridge.headers
            bridge = McpHttpServerConfig(type="http", url=url, headers=headers, alwaysLoad=True)
            servers[self._tool_bridge.resolved_server_name] = bridge
        return servers

    async def __aenter__(self) -> Self:
        """Connect to Claude Code with deferred client connection."""
        await super().__aenter__()
        try:
            await self._setup_toolsets()  # Before building opts (they add MCP servers)
            # The default session's process, connected in the background (first-prompt latency)
            await self._open_process()
        except BaseException as exc:  # Stop what was started: toolsets, bridge, process
            await self.__aexit__(type(exc), exc, exc.__traceback__)
            raise
        return self

    async def _do_connect(self) -> None:
        """Actually connect the client. Runs in background task."""
        if not self._client:
            raise AgentNotInitializedError

        try:
            await self._client.connect()
            server_info = await self._client.get_server_info()
            assert server_info, "No server info returned (streaming mode should always provide it)"
            self._server_info = server_info
            if self._fast_mode is None:
                self._fast_mode = server_info.fast_mode_state not in (None, "off")
            elif self._fast_mode:  # Turned on before the CLI ran
                await self._apply_fast_mode(enabled=True)
            await self._populate_commands()
            await self._refresh_context_window()
            self._idle_watch.start(self._client)
            self.log.info("Claude Code client connected")
            # The options so far came from static lists: announce the CLI's own.
            if (model := self._current_model_info()) is not None:
                await self.update_state(config_id="model", value_id=self._model or model.value)
        except Exception:
            self.log.exception("Failed to connect Claude Code client")
            raise

    async def reconnect(self, *, resume_session: bool = True) -> None:
        """Restart the session acting's CLI process, optionally resuming its session.

        Recovers from hangs or connection issues without losing the conversation.

        Args:
            resume_session: Resume the session's Claude session (else start a fresh one)
        """
        session_to_resume = self._sdk_session_id if resume_session else None
        self.log.info("Reconnecting CC agent", resume=resume_session, session_id=session_to_resume)
        if (process := self._process) is not None:
            await self._close_process(process)
        if not resume_session:
            self._sdk_session_id = None  # Before the client is built: it resumes this
        await self._open_process()
        try:
            await self.ensure_initialized()
        except Exception:
            self.log.exception("Error reconnecting Claude Code agent")
            raise
        mode = "resumed" if session_to_resume else "fresh"
        self.log.info("Claude Code agent reconnected successfully", session_mode=mode)

    async def ensure_initialized(self) -> None:
        """Wait for background connection task to complete.

        The task is shared: a cancelled caller leaves it running for the next one. If the
        connection failed, its process is closed, so the next turn starts a new one.
        """
        process = self._process
        if process is None or (task := process.connection_task) is None:
            return
        if task is asyncio.current_task():
            return
        try:
            await asyncio.shield(task)
        except BaseException:
            failed = task.done() and (task.cancelled() or task.exception() is not None)
            if failed and process.connection_task is task:  # Not closed or reconnected meanwhile
                # In a task of its own (see _schedule_closing)
                await asyncio.create_task(self._close_process(process))
            raise
        if process.connection_task is task:
            process.connection_task = None

    async def _title_session(
        self, client: ClaudeSDKClient, session_id: str, prompts: Sequence[UserContent]
    ) -> None:
        """Title a new session with the CLI's title model (the prompt itself if it is short).

        Runs beside the session's first turn; the title reaches clients through the
        storage's ``metadata_generated`` signal.
        """
        from clawd_code_sdk import ClaudeSDKError

        storage = self.storage
        assert storage is not None
        if await storage.get_session_title(session_id):
            return
        from agentpool.agents.staged_content import is_injected

        text = "\n".join(  # What the user wrote: not the injected rules and context
            item if isinstance(item, str) else item.content
            for item in prompts
            if isinstance(item, str | TextContent) and not is_injected(item)
        ).strip()
        if not text:
            return
        try:
            title = await client.generate_session_title(f"User: {text}"[-TITLE_CONTEXT_CHARS:])
        except ClaudeSDKError as e:
            self.log.debug("Session title unavailable", error=str(e))
            title = None
        if title is None:  # Too short to title: like the storage, use the prompt itself
            collapsed = " ".join(text.split())
            cut = f"{collapsed[: MAX_PROMPT_TITLE - 1]}…"
            title = collapsed if len(collapsed) <= MAX_PROMPT_TITLE else cut
        await storage.apply_session_title(session_id, title)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Disconnect every CLI process, then the bridge."""
        await self._exit_toolsets()  # Stop scheduled jobs before the backend goes away
        for task in list(self._closing_tasks):
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for process in list(self._processes.values()):
            await process.idle_watch.cancel_own_turn(drop=True)
            await self._close_process(process)
        if self._tool_bridge._mcp is not None:  # Only if it was started
            await self._tool_bridge.stop()
        self._mcp_servers.clear()
        await super().__aexit__(exc_type, exc_val, exc_tb)

    async def _populate_commands(self) -> None:
        """Populate the command store with slash commands from Claude Code.

        Fetches available commands from the connected Claude Code server
        and registers them as slashed Commands. Should be called after
        connection is established.

        Commands that do not work through the SDK are filtered out
        (``UNSUPPORTED_COMMANDS``, e.g. login, logout, todos).
        """
        await self.ensure_initialized()
        server_info = self._server_info
        assert server_info, "No server info after ensure_initialized"
        self._register_cli_commands(server_info.commands)

    def is_backend_command(self, name: str) -> bool:
        """The CLI's commands run as turns: ``/name args`` goes to the CLI as the prompt."""
        return name in self._cli_command_names

    async def _follow_sdk_session(self, sdk_session_id: str) -> None:
        """Adopt the CLI's current session ID: ``/clear`` moves to a new session.

        A reconnect resumes this ID, so a stale one would bring back a cleared conversation.
        """
        if sdk_session_id == self._sdk_session_id:
            return
        self._sdk_session_id = sdk_session_id
        if self._idle_compaction is not None:  # Another conversation: its cache is not ours
            self._idle_compaction.reset()
        await self._record_sdk_session_id()

    async def _record_sdk_session_id(self) -> None:
        """Link the current pool session to the CLI session it runs on.

        Loading the pool session later (ACP `session/load`) resumes the CLI session
        through this link: `claude --resume` takes only the CLI's own ID.
        """
        session_id, storage = self._acting_session_id, self.storage
        if storage is not None and session_id and self._sdk_session_id:
            await storage.update_sdk_session_id(session_id, self._sdk_session_id)

    def _register_cli_commands(self, cli_commands: Sequence[ClaudeCodeCommandInfo]) -> None:
        """Offer the CLI's commands, replacing the ones it offered before.

        The CLI reports them at connect and again when they change (``commands_changed``),
        e.g. once an MCP server with prompts has connected.
        """
        commands = [
            create_claude_code_command(cmd_info)
            for cmd_info in cli_commands
            if cmd_info.name and cmd_info.name not in UNSUPPORTED_COMMANDS
        ]
        names = {command.name for command in commands}
        for name in self._cli_command_names - names:
            self._command_store.unregister_command(name)
        for command in commands:
            self._command_store.register_command(command, replace=True)
        self._cli_command_names = names
        self.log.info("Registered Claude Code commands", command_count=len(commands))

    async def _stream_events(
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
    ) -> AsyncIterator[RichAgentStreamEvent[TResult]]:
        """A turn on the session's CLI process (counted on it: it isn't idle meanwhile)."""
        process = self._proc()
        process.turns += 1
        try:
            async for event in self._stream_turn(
                prompts,
                user_msg=user_msg,
                message_history=message_history,
                effective_parent_id=effective_parent_id,
                message_id=message_id,
                session_id=session_id,
                parent_id=parent_id,
                input_provider=input_provider,
                deps=deps,
                store_history=store_history,
            ):
                yield event
        finally:
            process.turns -= 1

    async def _stream_turn(  # noqa: PLR0915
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
    ) -> AsyncIterator[RichAgentStreamEvent[TResult]]:
        from clawd_code_sdk import AssistantMessage, ResultSuccessMessage, UserMessage

        from agentpool.agents.claude_code_agent.stream_adapter import ClaudeCodeStreamedResponse

        # A turn the CLI started itself: this run follows it (see idle_watch)
        own_turn: OwnTurn | None = self._runtime.take_backend_turn()
        # The session's CLI process: started (resuming its Claude session) on first use
        has_session_tools = await self._prepare_session_bridge()
        process = self._process
        if process is None or process.client is None:
            process = await self._open_process()
        elif has_session_tools and not process.has_bridge and own_turn is None:
            await self.reconnect(resume_session=True)
            process = self._proc()
        process.last_used = time.monotonic()
        if store_history or process.owner is None:  # Not for a compaction or a side question
            process.owner = TurnOwner(
                self._explicit_session, current_session_environment(), input_provider, deps
            )
        await self.ensure_initialized()
        # Resolve input provider: explicit parameter overrides agent default
        effective_input_provider = input_provider or self._input_provider
        run_context = self.get_context(data=deps, input_provider=effective_input_provider)
        if not self._client:
            raise AgentNotInitializedError
        # Take over the CLI's message stream
        if own_turn is None:
            # A turn it is still in with itself ends first: its approvals are asked here
            route = self._route
            async with self._tool_bridge.set_run_context(run_context, prompt=prompts, route=route):
                await self._idle_watch.stop()
        if self._idle_compaction is not None:
            self._idle_compaction.disarm()
        run_id = str(uuid.uuid4())
        run_session_id = session_id or self._acting_session_id
        assert run_session_id is not None  # Initialized by BaseAgent.run_stream()
        yield RunStartedEvent(session_id=run_session_id, run_id=run_id, agent_name=self.name)

        # An unstored turn runs on a fork of the CLI session (FORKING.md): the session this
        # agent resumes stays as it was. Commands meant for the session itself (`/compact`)
        # run in place.
        fork_client = None
        client = self._client
        fork = not store_history and self._sdk_session_id is not None and not _IN_PLACE.get()

        reconstructor = MessageReconstructor(initial_prompts=prompts if own_turn is None else None)
        current = current_instructions()
        update = instructions_update(process.instructions, current) if own_turn is None else None
        if update is not None:
            prompts = [update, *prompts]  # Changed since the process started
            process.instructions = current
        claude_prompts = [*to_prompt_input(prompts)]
        prompt_uuid = str(uuid.uuid4())
        sent = {prompt_uuid} if own_turn is None else set[str]()
        steering = RunSteering(
            client=client,
            reconstructor=reconstructor,
            unanswered=set(sent),
            taken_in=set(sent),
            by_itself=own_turn is not None,
        )
        adapter: ClaudeCodeStreamedResponse | None = None  # Once the CLI answered
        turn_sdk_session_id = self._sdk_session_id
        try:
            if own_turn is not None:
                if not self._idle_watch.hand_over(own_turn):
                    return  # Taken back meanwhile
                client.query_usage.reset()  # Else they go on from the last query's
                client.query_cost = 0.0
            if fork:
                fork_client = self._get_client(fork_session=True)
                await fork_client.connect()
                client = steering.client = fork_client
            if own_turn is None:
                await client.query(*claude_prompts, uuid=prompt_uuid)
            if self._cancelled:
                # Interrupted before the prompt went out (the CLI ignores an interrupt
                # while it runs no query): stop the query it starts now
                await client.interrupt(cancel_queued=True)
            self._steering = steering
            # Up to the result that answers the prompt (background work may run on)
            first = own_turn.first if own_turn is not None else None
            stream = run_messages(client, steering, first=first)
            if own_turn is None:
                # Capture SDK session ID from init message
                first_msg = await anext(stream)
                assert not isinstance(first_msg, AssistantMessage | UserMessage), (
                    f"invalid message type {type(first_msg)}"
                )
                turn_sdk_session_id = first_msg.session_id
                if fork_client is None:  # A fork's ID is not the session's
                    self._sdk_session_id = first_msg.session_id
                    await self._record_sdk_session_id()
            untitled = own_turn is None and process.titled_session != run_session_id
            if self.storage and store_history and untitled:
                process.titled_session = run_session_id
                process.title_task = asyncio.create_task(
                    self._title_session(client, run_session_id, prompts),
                    name=f"claude-code-title-{run_session_id[:8]}",
                )
            adapter = ClaudeCodeStreamedResponse(
                provider_name="claude_code",
                stream=stream,
                agent_name=self.name,
                session_id=run_session_id,
                on_rate_limit=self.record_rate_limit,
                rate_limit_notices=self._rate_limit_notices,
                on_command_lifecycle=steering.on_lifecycle,
                on_commands_changed=self._register_cli_commands,
                on_request=self._note_request,
            )
            async with (
                self._tool_bridge.set_run_context(run_context, prompt=prompts, route=self._route),
                merge_queue_into_iterator(adapter, self._event_queue) as merged_events,
            ):
                async for event in merged_events:
                    reconstructor.observe(event)
                    yield event

        except asyncio.CancelledError:
            self.log.info("Stream cancelled via CancelledError")
            msg_metadata: SimpleJsonType = {}
            if turn_sdk_session_id:
                msg_metadata["sdk_session_id"] = turn_sdk_session_id
            if turn_sdk_session_id and adapter is not None and (last := adapter.last_message):
                msg_metadata |= BackendPosition(turn_sdk_session_id, last).metadata()
            reconstructor.flush()
            resolved = (adapter.model_name if adapter is not None else None) or self.model_name
            response_msg = ChatMessage[TResult](
                content=reconstructor.text_content,  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
                role="assistant",
                name=self.name,
                message_id=message_id or str(uuid.uuid4()),
                session_id=run_session_id,
                parent_id=user_msg.message_id,
                model_name=resolved,
                messages=reconstructor.model_messages,
                finish_reason="stop",
                metadata=msg_metadata,
            )
            yield StreamCompleteEvent(message=response_msg)
            return

        except Exception as e:
            yield RunErrorEvent(message=str(e), run_id=run_id, agent_name=self.name)
            raise

        finally:
            cut_off = not steering.closed  # What it still says belongs to this turn
            steering.finish()
            self._steering = None
            if fork_client:
                try:
                    await fork_client.disconnect()
                except Exception as e:  # noqa: BLE001
                    self.log.warning("Error disconnecting fork client", error=e)
            if self._client is not None:
                self._idle_watch.start(self._client, cut_off=cut_off)
                if self._client.session_state == "idle":  # Else the idle watcher reports it
                    self._on_cli_idle()

        reconstructor.flush()
        assert adapter is not None  # Only a cancellation ends the stream before it exists

        # Determine final content - use structured output if available
        result_message = adapter._result_message
        content = reconstructor.text_content
        final_content: TResult
        if (
            self._output_type is not str
            and isinstance(result_message, ResultSuccessMessage)
            and result_message.structured_output
        ):
            _adapter = TypeAdapter(self._output_type)
            final_content = _adapter.validate_python(result_message.structured_output)
        else:
            final_content = content  # type: ignore[assignment]  # ty:ignore[invalid-assignment]

        # Build cost_info and usage from client per-query tracking.
        # result_message.total_cost_usd is cumulative across the session,
        # but client.query_cost is the per-turn delta computed by the SDK.
        # result_message.usage is last-API-call-only; client.query_usage
        # accumulates all API calls in the turn.
        cost_info: TokenCost | None = None
        run_usage: RunUsage = RunUsage()
        stop_reason: StopReason | None = "end_turn"
        if result_message:
            if fork_client is None:
                await self._follow_sdk_session(result_message.session_id)
            turn_sdk_session_id = result_message.session_id
            self._learn_context_windows(result_message)
            run_usage = to_run_usage(client.query_usage)
            run_usage.requests = adapter.requests
            total_cost = Decimal(str(client.query_cost))
            cost_info = TokenCost(total_cost=total_cost)
            stop_reason = result_message.stop_reason
        # Build metadata with SDK session ID
        final_metadata: SimpleJsonType = {}
        if turn_sdk_session_id:
            final_metadata["sdk_session_id"] = turn_sdk_session_id
            if adapter.last_message is not None:
                position = BackendPosition(turn_sdk_session_id, adapter.last_message)
                final_metadata |= position.metadata()
        # The CLI stops fast mode by itself (e.g. at a model switch): follow it.
        if result_message and (fast_state := result_message.fast_mode_state) is not None:
            await self._follow_fast_mode(enabled=fast_state != "off")
        turn_error = to_turn_error(result_message) if result_message else None
        finish_reason: FinishReason
        if self._cancelled:
            finish_reason = "stop"
        elif turn_error is not None:
            finish_reason = "error"
            final_metadata["error_code"] = turn_error.code
            quota_exceeded = None
            if adapter.rate_limited:  # The snapshot has the rejecting window by now
                from agentpool.agents.quota import QuotaStatus

                quota = self._quota if self._quota is not None else QuotaStatus()
                quota_exceeded = quota.exceeded(turn_error.message)
            yield RunErrorEvent(
                message=turn_error.message,
                code=turn_error.code,
                run_id=run_id,
                agent_name=self.name,
                quota_exceeded=quota_exceeded,
            )
        else:
            finish_reason = to_finish_reason(stop_reason) if stop_reason else "stop"
        chat_message = ChatMessage[TResult](
            content=final_content,
            role="assistant",
            name=self.name,
            message_id=message_id or str(uuid.uuid4()),
            session_id=run_session_id,
            parent_id=user_msg.message_id,
            model_name=adapter.model_name or self.model_name,
            messages=reconstructor.model_messages,
            cost_info=cost_info,
            usage=run_usage,
            response_time=result_message.duration_ms / 1000 if result_message else None,
            finish_reason=finish_reason,
            metadata=final_metadata,
        )

        # Emit stream complete - post-processing handled by base class
        yield StreamCompleteEvent[TResult](message=chat_message)

    async def _interrupt(self) -> None:
        """Call Claude SDK's native interrupt() to stop the query and drop CLI-queued steers."""
        if self._client:
            try:
                await self._client.interrupt(cancel_queued=True)
                self.log.info("Claude Code client interrupted")
            except Exception:
                self.log.exception("Failed to interrupt Claude Code client")

    async def set_model(self, model: str) -> None:
        """Set the model for future requests."""
        await self._set_mode(model, "model")

    async def set_effort(self, effort: ReasoningEffort) -> None:
        """Set reasoning effort level (applied to the running CLI, no reconnect).

        Args:
            effort: Reasoning effort level
        """
        await self._set_mode(effort, "thought_level")

    async def set_permission_mode(self, mode: PermissionMode) -> None:
        """Set permission mode."""
        await self._set_mode(mode, "mode")

    async def get_available_models(self) -> list[ModelInfo]:
        """The models the CLI offers this account (a static list until it is connected)."""
        from agentpool.agents.claude_code_agent.converters import to_model_info
        from agentpool.agents.claude_code_agent.static_info import MODELS

        if self._server_info is None:
            return MODELS
        return [
            to_model_info(model, context_window=self._context_window_of(model))
            for model in self._server_info.models
        ]

    def _context_window_of(self, model: ClaudeCodeModelInfo) -> int:
        """The window the CLI reported for ``model``, else the default."""
        from agentpool.agents.claude_code_agent.converters import DEFAULT_CONTEXT_WINDOW

        for model_id in (model.resolved_model, model.value):
            if model_id and (window := self._context_windows.get(model_id)):
                return window
        return DEFAULT_CONTEXT_WINDOW

    def _learn_context_windows(self, result: ResultMessage) -> None:
        """Remember the context windows a result reports, per model it used."""
        for model_id, usage in result.model_usage.items():
            if usage.context_window > 0:
                self._context_windows[model_id] = usage.context_window

    async def _refresh_context_window(self) -> None:
        """Ask the CLI for the current model's window, unless a result reported it already.

        Lets the first prompt show the right size; results stay authoritative.
        """
        from clawd_code_sdk import ClaudeSDKError

        assert self._client
        try:
            usage = await self._client.get_context_usage()
        except (ClaudeSDKError, ValidationError) as e:
            self.log.debug("Context usage unavailable", error=str(e))
            return
        if usage.raw_max_tokens > 0:
            self._context_windows.setdefault(usage.model, usage.raw_max_tokens)

    def _current_model_info(self) -> ClaudeCodeModelInfo | None:
        """The CLI's entry for the selected model (None before connecting or if unlisted)."""
        if (server_info := self._server_info) is None:
            return None
        model = self._model or server_info.current_model or "default"
        return next(
            (info for info in server_info.models if model in (info.value, info.resolved_model)),
            None,
        )

    def _effort_levels(self) -> list[ReasoningEffort] | None:
        """Effort levels of the selected model (None: not known before connecting)."""
        if (model := self._current_model_info()) is None:
            return None
        return list(model.supported_effort_levels or []) if model.supports_effort else []

    async def _apply_effort(self, effort: ReasoningEffort) -> None:
        """Set the effort of the running CLI (flag settings: no restart)."""
        from clawd_code_sdk.models.settings import ClaudeCodeSettings

        self._effort = effort
        if self._client:
            await self.ensure_initialized()
            await self._client.apply_flag_settings(ClaudeCodeSettings(effort_level=effort))

    async def _follow_fast_mode(self, *, enabled: bool) -> None:
        """Adopt the fast mode state the CLI reports and announce a change."""
        if self._fast_mode != enabled:
            self._fast_mode = enabled
            await self.update_state(config_id="fast", value_id="on" if enabled else "off")

    async def _apply_fast_mode(self, *, enabled: bool) -> None:
        """Turn fast mode on or off in the running CLI.

        Turning it on sends ``fastMode: false`` first: the CLI ignores ``true`` while its
        flag already holds ``true``, which it keeps after it stopped serving fast mode
        (e.g. at a model switch).
        """
        from clawd_code_sdk.models.settings import ClaudeCodeSettings

        assert self._client
        if enabled:
            await self._client.apply_flag_settings(ClaudeCodeSettings(fast_mode=False))
        await self._client.apply_flag_settings(ClaudeCodeSettings(fast_mode=enabled))

    async def get_auth_status(self) -> AuthStatus:
        """Get the Claude account the CLI is using."""
        # Waits for the deferred CLI connection, so the first call can be slow.
        await self.ensure_initialized()
        server_info = await self._client.get_server_info() if self._client else None
        return to_auth_status(server_info.account if server_info else None)

    async def get_quota_status(self) -> QuotaStatus:
        """Get the Claude plan's quota (no pools for API keys, Bedrock, Vertex).

        Read with ``get_usage`` at most every ``QUOTA_TTL`` seconds; in between, the
        ``rate_limit_event`` messages of each turn keep the snapshot current.
        """
        from agentpool.agents.claude_code_agent.quota import apply_overage, to_quota_status
        from agentpool.agents.quota import QuotaStatus

        if self._quota is not None and time.monotonic() - self._quota_read_at < QUOTA_TTL:
            return self._quota
        await self.ensure_initialized()
        if self._client is None:
            return self._quota or QuotaStatus()
        status = to_quota_status(await self._client.get_usage())
        if status.pools and self._last_rate_limit is not None:  # Only events say why
            status = apply_overage(status, self._last_rate_limit)
        self._quota_read_at = time.monotonic()
        await self._set_quota(status)
        return status

    async def record_rate_limit(self, info: RateLimitInfo) -> None:
        """Update the quota snapshot from a ``rate_limit_event`` of the stream."""
        from agentpool.agents.claude_code_agent.quota import (
            CLAUDE_USAGE_URL,
            apply_rate_limit_event,
        )
        from agentpool.agents.quota import QuotaStatus

        if self._idle_compaction is not None:
            self._idle_compaction.note_rate_limit(info.status)
        self._last_rate_limit = info
        base = self._quota if self._quota is not None else QuotaStatus(usage_url=CLAUDE_USAGE_URL)
        await self._set_quota(apply_rate_limit_event(base, info))

    def _note_request(self, request_id: str, usage: BetaUsage) -> None:
        """A main-conversation request started (in a run or a turn of the CLI's own)."""
        if self._idle_compaction is not None:
            self._idle_compaction.note_request(request_id, usage)

    def _on_cli_idle(self) -> None:
        """The CLI went idle: an idle compaction may become due, others may close."""
        if self._idle_compaction is not None and self._steering is None:
            self._idle_compaction.on_idle()
        if (process := self._process) is not None and process.key != DEFAULT_ROUTE:
            # Sessions beyond the limit may now be idle; this one stays (it's its watcher)
            self._schedule_closing(keep=process)

    def _start_own_turn(self, turn: OwnTurn) -> asyncio.Task[None]:
        """Run a turn the CLI started itself as the session's (part of no running one)."""
        process = self._proc()
        owner = process.owner or TurnOwner(self._explicit_session, current_session_environment())
        return asyncio.create_task(
            self._run_own_turn(process, owner, turn),
            name="claude-code-own-turn",
            context=Context(),
        )

    async def _run_own_turn(self, process: CliProcess, owner: TurnOwner, turn: OwnTurn) -> None:
        async def cleanup() -> None:
            process.idle_watch.take_back(turn)  # If the run ended before it followed it

        # The CLI may ask for something before the run gets to it: this context answers then
        with (
            use_session_environment(owner.environment),
            activate(self, self.runtime(owner.session)),
        ):
            context = self.get_context(data=owner.deps, input_provider=owner.input_provider)
        try:
            with use_session_environment(owner.environment):
                async with self._tool_bridge.set_run_context(context, route=process.key):
                    await run_backend_turn(self, owner, turn, cleanup=cleanup)
        except Exception:
            self.log.exception("Running a turn Claude Code started failed")

    def _is_cli_busy(self) -> bool:
        return self._steering is not None or self._idle_watch.busy

    async def _cli_settings(self) -> Mapping[str, Any]:
        assert self._client
        return (await self._client.get_settings()).effective

    async def compact(
        self,
        pipeline: CompactionPipeline | None = None,
        *,
        session: Session | None = None,
    ) -> tuple[int, int]:
        """Compact the CLI's context of ``session`` (or the default one): ``/compact``.

        Runs the CLI's ``/compact`` as a turn of the session (not stored in our history) and
        returns once the CLI has compacted. The CLI summarizes on its own: ``pipeline`` does
        not apply. Our copy of the conversation stays as it is.

        Raises:
            UnsupportedOperationError: Before the session's first turn (nothing to compact)
            RuntimeError: If the CLI reports that compacting failed
        """
        from agentpool.agents.events import CompactionEvent

        with self.use_session(session):
            cli_session = self._sdk_session_id
        if cli_session is None:
            reason = "its CLI session starts with the first turn: nothing to compact yet"
            raise UnsupportedOperationError(self.name, "compact", reason)
        history = session.history if session is not None else self.conversation
        count = len(history.get_history())
        token = _IN_PLACE.set(True)  # Compacts the session itself, not a fork of it
        try:
            async for event in self.run_stream("/compact", session=session, store_history=False):
                if isinstance(event, CompactionEvent) and event.phase == "failed":
                    msg = f"Claude Code could not compact: {event.error or 'no reason given'}"
                    raise RuntimeError(msg)
        finally:
            _IN_PLACE.reset(token)
        return count, count

    async def _fork_backend(
        self, source: Session | None, target: Session | None, at: ChatMessage[Any] | None
    ) -> None:
        """Copy the CLI session of ``source`` for ``target``, up to the turn of answer ``at``.

        The CLI's transcript is copied into a new CLI session, which the turns of ``target``
        resume. The CLI process ``target`` had (a rewind) is closed: it would go on from
        the old session.
        """
        from clawd_code_sdk import fork_session as fork_cli_session

        with self.use_session(source):
            cli_session = self._sdk_session_id
        last_message: str | None = None
        if at is not None:
            if (position := BackendPosition.of(at)) is None:
                reason = "the message isn't the answer of a turn whose place there is known"
                raise UnsupportedOperationError(self.name, "go on from this message", reason)
            cli_session, last_message = position.session_id, position.position
        if cli_session is None:
            reason = "only a session whose first turn ran"
            raise UnsupportedOperationError(self.name, "fork this", reason)
        try:  # In whichever folder it ran: between turns, ``env`` isn't the session's
            result = await asyncio.to_thread(
                fork_cli_session, cli_session, up_to_message_id=last_message
            )
        except (FileNotFoundError, ValueError) as e:  # Deleted, or the CLI dropped the message
            raise UnsupportedOperationError(self.name, "fork this", str(e)) from e
        await self._move_to_cli_session(target, result.session_id)

    async def _restart_backend(self, session: Session | None) -> None:
        """Leave the CLI session of ``session``: its next turn starts a new one."""
        await self._move_to_cli_session(session, None)

    async def _move_to_cli_session(
        self, session: Session | None, cli_session_id: str | None
    ) -> None:
        """Have the next turn of ``session`` start a CLI process on ``cli_session_id``."""
        with self.use_session(session):
            if (process := self._process) is not None:
                # In a task of its own (see _schedule_closing)
                await asyncio.create_task(self._close_process(process))
            self._sdk_session_id = cli_session_id

    async def _compact_idle(self) -> None:
        """Send ``/compact``; the idle watcher reports it as a turn of the CLI's own."""
        assert self._client
        self._idle_watch.expect_turn()  # A run starting meanwhile waits for it
        await self._client.query("/compact")

    @property
    def config_options(self) -> Sequence[ConfigOption[Self]]:
        """Permission mode, model, reasoning effort and fast mode."""
        from agentpool.agents.claude_code_agent.config_options import CONFIG_OPTIONS

        return CONFIG_OPTIONS

    async def list_sessions(
        self,
        *,
        cwd: str | None = None,
        limit: int | None = None,
    ) -> list[SessionData]:
        """List sessions from Claude storage (~/.claude/projects/)."""
        default_cwd = str(self.env.cwd or Path.cwd())
        result = [
            data if data.cwd else data.model_copy(update={"cwd": default_cwd})
            for data in await self._claude_history.list_sessions()  # Newest first
        ]
        return [data for data in result if cwd is None or data.cwd == cwd][:limit]

    async def start_new_session(self) -> None:
        """Start a fresh Claude Code session instead of resuming the current one."""
        if self._process is not None:  # Its answer belongs to the history that goes
            await self._idle_watch.cancel_own_turn()
        await super().start_new_session()
        if self._client is None:
            self._sdk_session_id = None
        else:
            await self.reconnect(resume_session=False)

    async def load_session(self, session_id: str) -> SessionData | None:
        """Load a session and resume its CLI session (reconnects).

        `session_id` is a pool session ID (as ACP `session/load` passes it), linked to
        its CLI session by `_record_sdk_session_id`, or the ID of a session listed from
        Claude's history, which is the CLI's own. History is read from Claude's storage
        under the CLI ID.
        """
        storage, store = self._claude_history, self.storage
        pool_session = await store.load_session(session_id) if store is not None else None
        # `claude --resume` takes only a CLI session ID (or title), never the pool's
        cli_session_id = (
            pool_session.sdk_session_id
            if pool_session is not None and pool_session.sdk_session_id
            else session_id
        )
        try:
            messages = await storage.get_session_messages(session_id=cli_session_id)
        except Exception:
            self.log.exception("Failed to load Claude session", session_id=cli_session_id)
            return None
        if not messages:
            self.log.warning(
                "No messages found in session",
                session_id=session_id,
                sdk_session_id=cli_session_id,
            )
            return None
        if self._process is not None:  # Its answer belongs to the history that goes
            await self._idle_watch.cancel_own_turn()
        # Restore to the session acting's history
        self._history.chat_messages.clear()
        self._history.chat_messages.extend(messages)
        self.log.info("Session loaded", session_id=session_id, message_count=len(messages))
        self._sdk_session_id = cli_session_id
        try:
            await self.reconnect(resume_session=True)
            self.log.info(
                "Reconnected with loaded session",
                session_id=session_id,
                sdk_session_id=cli_session_id,
            )
        except Exception:
            error_msg = "Failed to reconnect with loaded session, continuing with local history"
            self.log.exception(error_msg, session_id=session_id)
        if pool_session is not None:
            return pool_session
        if session_data := await storage.load_session(cli_session_id):
            return session_data
        # Fallback: build from messages
        last_active = messages[-1].timestamp or get_now()
        cwd = str(self.env.cwd or Path.cwd())
        for msg in reversed(messages):
            if (val := msg.metadata.get("cwd")) and isinstance(val, str):
                cwd = val
                break
        return SessionData(
            session_id=session_id,
            agent_name=self.name,
            cwd=cwd,
            created_at=messages[0].timestamp or last_active,
            last_active=last_active,
        )


if __name__ == "__main__":
    import time

    async def main() -> None:
        """Demo: Basic call to Claude Code."""
        async with ClaudeCodeAgent(name="demo", event_handlers=["detailed"]) as agent:
            # print("Response (streaming): ", end="", flush=True)
            # async for _ in agent.run_stream("What files are in the current directory?"):
            #     pass
            await agent.ensure_initialized()
            print(now := time.time())
            sessions = await agent.list_sessions()
            print(time.time() - now)
            print(sessions)

    anyio.run(main)
