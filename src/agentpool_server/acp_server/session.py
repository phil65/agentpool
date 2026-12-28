"""ACP (Agent Client Protocol) session management for agentpool.

This module provides session lifecycle management, state tracking, and coordination
between agents and ACP v2 clients through the JSON-RPC protocol.
"""

import asyncio
import contextlib
from contextlib import asynccontextmanager
from dataclasses import InitVar, dataclass, field
from decimal import Decimal
import functools
import re
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING, Any, assert_never

from aclientp.schema import v2
from anyenv.calling.async_executor import AsyncIteratorExecutor
from exxec.local_provider import LocalExecutionEnvironment
import logfire
from pydantic import MISSING
from slashed import CommandStore

from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.events import RunStartedEvent, StreamCompleteEvent
from agentpool.agents.modes import ConfigOptionChanged
from agentpool.agents.staged_content import StagedContent
from agentpool.log import get_logger
from agentpool.mcp_server.shared import SharedMCPConnections
from agentpool.sessions.environment import (
    SessionEnvironment,
    current_subagent_run,
    use_session_environment,
)
from agentpool.skills.provider import WorkspaceSkillsProvider
from agentpool.turns import (
    TurnCancelled,
    TurnCompleted,
    TurnFailed,
    TurnLimitReached,
    TurnRefused,
    outcome_of_error,
)
from agentpool.utils.streams import closing
from agentpool.utils.tasks import TaskManager
from agentpool_commands.base import NodeCommand
from agentpool_config.mcp_server import AcpMCPServerConfig
from agentpool_server.acp_server.client_link import (
    DEFAULT_REQUEST_TIMEOUT,
    ClientRequests,
    ElicitationFallback,
    TurnBuffer,
    Viewer,
)
from agentpool_server.acp_server.converters import (
    TokenTotals,
    convert_acp_mcp_server_to_config,
    from_acp_content,
    to_quota_exceeded_error,
)
from agentpool_server.acp_server.delivery import PendingPrompt, SessionDeliveryQueue
from agentpool_server.acp_server.input_provider import ACPInputProvider
from agentpool_server.acp_server.mcp_over_acp import AcpMcpTransport
from agentpool_server.acp_server.realtime import SessionRealtime
from agentpool_server.acp_server.replay import history_to_session_updates, whole_first
from agentpool_server.acp_server.v2_output import V2SessionOutput
from agentpool_server.acp_server.v2_subagents import SubagentSessions


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Collection, Sequence

    from exxec.base import ExecutionEnvironment
    from pydantic_ai import UserContent
    from slashed import BaseCommand

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.common_types import PathReference
    from agentpool.messaging import MessageHistory
    from agentpool.resource_providers.mcp_provider import MCPResourceProvider
    from agentpool.sessions import Session as PoolSession
    from agentpool.turns import TurnOutcome
    from agentpool_config.mcp_server import AnyMCPServerConfig
    from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
    from agentpool_server.acp_server.output import AgentStateChange
    from agentpool_server.acp_server.session_manager import ACPSessionManager
    from agentpool_server.acp_server.turns import TurnOutput
    from agentpool_server.acp_server.v2_output import V2TurnOutput

logger = get_logger(__name__)


class SessionClosedError(Exception):
    """The session closed while a connection was attaching to it."""


SLASH_PATTERN = re.compile(r"^/([\w-]+)(?:\s+(.*))?$")
INTERNAL_ERROR = -32603
_STATE_UPDATES = (
    v2.RunningStateSessionUpdate,
    v2.IdleStateSessionUpdate,
    v2.RequiresActionStateSessionUpdate,
    v2.UnknownStateSessionUpdate,
)


# Zed-specific instructions for code references
ZED_CLIENT_PROMPT = """\
## Code References

When referencing code locations in responses, use markdown links with `file://` URLs:

- **File**: `[filename](file:///absolute/path/to/file.py)`
- **Line range**: `[filename#L10-25](file:///absolute/path/to/file.py#L10:25)`
- **Single line**: `[filename#L10](file:///absolute/path/to/file.py#L10:10)`
- **Directory**: `[dirname/](file:///absolute/path/to/dir/)`

Line range format is `#L<start>:<end>` (1-based, inclusive).

Use these clickable references instead of inline code blocks when pointing to specific \
code locations. For showing actual code content, still use fenced code blocks.

## Zed-specific URLs

In addition to `file://` URLs, these `zed://` URLs work in the agent context:

- **File reference**: `[text](zed:///agent/file?path=/absolute/path/to/file.py)`
- **Selection**: `[text](zed:///agent/selection?path=/absolute/path/to/file.py#L10:25)`
- **Symbol**: `[text](zed:///agent/symbol/function_name?path=/absolute/path/to/file.py#L10:25)`
- **Directory**: `[text](zed:///agent/directory?path=/absolute/path/to/dir)`

Query params must be URL-encoded (spaces → `%20`). Paths must be absolute.
"""


def get_all_commands(*, debug: bool = False) -> Sequence[BaseCommand]:
    """The session's slash commands (the debug ones only with ``debug``)."""
    from agentpool_commands import get_commands
    from agentpool_server.acp_server.commands import get_commands as get_acp_commands

    return [
        *get_commands(
            enable_set_model=False,
            enable_list_resources=False,
            enable_add_resource=False,
            enable_show_resource=False,
        ),
        *get_acp_commands(debug=debug),
    ]


def merge_commands(
    session_commands: Sequence[BaseCommand], agent: BaseAgent[Any, Any]
) -> list[BaseCommand]:
    """A session's commands and its agent's (the session's win on a name clash).

    Commands that do not support the agent are left out.
    """
    commands: list[BaseCommand] = []
    names: set[str] = set()
    for cmd in [*session_commands, *agent.command_store.list_commands()]:
        if cmd.name in names:
            continue
        if isinstance(cmd, NodeCommand) and not cmd.supports_node(agent):
            continue
        names.add(cmd.name)
        commands.append(cmd)
    return commands


def _is_slash_command(text: str) -> bool:
    """Check if text starts with a slash command."""
    return bool(SLASH_PATTERN.match(text.strip()))


def split_commands(
    contents: Sequence[UserContent | PathReference],
    is_local: Callable[[str], bool],
) -> tuple[list[str], list[UserContent | PathReference]]:
    """Split content into local slash commands and pass-through content.

    Only commands ``is_local`` accepts are extracted. Commands the agent's backend runs
    (the Claude Code CLI's, a nested ACP agent's) stay in non_command_content so they flow
    through to the agent as the prompt.
    """
    commands: list[str] = []
    non_command_content: list[UserContent | PathReference] = []
    for item in contents:
        if (
            isinstance(item, str)
            and _is_slash_command(item)
            and (match := SLASH_PATTERN.match(item.strip()))
            and is_local(match.group(1))
        ):
            commands.append(item.strip())
        else:
            non_command_content.append(item)
    return commands, non_command_content


def infer_stop_reason(error_msg: str) -> v2.StopReason:
    """Infers the reason for stopping the session based on the error message."""
    if "request_limit" in error_msg:
        return "max_turn_requests"
    if any(limit in error_msg for limit in ["tokens_limit", "token_limit"]):
        return "max_tokens"
    # Tool call limits don't have a direct ACP stop reason, treat as refusal
    if "tool_calls_limit" in error_msg or "tool call" in error_msg:
        return "refusal"
    return "max_tokens"  # Default to max_tokens for other usage limits


def _association_state(state: v2.StateSessionUpdate) -> v2.StateUpdate:
    """A session's ``state_update`` as the state on its parent's ``subagent_update``."""
    match state:
        case v2.RequiresActionStateSessionUpdate():
            return v2.RequiresActionStateUpdate(background=state.background)
        case v2.RunningStateSessionUpdate():
            return v2.RunningStateUpdate(background=state.background)
        case v2.IdleStateSessionUpdate():
            return v2.IdleStateUpdate(
                stop_reason=state.stop_reason,
                usage=state.usage,
                background=state.background,
            )
        case _:
            return v2.UnknownStateUpdate(background=state.background)


def idle_state(
    outcome: TurnOutcome,
    session: ACPSession,
    *,
    background: Sequence[v2.BackgroundWork] | Any = MISSING,
) -> v2.IdleStateSessionUpdate:
    """The ``idle`` state that ends a turn with this outcome.

    Its ``usage`` is the field ACP removed in favour of ``token_usage`` updates (which
    the turn already sent): kept for clients that don't read those yet.
    """
    usage = MISSING if session.last_usage is None else session.last_usage
    match outcome:
        case TurnCompleted() if (run_error := session.output.run_error) is not None:
            # The run reported its failure as an event and ended its stream normally
            error = (
                to_quota_exceeded_error(run_error.quota_exceeded)
                if run_error.quota_exceeded is not None
                else v2.Error(code=INTERNAL_ERROR, message=run_error.message)
            )
            return v2.IdleStateSessionUpdate(
                stop_reason="error", error=error, usage=usage, background=background
            )
        case TurnCompleted():
            return v2.IdleStateSessionUpdate(
                stop_reason="end_turn", usage=usage, background=background
            )
        case TurnCancelled():
            return v2.IdleStateSessionUpdate(stop_reason="cancelled", background=background)
        case TurnLimitReached(message=message):
            return v2.IdleStateSessionUpdate(
                stop_reason=infer_stop_reason(message), background=background
            )
        case TurnFailed(error=error):
            failure = v2.Error(code=INTERNAL_ERROR, message=str(error))
            return v2.IdleStateSessionUpdate(
                stop_reason="error", error=failure, background=background
            )
        case TurnRefused():
            return v2.IdleStateSessionUpdate(stop_reason="refusal", background=background)
        case _ as unreachable:
            assert_never(unreachable)


def _permission_tool_call_id(params: v2.RequestPermissionRequest) -> str | None:
    subject = params.subject if v2.is_set(params.subject) else None
    match subject:
        case v2.ToolCallPermissionSubject(tool_call=tc):
            return tc.tool_call_id
        case v2.CommandPermissionSubject(tool_call_id=tc_id):
            return tc_id if v2.is_set(tc_id) else None
        case _:
            return None


def _refusal(params: v2.RequestPermissionRequest) -> v2.RequestPermissionResponse:
    """The answer to a permission request nobody answered: its reject option, if any."""
    for option in params.options:
        if option.kind == "reject_once":
            selected = v2.SelectedPermissionOutcome(option_id=option.option_id)
            return v2.RequestPermissionResponse(outcome=selected)
    return v2.RequestPermissionResponse(outcome=v2.CancelledPermissionOutcome())


def _shows_prompt_suggestions(handler: AgentPoolACPAgent) -> bool:
    """Whether the client renders ``prompt_suggestions_update`` session updates."""
    session_caps = handler.client_capabilities.session
    return bool(
        v2.is_set(session_caps)
        and session_caps is not None
        and v2.is_set(session_caps.prompt_suggestions)
        and session_caps.prompt_suggestions is not None
    )


def _shows_elicitation(handler: AgentPoolACPAgent, request: v2.CreateElicitationRequest) -> bool:
    """Whether the client supports the mode of an elicitation."""
    caps = handler.client_capabilities.elicitation
    if not v2.is_set(caps) or caps is None:
        return False
    mode = caps.url if isinstance(request, v2.UrlElicitationRequest) else caps.form
    return v2.is_set(mode) and mode is not None


@dataclass
class ACPSession:
    """Individual ACP v2 session state and management.

    Manages the lifecycle and state of a single ACP session, including:
    - Agent instance and conversation state
    - Working directory and host execution environment
    - MCP server connections
    - Tool execution and streaming v2 updates
    """

    session_id: str
    """Unique session identifier"""

    agent: BaseAgent[Any, Any]
    """Currently active agent instance.

    The agent carries its own pool reference via agent.agent_pool,
    which is used for agent switching and pool-level operations.
    """

    cwd: str
    """Working directory for the session"""

    acp_agent: InitVar[AgentPoolACPAgent | None]
    """The connection that opens the session, its first one (see ``connections``).

    More can join and each can leave (``attach`` / ``detach``, ``MULTI_CLIENT.md``); the
    session outlives them (``DETACHED_SESSIONS.md``).
    """

    mcp_servers: Sequence[v2.McpServer] | None = None
    """Optional MCP server configurations"""

    additional_directories: Sequence[str] = ()
    """Additional workspace roots provided by the client."""

    system_prompt: str | None = None
    """Client-provided system instructions (``append`` mode)."""

    client_info: v2.Implementation | None = None
    """The client that opened the session (name, version, title)."""

    manager: ACPSessionManager | None = None
    """Session manager for managing sessions. Used for session management commands."""

    subagents: SubagentSessions = field(default_factory=SubagentSessions)
    """Child sessions (subagent runs); the manager's, shared by its sessions."""

    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    """Seconds a request for the user waits while no connection is attached."""

    skills_loading: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    """Discovery of the client's workspace skills; the first turn waits for it."""

    mcp_providers: list[MCPResourceProvider] = field(default_factory=list, init=False)
    """The client's MCP servers (``mcp_servers``) connected for this session only."""

    mcp_errors: dict[str, str] = field(default_factory=dict, init=False)
    """Client MCP servers that failed to connect (name -> error)."""

    _own_mcp_connections: SharedMCPConnections | None = field(default=None, init=False, repr=False)

    _acp_mcp_transports: dict[str, AcpMcpTransport] = field(
        default_factory=dict, init=False, repr=False
    )
    """Connections to the client's MCP-over-ACP servers (``"type": "acp"``), by name."""

    _commands_changed: bool = field(default=False, init=False, repr=False)
    """The agent's commands changed since the last update was sent."""

    token_totals: TokenTotals = field(default_factory=TokenTotals, init=False, repr=False)
    """Tokens of this session's turns so far (reported as ``cumulativeUsage``)."""

    _suppress_state_updates: bool = field(default=False, init=False, repr=False)

    def __post_init__(self, acp_agent: AgentPoolACPAgent | None) -> None:  # noqa: PLR0915
        """Initialize session state and set up providers."""
        self.mcp_servers = self.mcp_servers or []
        self.log = logger.bind(session_id=self.session_id)
        self._task_lock = asyncio.Lock()
        self._cancelled = False
        self.last_usage: v2.Usage | None = None
        self.total_cost = Decimal(0)  # Cumulative cost of this session's turns
        self.background_tasks: dict[str, str] = {}  # Running background tasks (ID -> description)
        self.delivery = SessionDeliveryQueue(self.session_id)
        """The running turn and the prompts waiting to steer it or to follow it."""
        self.tasks = TaskManager()
        """The session's turns and setup work: they outlive the connection."""
        self.turn_buffer = TurnBuffer()
        self.requests = ClientRequests(timeout=self.request_timeout, on_lost=self._connection_lost)
        self._waiting: dict[str, int] = {}
        """Requests waiting for the user, per session (this one or a child)."""
        self._viewers: dict[AgentPoolACPAgent, Viewer] = {}
        """The attached connections, in the order they attached."""
        self._leaving: dict[AgentPoolACPAgent, asyncio.Task[None]] = {}
        """Connections that left, until their outbox has written the last updates."""
        self._url_elicitations: dict[str, AgentPoolACPAgent] = {}
        """Accepted URL elicitations (by ID) and the connection whose user accepted."""
        self.closed = False
        if acp_agent is not None:
            self._join(acp_agent, self.mcp_servers).confirmed = True
        debug = acp_agent is not None and acp_agent.debug_commands
        commands = get_all_commands(debug=debug)
        self.command_store = CommandStore(commands=commands)
        self.command_store._initialize_sync()
        self._update_callbacks: list[Callable[[], None]] = []
        self._commands_update: asyncio.Task[None] | None = None
        self.rules_loading: asyncio.Task[str | None] | None = None
        """Reading of the AGENTS.md / CLAUDE.md rules; the first turn waits for it."""
        self.workspace_skills = WorkspaceSkillsProvider(owner=self.session_id)
        """Skills of the client's workspace roots, for this session only."""
        self.staged = StagedContent()
        """Context for this session's next prompt. Kept here, not on the agent: sessions
        may share an agent instance, and its staged content goes to whichever turn is next."""
        # Inject Zed-specific instructions if client is Zed
        if self.client_info and self.client_info.name and "zed" in self.client_info.name.lower():
            self.staged.add_text(ZED_CLIENT_PROMPT)
        if self.system_prompt and not self.agent.capabilities.session_instructions:
            # The others get it with the session's instructions (see `environment`)
            self.staged.add_text(self.system_prompt)
        self.output = V2SessionOutput(self)
        self.realtime = SessionRealtime(self)
        """The voice call in progress, if one is."""
        self._agent_turn: V2TurnOutput | None = None
        """Output of the running turn if the agent's backend started it (None: a prompt's)."""
        self._agent_turn_name = self.agent.name
        """The agent whose turn that is (the session may have switched to another)."""
        self._own_turn_beside = False
        """Whether such a turn is shown beside a prompt's, which waits for its end."""
        self._turn_over = asyncio.Event()
        """Not set from the start of a prompt's agent run until the turn has ended here."""
        self._turn_over.set()
        self.input_provider = ACPInputProvider(self)
        self.env: ExecutionEnvironment = LocalExecutionEnvironment(cwd=self.cwd)
        self.fs = self.env.get_fs()
        self._listen_to_agents()
        self._watch_agent_commands(self.agent, watch=True)
        self.log.info("Created ACP session", current_agent=self.agent.name)

    def _listen_to_agents(self) -> None:
        """Get the permission requests, changes and background events of the pool's agents."""
        # The agents run this session's turns in its environment (see `environment`)
        for agent in self.agent_pool.all_agents.values():
            if isinstance(agent, ACPAgent):

                async def permission_callback(
                    params: v2.RequestPermissionRequest,
                ) -> v2.RequestPermissionResponse:
                    self.log.debug("Forwarding permission request", request=params)
                    forwarded = params.model_copy(update={"session_id": self.session_id})
                    response = await self.request_permission(forwarded)
                    self.log.debug("Permission response received", response=response)
                    return response

                agent.set_permission_callback(permission_callback, session_id=self.session_id)

            # Subscribe to state change signal for all agents
            agent.state_updated.connect(self._on_state_updated)
            agent.background_event.connect(self._on_background_event)

    # --- The attached connections (``MULTI_CLIENT.md``, ``DETACHED_SESSIONS.md``) ----

    @property
    def connections(self) -> tuple[AgentPoolACPAgent, ...]:
        """The attached connections, in the order they attached (none while detached)."""
        return tuple(self._viewers)

    def viewer(self, handler: AgentPoolACPAgent) -> Viewer | None:
        """``handler``'s attachment to the session."""
        return self._viewers.get(handler)

    def is_attached(self, handler: AgentPoolACPAgent) -> bool:
        """Whether the session is active on ``handler``'s connection."""
        return handler in self._viewers

    async def send_update(
        self,
        update: v2.SessionUpdate,
        *,
        session_id: str | None = None,
        only: AgentPoolACPAgent | None = None,
    ) -> None:
        """Send a v2 ``session/update`` of this session (or of one of its child sessions).

        It goes into the running turn's buffer (but this session's own state: an
        attaching connection gets the current one) and to every attached connection,
        without waiting for the writes (see ``Outbox``). With ``only``: to that
        connection alone, about its attaching or leaving (nothing to replay).
        """
        notification = v2.UpdateSessionNotification(
            session_id=session_id or self.session_id, update=update
        )
        if only is not None:
            if (viewer := self._viewers.get(only)) is not None:
                self._send_to(viewer, notification)
            return
        if notification.session_id != self.session_id or not isinstance(update, _STATE_UPDATES):
            self.turn_buffer.add(notification)
        for viewer in self._viewers.values():
            self._send_to(viewer, notification)

    def _send_to(self, viewer: Viewer, notification: v2.UpdateSessionNotification) -> None:
        """Queue an update for one connection, unless its client can't show it."""
        handler, update = viewer.handler, notification.update
        if isinstance(update, v2.PromptSuggestionsUpdate) and not _shows_prompt_suggestions(
            handler
        ):
            return
        viewer.outbox.put(functools.partial(handler.send_update, notification.session_id, update))

    async def flushed(self, handler: AgentPoolACPAgent) -> None:
        """Wait until ``handler`` has what was sent so far: a response follows its updates."""
        if (viewer := self._viewers.get(handler)) is not None:
            with contextlib.suppress(ConnectionError):
                await viewer.outbox.written()

    async def _written(self, handler: AgentPoolACPAgent) -> None:
        """Before a request to ``handler``: the updates before it are written.

        Raises:
            ConnectionError: They can't be, ``handler`` is no longer attached
        """
        if (viewer := self._viewers.get(handler)) is None:
            raise ConnectionError("The connection is no longer attached")
        await viewer.outbox.written()

    async def attach(
        self,
        handler: AgentPoolACPAgent,
        *,
        replay: bool = False,
        mcp_servers: Sequence[v2.McpServer] = (),
    ) -> None:
        """Attach ``handler``'s connection: it gets what it missed, then the live updates.

        With ``replay``: the finished turns from the history, the running turn's updates
        so far, ``replay_complete``. Then the current ``state_update`` and the requests
        waiting for the user. The connections attached already stay and notice nothing.
        Returns once that is written (the response to the request that attaches comes
        after it).

        Args:
            handler: The connection attaching
            replay: Whether to replay the conversation (``replayFrom``)
            mcp_servers: The client's MCP servers; the MCP-over-ACP ones the session uses
                (by name) are reached over this connection from now on

        Raises:
            SessionClosedError: The session closed meanwhile
            ConnectionError: ``handler``'s connection is gone
        """
        if replay:
            await self._refresh_history()
        history = await self.history() if replay else None
        # Nothing awaits from here on: the turn can't move in between, so the history, the
        # buffer and the state fit together, and every later update follows them
        if self.closed or (
            self.manager is not None and self.manager.get_session(self.session_id) is not self
        ):
            raise SessionClosedError(self.session_id)
        if handler.closed is True:  # Its disconnect has detached it from the others already
            raise ConnectionError("The connection went away")
        updates: list[v2.UpdateSessionNotification] = []

        def own(update: v2.SessionUpdate) -> v2.UpdateSessionNotification:
            return v2.UpdateSessionNotification(session_id=self.session_id, update=update)

        if history is not None:
            finished = list(history.chat_messages)
            if (mark := self.turn_buffer.history_mark) is not None:
                finished = finished[:mark]  # The running turn is in the buffer
            replayed = [own(update) for update in history_to_session_updates(finished)]
            updates += whole_first([*replayed, *self.turn_buffer.entries])
            updates.append(own(v2.ReplayComplete()))
        updates.append(own(self.current_state()))
        viewer = self._join(handler, mcp_servers)
        for notification in updates:
            self._send_to(viewer, notification)
        written = viewer.outbox.written()
        self._route_acp_mcp_servers()
        self.log.info("Attached a connection", replay=replay, connections=len(self._viewers))
        with contextlib.suppress(ConnectionError):  # Then it is detached again already
            await written

    def _join(
        self, handler: AgentPoolACPAgent, mcp_servers: Sequence[v2.McpServer] | None
    ) -> Viewer:
        """Add ``handler`` to the attached connections (again: it moves to the end).

        The requests waiting for the user go out to it once what is queued until then
        is written: the state comes first.
        """
        offered = {s.name: s.server_id for s in mcp_servers or () if isinstance(s, v2.McpServerAcp)}
        if (viewer := self._viewers.pop(handler, None)) is None:
            # Back at once after leaving: the end of its last stay is written first
            left = self._leaving.get(handler)
            viewer = Viewer(handler, on_lost=self._connection_lost, after=left)
        viewer.acp_mcp_servers = offered
        self._viewers[handler] = viewer
        self.requests.attached(handler)
        return viewer

    def _route_acp_mcp_servers(self) -> None:
        """Reach each MCP-over-ACP server over the connection that offered it last.

        The last one, since a client that reconnects offers its servers again while its
        old connection may still look open. With none left, its requests fail.
        """
        for name, transport in self._acp_mcp_transports.items():
            for viewer in reversed(self._viewers.values()):
                if (server_id := viewer.acp_mcp_servers.get(name)) is not None:
                    handler = viewer.handler
                    transport.attach(handler.mcp_caller, handler.conn.connection, server_id)
                    break
            else:
                transport.detach()

    def detach(self, handler: AgentPoolACPAgent) -> None:
        """Detach ``handler``'s connection, if attached: the session goes on without it."""
        if (viewer := self._viewers.get(handler)) is not None:
            self._remove(viewer)
            viewer.outbox.close()

    async def leave(
        self, handler: AgentPoolACPAgent, prompts: Collection[PendingPrompt] = ()
    ) -> None:
        """Detach ``handler``'s connection at its client's wish (``session/close``).

        For this client the session's work ends here: it gets what was sent so far and a
        cancelled ``idle`` if a turn runs, its requests are withdrawn, then nothing more.
        Its ``prompts`` that are not inserted yet are withdrawn too.
        """
        if (viewer := self._viewers.get(handler)) is None:
            return
        withdrawals = self._remove(viewer)
        if self.delivery.turn_running:
            idle = v2.IdleStateSessionUpdate(stop_reason="cancelled")
            self._send_to(
                viewer, v2.UpdateSessionNotification(session_id=self.session_id, update=idle)
            )
        written = viewer.outbox.end()
        self._leaving[handler] = viewer.outbox.task
        viewer.outbox.task.add_done_callback(functools.partial(self._left, handler))
        # First: until it awaits, no turn can start with one of the prompts
        await self.delivery.withdraw(prompts)
        with contextlib.suppress(ConnectionError):
            await written
        if withdrawals:
            await asyncio.wait(withdrawals)

    def _left(self, handler: AgentPoolACPAgent, task: asyncio.Task[None]) -> None:
        if self._leaving.get(handler) is task:
            del self._leaving[handler]

    def _remove(self, viewer: Viewer) -> list[asyncio.Task[None]]:
        """Forget an attached connection.

        Returns:
            The withdrawals of the requests it was asked (see ``ClientRequests.detached``)
        """
        del self._viewers[viewer.handler]
        withdrawals = self.requests.detached(viewer.handler)
        if self.realtime.active and not self.closed:
            self.tasks.create_task(
                self.realtime.caller_left(viewer.handler), name="acp-realtime-caller-left"
            )
        self._route_acp_mcp_servers()
        self.log.info("Detached a connection", connections=len(self._viewers))
        return withdrawals

    def _connection_lost(self, handler: AgentPoolACPAgent) -> None:
        """A write to ``handler`` failed or stalled: detach it (its disconnect may not come)."""
        self.detach(handler)
        if self.manager is not None:
            self.manager.session_idle(self)

    async def history(self) -> MessageHistory:
        """The conversation of this session (finished turns only)."""
        pool_session = await self.pool_session()
        return pool_session.history if pool_session is not None else self.agent.conversation

    async def _refresh_history(self) -> None:
        """Bring the history up to date with turns other clients of the backend ran."""
        if self.delivery.turn_running:
            return
        with self.agent.use_session(await self.pool_session()):
            await self.agent.refresh_history(is_idle=lambda: not self.delivery.turn_running)

    def current_background(self, session_id: str) -> Any:
        """Current background subagents of ``session_id`` (``MISSING`` when none)."""
        background = self.subagents.background_of(session_id)
        return background if background else MISSING

    @property
    def requires_action(self) -> bool:
        """Whether a request of this session's own waits for the user."""
        return bool(self._waiting.get(self.session_id))

    def current_state(self) -> v2.StateSessionUpdate:
        """The session's state now, for a connection that attaches."""
        background = self.current_background(self.session_id)
        if self.requires_action:
            return v2.RequiresActionStateSessionUpdate(background=background)
        if self.delivery.turn_running:
            return v2.RunningStateSessionUpdate(background=background)
        return v2.IdleStateSessionUpdate(background=background)

    async def send_state(self, session_id: str, state: v2.StateSessionUpdate) -> None:
        """Send ``state`` of this session or a child (mirrored on the child's parent)."""
        await self.send_update(state, session_id=session_id)
        if (child := self.subagents.child(session_id)) is not None:
            mirror = v2.SubagentUpdate(session_id=child.session_id, state=_association_state(state))
            await self.send_update(mirror, session_id=child.parent_id)

    async def notify_background_changed(self, session_id: str) -> None:
        """Send a fresh ``state_update`` reflecting the session's changed background work."""
        if session_id != self.session_id:
            return
        background: Sequence[v2.BackgroundWork] = self.subagents.background_of(session_id)
        if self.requires_action:
            state: v2.StateSessionUpdate = v2.RequiresActionStateSessionUpdate(
                background=background
            )
        elif self.delivery.turn_running:
            state = v2.RunningStateSessionUpdate(background=background)
        else:
            state = v2.IdleStateSessionUpdate(background=background)
        await self.send_state(session_id, state)

    # --- Requests for the user ------------------------------------------------------

    @asynccontextmanager
    async def _awaiting_user(self, session_id: str | None) -> AsyncGenerator[None]:
        """The session ``requires_action`` while its first to last request waits for the user.

        ``running`` again once none waits: the request came from the session's turn.
        Steers that arrived during ``requires_action`` are dispatched once work resumes.
        """
        if session_id is None:
            yield
            return
        self._waiting[session_id] = self._waiting.get(session_id, 0) + 1
        try:  # Counted down however it ends
            if self._waiting[session_id] == 1:
                await self.send_state(
                    session_id,
                    v2.RequiresActionStateSessionUpdate(
                        background=self.current_background(session_id)
                    ),
                )
            yield
        finally:
            self._waiting[session_id] -= 1
            if not self._waiting[session_id]:
                del self._waiting[session_id]
                await self.send_state(
                    session_id,
                    v2.RunningStateSessionUpdate(background=self.current_background(session_id)),
                )
                if session_id == self.session_id:
                    await self.dispatch_waiting_steers()

    async def request_permission(
        self,
        params: v2.RequestPermissionRequest,
        *,
        refusal: v2.RequestPermissionResponse | None = None,
    ) -> v2.RequestPermissionResponse:
        """Ask the user for permission (``requires_action`` meanwhile).

        A child's tool call is asked under the child session. Every attached connection
        is asked, and the ones attaching later; the first answer counts. The request
        outlives them: unanswered while detached for ``request_timeout``, it is answered
        with ``refusal`` (default: the reject option, else ``cancelled``).
        """
        owner = self.subagents.session_of_tool_call(
            _permission_tool_call_id(params), params.session_id
        )
        if owner != params.session_id:
            params = params.model_copy(update={"session_id": owner})
        request = params

        async def ask(handler: AgentPoolACPAgent) -> v2.RequestPermissionResponse:
            await self._written(handler)  # After the requires_action it sees first
            return await handler.request_permission(request)

        async with self._awaiting_user(request.session_id):
            return await self.requests.ask(ask, refusal=refusal or _refusal(request))

    async def create_elicitation(
        self,
        params: v2.CreateElicitationRequest | None,
        *,
        fallback: ElicitationFallback | None = None,
    ) -> v2.CreateElicitationResponse:
        """Ask the user for structured input (``requires_action`` meanwhile).

        Like :meth:`request_permission`, but clients differ in what they can show: each
        gets the elicitation if it supports its mode, else ``fallback``. Declined if no
        attached client can show either, or unanswered.

        Args:
            params: The elicitation (None: ACP can't express it, only ``fallback`` can)
            fallback: The same question as a permission request
        """
        session_id = self.session_id
        if isinstance(params, v2.FormElicitationRequest | v2.UrlElicitationRequest):
            tool_call_id = params.tool_call_id if v2.is_set(params.tool_call_id) else None
            session_id = self.subagents.session_of_tool_call(tool_call_id, self.session_id)
            if session_id != self.session_id:
                params = params.model_copy(update={"session_id": session_id})
        request = params
        decline: v2.CreateElicitationResponse = v2.DeclineElicitationResponse()

        def shows(handler: AgentPoolACPAgent) -> bool:
            return request is not None and _shows_elicitation(handler, request)

        if fallback is None and self._viewers and not any(map(shows, self._viewers)):
            return decline  # Nobody to ask: no `requires_action` in between

        async def ask(
            handler: AgentPoolACPAgent,
        ) -> tuple[AgentPoolACPAgent | None, v2.CreateElicitationResponse]:
            await self._written(handler)  # After the requires_action it sees first
            if request is not None and shows(handler):
                return handler, await handler.create_elicitation(request)
            assert fallback is not None  # See `can_ask`
            question = fallback.request.model_copy(update={"session_id": session_id})
            return handler, fallback.answer(await handler.request_permission(question))

        async with self._awaiting_user(session_id):
            answered_by, response = await self.requests.ask(
                ask,
                refusal=(None, decline),
                can_ask=lambda handler: fallback is not None or shows(handler),
            )
        if (
            answered_by is not None
            and isinstance(request, v2.UrlElicitationRequest)
            and isinstance(response, v2.AcceptElicitationResponse)
        ):
            self._url_elicitations[request.elicitation_id] = answered_by
        return response

    async def complete_elicitation(self, params: v2.CompleteElicitationNotification) -> None:
        """Report completion of an accepted URL elicitation to the client that accepted it.

        If its connection is gone, to every attached one: the client may be back on
        another connection, and the others ignore an ID they don't know.
        """
        accepted_by = self._url_elicitations.pop(params.elicitation_id, None)
        viewer = self._viewers.get(accepted_by) if accepted_by is not None else None
        for receiver in [viewer] if viewer is not None else list(self._viewers.values()):
            receiver.outbox.put(functools.partial(receiver.handler.complete_elicitation, params))

    # --- Turns ----------------------------------------------------------------------

    def begin_turn(self) -> None:
        """Claim the turn slot (synchronously, before any await) and buffer its updates."""
        self.delivery.turn_running = True
        self.turn_buffer.start()

    def abandon_turn(self) -> None:
        """The claimed turn did not start: the prompts that came meanwhile go on without it."""
        self.turn_buffer.stop()
        self._cancelled = False  # A cancel meant the abandoned turn, not the next one
        # They found the session busy and wait for its turn: theirs comes now
        if batch := self.delivery.pop_next_turn_batch():  # Else not running any more
            self.turn_buffer.start()
            self.tasks.create_task(self._run_turns(batch=batch), name="acp-turn-queued")
        elif self.manager is not None:
            self.manager.session_idle(self)

    def start_waiting_turns(self) -> None:
        """Start a turn for prompts that wait while none runs.

        A steer handed to the backend while the turn ended (``turn/steer`` over the wire)
        comes back after the turn loop picked its last batch: no turn would take it.
        """
        if self.closed or self.delivery.turn_running:
            return
        if batch := self.delivery.pop_next_turn_batch():
            self.begin_turn()
            self.tasks.create_task(self._run_turns(batch=batch), name="acp-turn-waiting")

    def start_turns(self, contents: Sequence[Any], *, user_message_id: str) -> None:
        """Run the claimed turn, then the prompts that wait for it, in the background."""
        coro = self._run_turns(contents, user_message_id=user_message_id)
        self.tasks.create_task(coro, name=f"acp-turn-{user_message_id[:8]}")

    async def _run_turns(
        self,
        contents: Sequence[Any] = (),
        *,
        user_message_id: str | None = None,
        batch: Sequence[PendingPrompt] = (),
    ) -> None:
        """Run one turn, report ``idle``, then start any waiting steers or queued prompts.

        The first turn is ``contents`` (inserted already), or ``batch`` (to insert).
        """
        queue = self.delivery
        current_contents: Sequence[Any] = contents
        current_user_msg_id: str | None = user_message_id
        try:
            if batch:
                current_contents, current_user_msg_id = await self._insert(batch)
            while True:
                await self.send_state(
                    self.session_id,
                    v2.RunningStateSessionUpdate(
                        background=self.current_background(self.session_id)
                    ),
                )
                self.output.new_turn(keep_background=self._own_turn_beside)
                try:
                    # The turn's messages join the history before it ends
                    self.turn_buffer.history_mark = len((await self.history()).chat_messages)
                    outcome = await self.run_turn(
                        current_contents,
                        self.output.turn(),
                        user_message_id=current_user_msg_id,
                    )
                except Exception as exc:  # Ends foreground work: clients wait for idle
                    self.log.exception("Turn failed outside the agent run")
                    outcome = TurnFailed(error=exc)
                batch = await self._end_turn(outcome)
                if not batch:
                    break
                self.turn_buffer.start()
                current_contents, current_user_msg_id = await self._insert(batch)
        finally:
            self._cancelled = False
            self.turn_buffer.stop()
            queue.agent_streaming = False
            queue.turn_running = False
            self._turn_over.set()
            if self.manager is not None:
                self.manager.session_idle(self)

    async def _end_turn(self, outcome: TurnOutcome) -> list[PendingPrompt]:
        """Report the end of the running turn; returns the prompts of the next one.

        Without any, the session has no turn running from then on.
        """
        self._cancelled = False  # A cancel from now on is for the next turn
        self.turn_buffer.stop()  # Stored: a replay finds the turn in the history
        self.delivery.reclaim_uninserted_steers()
        await self.send_state(
            self.session_id,
            idle_state(outcome, self, background=self.current_background(self.session_id)),
        )
        # Pick next turn synchronously: all waiting steers together, else one queued
        batch = self.delivery.pop_next_turn_batch()
        self._turn_over.set()
        return batch

    async def _on_own_turn_event(self, event: RichAgentStreamEvent[Any]) -> None:
        """Show a turn the agent's backend started itself, as the session's turn.

        It takes the turn slot like a prompt's: prompts steer it or wait for its end, a
        cancel interrupts it, a client that attaches gets what it missed. If a prompt's turn
        has the slot already (it waits for this one to end), its events go beside that.
        """
        if isinstance(event, RunStartedEvent) and self._agent_turn is None:
            await self._turn_over.wait()  # The last turn's end is reported first
            if not self.delivery.turn_running and not self.closed:
                await self._begin_own_turn()
        if (turn := self._agent_turn) is None:
            if isinstance(event, RunStartedEvent):
                self._own_turn_beside = True
            elif isinstance(event, StreamCompleteEvent):
                self._own_turn_beside = False
            await self.output.background_event(event)
            return
        try:
            await turn.event(event)
        finally:
            if isinstance(event, StreamCompleteEvent):  # The slot is given back in any case
                await self._finish_own_turn(turn, event)

    async def _begin_own_turn(self) -> None:
        self.begin_turn()
        self._agent_turn = turn = self.output.turn()
        self._agent_turn_name = self.agent.name
        try:
            await self.send_state(
                self.session_id,
                v2.RunningStateSessionUpdate(background=self.current_background(self.session_id)),
            )
            self.output.new_turn()
            self.turn_buffer.history_mark = len((await self.history()).chat_messages)
            await turn.start()
        except Exception as exc:  # It goes on, shown beside the session's turns
            self.log.exception("Failed to show a turn the agent's backend started")
            await self._release_own_turn(TurnFailed(error=exc))

    async def _finish_own_turn(self, turn: V2TurnOutput, event: StreamCompleteEvent[Any]) -> None:
        # Without a turn it was cut off
        outcome = event.turn.outcome if event.turn is not None else TurnCancelled()
        try:
            await turn.finish(outcome)
        finally:
            await self._release_own_turn(outcome)

    async def _release_own_turn(self, outcome: TurnOutcome) -> None:
        """End the turn slot of a turn the backend started; prompts that wait go on."""
        self._agent_turn = None
        if batch := await self._end_turn(outcome):
            self.turn_buffer.start()
            self.tasks.create_task(self._run_turns(batch=batch), name="acp-turn-queued")
        elif self.manager is not None:
            self.manager.session_idle(self)

    async def _insert(self, batch: Sequence[PendingPrompt]) -> tuple[list[Any], str | None]:
        """Insert the prompts of the next turn: its content and user message ID.

        If the insertion stops (the session closes while a prompt's record is written, or
        the write fails), the turn won't run: every prompt of the batch is dropped, so
        each ``session/prompt`` gets its answer instead of waiting forever.
        """
        try:
            for pending in batch:
                await self.delivery.commit_insert(pending, self.send_update)
        except BaseException:
            self.delivery.drop(batch)
            raise
        contents = [c for p in batch for c in p.contents]
        return contents, batch[0].message_id if len(batch) == 1 else None

    async def on_agent_streaming(self) -> None:
        """Mark the agent stream live and dispatch any steers waiting for it."""
        self._turn_over.clear()
        self.delivery.agent_streaming = True
        await self.delivery.dispatch_waiting_steers(
            self, self.send_update, requires_action=self.requires_action
        )

    async def dispatch_waiting_steers(self) -> None:
        """Try forwarding any waiting steers once the backend's turn is ready to accept them."""
        if not self.delivery.waiting_steers:
            return
        await self.delivery.dispatch_waiting_steers(
            self, self.send_update, requires_action=self.requires_action
        )

    async def on_steer_inserted(self, steer_id: str) -> None:
        """Emit ``user_message`` and resolve the waiting ``session/prompt`` at its safe point."""
        await self.delivery.on_steer_inserted(steer_id, self.send_update)

    def _watch_agent_commands(self, agent: BaseAgent[Any, Any], *, watch: bool) -> None:
        """Follow (or stop following) the commands of the session's agent.

        The agent's commands can change at any time, e.g. Claude Code's once an MCP server
        with prompts has connected.
        """
        events = agent.command_store.command_events
        for signal in (events.added, events.removed, events.changed):
            if watch:
                signal.connect(self._on_agent_commands_changed)
            else:
                signal.disconnect(self._on_agent_commands_changed)

    def _on_agent_commands_changed(self, *_: object) -> None:
        self._commands_changed = True
        if self._commands_update is not None and not self._commands_update.done():
            return  # The update being sent goes on with this change
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # Changed outside of the event loop: the next update has it
            return
        self._commands_update = loop.create_task(self._send_commands_after_changes())

    async def _send_commands_after_changes(self) -> None:
        """Send the commands until no change came in while an update was sent."""
        while self._commands_changed:
            await asyncio.sleep(0)  # A batch of changes (e.g. all CLI commands): one update
            self._commands_changed = False
            await self.send_available_commands_update()

    def _command_store_for(self, name: str) -> CommandStore | None:
        """The store that runs command ``name`` (None: it goes to the agent as the prompt).

        The session's own commands come first, then the agent's, except those the agent's
        backend runs itself (see ``BaseAgent.is_backend_command``).
        """
        if self.command_store.get_command(name) is not None:
            return self.command_store
        agent_store = self.agent.command_store
        if agent_store.get_command(name) is not None and not self.agent.is_backend_command(name):
            return agent_store
        return None

    async def _on_background_event(self, background: BaseAgent.BackgroundEvent) -> None:
        """Forward an agent event produced between turns (e.g. a task finishing).

        Only this session's events count.
        """
        if background.session_id != self.session_id:
            return
        try:
            running = self._agent_turn is not None
            agent_name = self._agent_turn_name if running else self.agent.name
            if background.own_turn and background.agent_name == agent_name:
                await self._on_own_turn_event(background.event)
                return
            await self.output.background_event(background.event)
        except Exception:
            self.log.exception("Failed to forward background event")

    async def _on_state_updated(self, state: AgentStateChange) -> None:
        """Forward an agent's changed mode, model, config option or commands.

        A config option of another session (on an agent shared by sessions) is not ours.
        """
        if self._suppress_state_updates:
            return
        if isinstance(state, ConfigOptionChanged) and state.session_id not in (
            None,
            self.session_id,
        ):
            return
        await self.output.state_changed(state)

    async def run_command(
        self, command: str, args: Sequence[str], *, cwd: str | None = None
    ) -> tuple[str, int | None]:
        """Run a program in this session's execution environment.

        Args:
            command: Program to run
            args: Its arguments
            cwd: Working directory; the session's when omitted

        Returns:
            The combined output and the exit code (None if the program did not run)
        """
        directory = cwd or self.cwd
        if sys.platform == "win32" and isinstance(self.env, LocalExecutionEnvironment):
            line = f'cd /d "{directory}" && {subprocess.list2cmdline([command, *args])}'
        else:
            line = f"cd {shlex.quote(directory)} && {shlex.join([command, *args])}"
        result = await self.env.execute_command(line)
        return (result.stdout or "") + (result.stderr or ""), result.exit_code

    async def initialize(self) -> None:
        """Initialize async resources. Must be called after construction."""
        await self.env.__aenter__()

    @property
    def mcp_connections(self) -> SharedMCPConnections:
        """Where the client's MCP servers are connected: shared by the manager's sessions."""
        if self.manager is not None:
            return self.manager.client_mcp
        if self._own_mcp_connections is None:
            self._own_mcp_connections = SharedMCPConnections()
        return self._own_mcp_connections

    async def initialize_mcp_servers(self) -> None:
        """Connect the client's MCP servers for this session (concurrently).

        They belong to the session, not to the agent other sessions share: their
        tools, prompts and resources only show up in this session's turns (see
        ``environment``). Sessions asking for the same server share its connection.
        A server that fails is logged and left out.
        """
        if not self.mcp_servers:
            return
        self.log.info("Initializing MCP servers", server_count=len(self.mcp_servers))
        configs = [convert_acp_mcp_server_to_config(server) for server in self.mcp_servers]

        async def connect(cfg: AnyMCPServerConfig) -> None:
            name = cfg.name or cfg.client_id
            try:
                if isinstance(cfg, AcpMCPServerConfig):
                    provider = await self._connect_acp_mcp_server(cfg)
                else:
                    provider = await self.mcp_connections.acquire(cfg)
            except Exception as e:
                self.mcp_errors[name] = str(e.__cause__ or e)
                self.log.exception("Failed to set up MCP server", server_name=name)
                return
            self.mcp_providers.append(provider)
            self.log.info("Added MCP server", server_name=name)

        async with asyncio.TaskGroup() as group:
            unique = {SharedMCPConnections.key(cfg): cfg for cfg in configs}  # Each once
            for cfg in unique.values():
                group.create_task(connect(cfg))

    async def _connect_acp_mcp_server(self, config: AcpMCPServerConfig) -> MCPResourceProvider:
        """Connect an MCP server the client provides over this session's ACP connection.

        It belongs to this session (its requests name it), so it is not shared. Its
        requests wait until ``open_acp_mcp_servers``.
        """
        from agentpool.resource_providers.mcp_provider import MCPResourceProvider

        name = config.name or config.client_id
        viewers = reversed(self._viewers.values())
        if (
            handler := next((v.handler for v in viewers if name in v.acp_mcp_servers), None)
        ) is None:
            msg = "No connection serves the client's MCP servers"
            raise RuntimeError(msg)

        async def resolve_session(tool_call_id: str | None) -> str:
            if (subagent := current_subagent_run()) is not None:
                child_id = await self.subagents.wait_for_child(self.session_id, subagent.key)
                if child_id is not None:
                    return child_id
            return self.subagents.session_of_tool_call(tool_call_id, self.session_id)

        transport = AcpMcpTransport(
            handler.mcp_caller,
            handler.conn.connection,
            config.server_id,
            self.session_id,
            resolve_session=resolve_session,
        )
        provider = MCPResourceProvider(
            server=config, name=f"session_mcp_{name}", transport=transport
        )
        await provider.__aenter__()
        self._acp_mcp_transports[name] = transport
        return provider

    def open_acp_mcp_servers(self) -> None:
        """Let requests to the client's MCP-over-ACP servers go out: it knows the session."""
        for transport in self._acp_mcp_transports.values():
            transport.open()

    async def _release_mcp_servers(self) -> None:
        providers, self.mcp_providers = self.mcp_providers, []
        self._acp_mcp_transports.clear()
        for provider in providers:
            try:
                if isinstance(provider.server, AcpMCPServerConfig):
                    await provider.__aexit__(None, None, None)  # Its own, not shared
                else:
                    await self.mcp_connections.release(provider)
            except Exception:
                self.log.exception("Failed to release MCP server", server=provider.name)
        if self._own_mcp_connections is not None:
            await self._own_mcp_connections.close()

    @property
    def client_skill_dirs(self) -> list[str]:
        """Client-side skill directories under every workspace root.

        Both ``.claude/skills`` and the cross-client ``.agents/skills`` convention
        are scanned. The roots are the session cwd and the client's
        ``additionalDirectories``, which ACP requires to be absolute paths.
        """
        roots = (
            [self.cwd, *self.additional_directories] if self.cwd else self.additional_directories
        )
        return [
            f"{root.rstrip('/')}/{subdir}"
            for root in dict.fromkeys(roots)
            for subdir in (".claude/skills", ".agents/skills")
        ]

    async def init_client_skills(self) -> None:
        """Discover and load skills from the workspace roots on this host.

        They belong to this session (``workspace_skills``), not the pool:
        sessions of other workspaces don't see them.
        """
        skills = self.workspace_skills
        for skills_dir in self.client_skill_dirs:
            try:
                await skills.add_skills_directory(skills_dir)
            except Exception:
                self.log.exception("Failed to discover client-side skills", path=skills_dir)
        skill_count = len(await skills.get_skills())
        self.log.info("Collected client-side skills", skill_count=skill_count)

    @property
    def agent_pool(self) -> AgentPool[Any]:
        """Get the agent pool from the current agent."""
        pool = self.agent.agent_pool
        if pool is None:
            msg = "Agent has no associated pool"
            raise RuntimeError(msg)
        return pool

    @property
    def environment(self) -> SessionEnvironment:
        """Where this session's turns run, and what agents should know.

        Agents are shared by sessions: the session makes it current while it acts
        (``use_session_environment``), instead of setting it on them.
        """
        providers = (*self.mcp_providers, self.workspace_skills)  # This session's own
        return SessionEnvironment(
            env=self.env, instructions=self.get_cwd_context(), providers=providers
        )

    def get_cwd_context(self) -> str:
        """Get workspace and client instructions context for prompts."""
        parts = [f"Working directory: {self.cwd}"] if self.cwd else []
        if self.additional_directories:
            parts.append("Additional workspace roots: " + ", ".join(self.additional_directories))
        if self.system_prompt:
            parts.append(self.system_prompt)
        return "\n\n".join(parts)

    @property
    def supports_prompt_suggestions(self) -> bool:
        """Whether an attached client renders ``prompt_suggestions_update`` session updates."""
        return any(_shows_prompt_suggestions(handler) for handler in self._viewers)

    async def apply_initial_config_options(
        self, options: Sequence[v2.InitialSessionConfigOption]
    ) -> None:
        """Apply config option values the client sent on session setup."""
        self._suppress_state_updates = True
        try:
            for option in options:
                match option:
                    case v2.InitialConfigOptionId(config_id=config_id, value=value):
                        try:
                            await self.set_mode(value, category_id=config_id)
                        except Exception:
                            self.log.exception(
                                "Failed to apply initial config option", option=option
                            )
                    case v2.InitialConfigOptionBoolean(config_id=config_id, value=flag):
                        try:
                            await self.set_mode(str(flag).lower(), category_id=config_id)
                        except Exception:
                            self.log.exception(
                                "Failed to apply initial config option", option=option
                            )
                    case v2.InitialConfigOptionUnknown():
                        self.log.warning("Unknown initial config option kind", option=option)
                    case _ as unreachable:
                        assert_never(unreachable)
        finally:
            self._suppress_state_updates = False

    async def config_options(self) -> list[v2.SessionConfigOption]:
        """The agent's config options as this session sees them (see :meth:`set_mode`)."""
        from agentpool_server.acp_server.acp_agent import get_session_config_options

        with self.agent.use_session(await self.pool_session()):
            return await get_session_config_options(self.agent)

    async def set_mode(self, value: str | bool, *, category_id: str) -> None:
        """Set a mode or config option of the agent for this session.

        A native agent keeps it per session (``SessionOverrides``), since sessions share
        the pool's agent instance; other agents keep one value for their native session.
        """
        with self.agent.use_session(await self.pool_session()):
            await self.agent.set_mode(value, category_id=category_id)

    async def switch_active_agent(self, agent_name: str) -> None:
        """Switch to a different agent in the pool.

        Args:
            agent_name: Name of the agent to switch to

        Raises:
            ValueError: If agent not found in pool
            RuntimeError: If the agent failed to start
        """
        agents = self.agent_pool.all_agents
        if agent_name not in agents:
            available = list(agents.keys())
            raise ValueError(f"Agent {agent_name!r} not found. Available: {available}")
        self.agent_pool.check_node(agent_name)  # One that failed to start can't be used
        old_agent_name = self.agent.name
        await self.realtime.stop()  # The user talks with the old one
        self._watch_agent_commands(self.agent, watch=False)
        self.agent = agents[agent_name]
        self._watch_agent_commands(self.agent, watch=True)
        if (pool_session := self.agent_pool.sessions.get(self.session_id)) is not None:
            pool_session.rebind_agent(agent_name, agent_type=self.agent.AGENT_TYPE)
        self.log.info("Switched agents", from_agent=old_agent_name, to_agent=agent_name)
        # Persist the agent switch via session manager
        if self.manager:
            await self.manager.update_session_agent(self.session_id, agent_name)
        await self.send_available_commands_update()

    async def cancel(self) -> None:
        """Cancel the current prompt turn.

        This actively interrupts the running agent by calling its interrupt() method,
        which handles protocol-specific cancellation (e.g., sending CancelSessionNotification
        for ACP agents, calling SDK interrupt for ClaudeCodeAgent, etc.).

        A turn claimed but not streaming yet (its slash commands, waiting for the rules
        or skills, its agent run starting) is cancelled too: the flag stays set until the
        turn ends, and the turn checks it before the agent runs. While idle, a cancel
        has no turn to stop and leaves the next one alone.
        """
        if self.delivery.turn_running:
            self._cancelled = True
        self.log.info("Session cancelled, interrupting agent")
        await self._interrupt_agent()

    async def _interrupt_agent(self) -> None:
        try:  # Actively interrupt the agent's stream (only this session's turn)
            await self.agent.interrupt(session_id=self.session_id)
        except Exception:
            self.log.exception("Failed to interrupt agent")

    def is_cancelled(self) -> bool:
        """Check if the session is cancelled."""
        return self._cancelled

    def convert_prompt(
        self, content_blocks: Sequence[v2.ContentBlock]
    ) -> list[UserContent | PathReference]:
        """The agent's content for the content blocks of a prompt."""
        fs = self.env.get_fs()
        contents = [from_acp_content(i, fs=fs) for i in content_blocks]
        self.log.debug("Converted content", content=contents)
        return contents

    @property
    def is_running(self) -> bool:
        """Whether a foreground prompt turn is currently executing on this session."""
        return self._task_lock.locked() or self._agent_turn is not None

    async def run_turn(
        self,
        contents: Sequence[UserContent | PathReference],
        output: TurnOutput,
        *,
        user_message_id: str | None = None,
    ) -> TurnOutcome:
        """Run one prompt turn: slash commands, then the agent.

        Turns run one at a time. Agent events go to ``output``, which also wraps up
        the turn (``TurnOutput.finish``) before the next one can start.

        Args:
            contents: The prompt's content
            output: Where the turn's events go
            user_message_id: Optional message ID for the turn's user prompt
        """
        from agentpool.turns import TurnRefused

        if not contents:
            self.log.warning("Empty prompt received")
            return TurnRefused(reason="empty prompt")
        commands, non_command_content = split_commands(
            contents, lambda name: self._command_store_for(name) is not None
        )
        async with self._task_lock:
            with use_session_environment(self.environment):  # Commands and turn: ours
                return await self._run_turn_locked(
                    commands, non_command_content, output, user_message_id=user_message_id
                )

    async def _run_turn_locked(
        self,
        commands: Sequence[str],
        non_command_content: Sequence[UserContent | PathReference],
        output: TurnOutput,
        *,
        user_message_id: str | None = None,
    ) -> TurnOutcome:
        """The commands, then the prompt of a turn (with the turn lock held).

        A ``session/cancel`` that came before the agent started ends the turn here.
        """
        for command in commands:
            async with self.agent.session_turn():  # Not during another session's turn
                if self._cancelled:
                    return TurnCancelled()
                self.log.info("Processing slash command", command=command)
                if (pool_session := await self.pool_session()) is None:
                    # One native session for all: it is this session's from here on, as for
                    # a prompt (a `/clear` deletes the stored messages of the bound one)
                    self.agent.bind_default_session(self.session_id)
                with self.agent.use_session(pool_session):
                    await self.execute_slash_command(command)
        if not non_command_content:
            return TurnCompleted()
        self.log.debug("Processing prompt", content_items=len(non_command_content))
        await self._wait_for_skills()
        await self._wait_for_rules()
        if self._cancelled:  # Before the agent runs: nothing of it to interrupt yet
            return TurnCancelled()
        if staged := await self.staged.consume_as_context():
            non_command_content = [*non_command_content, staged]
        await output.start()  # After the commands: they may switch model or agent
        outcome = await self._stream_agent(
            non_command_content, output, user_message_id=user_message_id
        )
        await output.finish(outcome)
        return outcome

    async def _wait_for_skills(self) -> None:
        """Let the client's workspace skills be discovered before the first turn uses them."""
        if (task := self.skills_loading) is None:
            return
        self.skills_loading = None
        try:
            await task
        except Exception:  # The turn runs without them
            self.log.exception("Failed to load the client's skills")

    async def _wait_for_rules(self) -> None:
        """Stage the rules first, so they go into this turn's prompt and no later one."""
        if (task := self.rules_loading) is None:
            return
        self.rules_loading = None
        try:
            rules = await task
        except Exception:  # The turn runs without them
            self.log.exception("Failed to load the rules")
            return
        if rules is not None:
            self.staged.add_text(rules)

    async def pool_session(self) -> PoolSession | None:
        """The pool ``Session`` of this ACP session, for agents that run sessions concurrently.

        Agents with ``capabilities.concurrent_sessions`` (native agents, T3) keep each
        session's history, settings and backend session (``sdk_session_id``) on it. Others
        have one native session per instance and run on their own (default) session.
        """
        if not self.agent.capabilities.concurrent_sessions or self.agent.agent_pool is None:
            return None
        return await self.agent.agent_pool.sessions.open(
            self.session_id, self.agent.name, cwd=self.cwd, agent_type=self.agent.AGENT_TYPE
        )

    async def _stream_agent(
        self,
        contents: Sequence[UserContent | PathReference],
        output: TurnOutput,
        *,
        user_message_id: str | None = None,
    ) -> TurnOutcome:
        event_count = 0
        outcome: TurnOutcome | None = None  # The agent turn's own (its final event's)
        interrupted = False
        try:  # Use the session's persistent input provider
            pool_session = await self.pool_session()
            # Bypass anyenv's AsyncIteratorExecutor when it has no observers: its
            # __call__ does not close the inner async generator on GeneratorExit,
            # leaving pydantic-ai's anyio cancel scopes to GC in another task.
            run_stream = self.agent.run_stream
            raw_stream = (
                self.agent.runtime(pool_session).run_stream(
                    *contents,
                    input_provider=self.input_provider,
                    deps=self,
                    session_id=self.session_id,
                    user_message_id=user_message_id,
                )
                if isinstance(run_stream, AsyncIteratorExecutor) and not run_stream.observer_count
                else run_stream(
                    *contents,
                    input_provider=self.input_provider,
                    deps=self,
                    session=pool_session,
                    session_id=self.session_id,
                    user_message_id=user_message_id,
                )
            )
            async with (
                self.agent.session_turn(),  # Sessions share pool agents
                closing(raw_stream) as stream,
            ):
                async for event in stream:
                    if self._cancelled:
                        if not interrupted and not self.delivery.agent_streaming:
                            # The cancel came while the run was starting, with nothing to
                            # interrupt yet (a run resets its cancellation when it starts)
                            interrupted = True
                            await self._interrupt_agent()
                        # Interrupted agents end their stream: let it end here instead of
                        # leaving it to the garbage collector, whose cleanup in another
                        # task cancels this one through the run's cancel scopes
                        continue
                    event_count += 1
                    if isinstance(event, StreamCompleteEvent) and event.turn is not None:
                        outcome = event.turn.outcome
                    await output.event(event)
        except asyncio.CancelledError:
            # Task was cancelled (e.g., via interrupt() or `$/cancel_request`). Answer
            # with the proper outcome instead of propagating the cancellation.
            if (task := asyncio.current_task()) is not None:
                task.uncancel()
            self.log.info("Stream cancelled via CancelledError, cleaning up tool calls")
            return TurnCancelled()
        except Exception as e:  # The turn's outcome, as every server maps it
            failed = outcome_of_error(e)
            if isinstance(failed, TurnFailed):
                self.log.exception("Error during streaming")
            else:
                self.log.info("Turn ended", outcome=type(failed).__name__, error=str(e))
            return failed
        self.log.info("Streaming finished", events_processed=event_count)
        # An interrupted agent may end its stream normally without another event
        if self._cancelled:
            return TurnCancelled()
        return outcome if outcome is not None else TurnCompleted()

    async def _get_context_window(self) -> int | None:
        """Context window of the agent's current model, if it can be determined."""
        return await self.agent.context_window()

    async def _send_error_notification(self, message: str) -> None:
        """Show an error, unless the turn was cancelled."""
        if self._cancelled:
            return
        try:
            await self.output.error(message)
        except Exception:
            self.log.exception("Failed to send error notification")

    async def close(self) -> None:
        """Close the session: drop its pending prompts, stop its turn, release its resources."""
        self.closed = True
        try:
            # Dropped first, so stopping the turn does not start turns for them
            await self.delivery.drop_all()
            if self.delivery.turn_running:
                await self.cancel()
            await self.realtime.stop()
            # Not only the turn waits for them: an external agent's callback does too
            self.requests.close()
            await self.tasks.cancel_tasks()
            viewers, self._viewers = list(self._viewers.values()), {}
            # The stopped turn's last updates
            ends = [viewer.outbox.end() for viewer in viewers]
            await asyncio.gather(*ends, return_exceptions=True)
            self.subagents.forget(self.session_id)
            await self.env.__aexit__(None, None, None)
            for pool_agent in self.agent_pool.all_agents.values():
                with contextlib.suppress(ValueError):  # Agents added after this session
                    pool_agent.background_event.disconnect(self._on_background_event)
                with contextlib.suppress(ValueError):
                    pool_agent.state_updated.disconnect(self._on_state_updated)
                if isinstance(pool_agent, ACPAgent):
                    pool_agent.set_permission_callback(None, session_id=self.session_id)
            self._watch_agent_commands(self.agent, watch=False)
            if self.agent.agent_pool is not None:
                self.agent.agent_pool.sessions.remove(self.session_id)
                self.agent.agent_pool.file_ops.drop_session(self.session_id)
            if self._commands_update is not None:
                self._commands_update.cancel()
            if self.skills_loading is not None:
                self.skills_loading.cancel()
            await self._release_mcp_servers()
            self.log.info("Closed ACP session")
        except Exception:
            self.log.exception("Error closing session")

    async def send_available_commands_update(self) -> None:
        """Send the session's current slash commands to the client."""
        try:
            await self.output.commands_changed(self.list_commands())
        except Exception:
            self.log.exception("Failed to send available commands update")

    async def register_mcp_prompts_as_commands(self) -> None:
        """Register MCP prompts as slash commands: the pool's, the agent's and this session's."""
        with use_session_environment(self.environment):
            all_prompts = await self.agent.tools.list_prompts()
        if all_prompts:
            for prompt in all_prompts:
                command = prompt.create_mcp_command(self.staged)
                self.command_store.register_command(command)
            self._notify_command_update()
            self.log.info("Registered MCP prompts as commands", prompt_count=len(all_prompts))
            await self.send_available_commands_update()

    async def _register_prompt_hub_commands(self) -> None:
        """Register prompt hub prompts as slash commands."""
        manager = self.agent_pool.prompt_manager
        cmd_count = 0
        all_prompts = await manager.list_prompts()
        for provider_name, prompt_names in all_prompts.items():
            if not prompt_names:
                continue
            for prompt_name in prompt_names:
                command = manager.create_prompt_hub_command(
                    provider_name,
                    prompt_name,
                    self.staged,
                )
                self.command_store.register_command(command)
                cmd_count += 1

        if cmd_count > 0:
            self._notify_command_update()
            self.log.info("Registered hub prompts as slash commands", cmd_count=cmd_count)
            await self.send_available_commands_update()

    def _notify_command_update(self) -> None:
        """Notify all registered callbacks about command updates."""
        for callback in self._update_callbacks:
            try:
                callback()
            except Exception:
                logger.exception("Command update callback failed")

    def list_commands(self) -> list[BaseCommand]:
        """The session's commands and the agent's (the session's win on a name clash).

        Commands that do not support the session's agent are left out.
        """
        return merge_commands(self.command_store.list_commands(), self.agent)

    @logfire.instrument(r"Execute Slash Command {command_text}")
    async def execute_slash_command(self, command_text: str) -> None:
        """Execute any slash command with unified handling.

        Args:
            command_text: Full command text (including slash)
        """
        if match := SLASH_PATTERN.match(command_text.strip()):
            command_name = match.group(1)
            args = match.group(2) or ""
        else:
            logger.warning("Invalid slash command", command=command_text)
            return

        store = self._command_store_for(command_name) or self.command_store
        if (
            (cmd := store.get_command(command_name))
            and isinstance(cmd, NodeCommand)
            and not cmd.supports_node(self.agent)
        ):
            error_msg = f"❌ Command `/{command_name}` is not available for this node type"
            await self.output.text(error_msg)
            return

        agent_context = self.agent.get_context(data=self)
        cmd_ctx = store.create_context(
            data=agent_context,
            output_writer=self.output.text,
        )

        command_str = f"{command_name} {args}".strip()
        try:
            await store.execute_command(command_str, cmd_ctx)
        except Exception as e:
            logger.exception("Command execution failed")
            await self._send_error_notification(f"❌ Command error: {e}")

    def register_update_callback(self, callback: Callable[[], None]) -> None:
        """Register callback for command updates."""
        self._update_callbacks.append(callback)
