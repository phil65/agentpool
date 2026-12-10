"""ACP v2 Agent implementation for AgentPool.

Serves ACP v2 clients directly and ACP v1 clients transparently through
``aclientp``'s agent-side v1 adapter (``RoutedAgentConnection`` / ``wrap_v1_client``).
See ``ACP_V2_SERVER.md``.
"""

import contextlib
from contextlib import asynccontextmanager
from dataclasses import KW_ONLY, dataclass, field
from importlib.metadata import version as _version
from typing import TYPE_CHECKING, Any, assert_never
import uuid

from aclientp.exceptions import RequestError
from aclientp.mcp_over_acp import McpOverAcpCaller
from aclientp.schema import v2
from aclientp.v2.agent import Agent as V2Agent, AgentSideConnection as V2AgentSideConnection
from pydantic import MISSING

from agentpool.agents.exceptions import UnknownCategoryError, UnknownModeError
from agentpool.log import get_logger
from agentpool.sessions.environment import use_session_environment
from agentpool.turns import (
    TurnCancelled,
    TurnCompleted,
    TurnFailed,
    TurnLimitReached,
    TurnRefused,
)
from agentpool.utils.tasks import TaskManager
from agentpool_server.acp_server.converters import (
    system_prompt_text,
    to_auth_status_response,
    to_quota_exceeded_error,
    to_quota_pools,
    to_session_config_option,
    to_session_info,
)
from agentpool_server.acp_server.delivery import PendingPrompt, SessionDeliveryQueue
from agentpool_server.acp_server.idempotency import idempotency_store
from agentpool_server.acp_server.replay import model_messages_to_session_updates
from agentpool_server.acp_server.session import (
    get_all_commands,
    infer_stop_reason,
    merge_commands,
)
from agentpool_server.acp_server.session_manager import ACPSessionManager
from agentpool_server.acp_server.v2_output import acp_commands
from agentpool_server.acp_server.v2_subagents import SubagentSessions


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence

    from pydantic_ai import ModelMessage

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.quota import QuotaStatus
    from agentpool.messaging import MessageHistory
    from agentpool.storage.manager import SessionMetadataGeneratedEvent
    from agentpool.turns import TurnOutcome
    from agentpool_server.acp_server.server import ACPServer
    from agentpool_server.acp_server.session import ACPSession
    from agentpool_server.acp_server.v2_subagents import ChildSession

logger = get_logger(__name__)

INTERNAL_ERROR = -32603


async def get_session_config_options(agent: BaseAgent[Any, Any]) -> list[v2.SessionConfigOption]:
    """Get ACP v2 SessionConfigOptions from an agent using its get_modes() method."""
    try:
        mode_categories = await agent.get_modes()
    except Exception:
        logger.exception("Failed to get modes from agent")
        return []
    return [to_session_config_option(category) for category in mode_categories]


async def _copy_config_options(source: ACPSession, target: ACPSession) -> None:
    """Give ``target`` the config option values of ``source`` (mode, model, ...)."""
    current = {
        o.config_id: o
        for o in await target.config_options()
        if isinstance(o, v2.SelectSessionConfigOption | v2.BooleanSessionConfigOption)
    }
    for option in await source.config_options():
        if not isinstance(option, v2.SelectSessionConfigOption | v2.BooleanSessionConfigOption):
            continue
        match option, current.get(option.config_id):
            case (
                v2.SelectSessionConfigOption(current_value=value)
                | v2.BooleanSessionConfigOption(current_value=value),
                v2.SelectSessionConfigOption() | v2.BooleanSessionConfigOption() as mine,
            ) if mine.current_value != value:
                try:
                    await target.set_mode(value, category_id=option.config_id)
                except UnknownModeError, UnknownCategoryError:
                    logger.warning("Fork could not take an option", option=option.config_id)
            case _:
                pass


async def _set_mode(session: ACPSession, mode_id: str, *, category_id: str) -> None:
    """Switch a mode for ``session``, reporting unknown modes/categories as invalid params."""
    try:
        await session.set_mode(mode_id, category_id=category_id)
    except (UnknownModeError, UnknownCategoryError) as exc:
        raise RequestError.invalid_params({"details": str(exc)}) from exc


def _validate_mcp_servers(
    params: v2.NewSessionRequest | v2.ResumeSessionRequest | v2.ForkSessionRequest,
) -> None:
    """Reject unknown MCP transports before creating or looking up a session."""
    if not v2.is_set(params.mcp_servers):
        return
    for server in params.mcp_servers:
        if isinstance(server, v2.UnknownMcpServer):
            raise RequestError.invalid_params({
                "details": f"Unsupported MCP transport: {server.type!r}"
            })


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
    """The ``idle`` state that ends a turn with this outcome."""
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


@dataclass
class AgentPoolACPAgent(V2Agent):
    """ACP v2 Agent implementation for AgentPool.

    Implements every ACP v2 method natively. v1 clients connect through
    ``aclientp``'s v1 adapter (``RoutedAgentConnection`` / ``wrap_v1_client``).
    """

    conn: V2AgentSideConnection
    """ACP v2 connection to the client."""

    default_agent: BaseAgent[Any, Any]
    """Default agent instance to use for new sessions.

    The agent carries its own pool reference via agent.agent_pool,
    which is used for pool-level operations and agent switching.
    """

    _: KW_ONLY

    debug_commands: bool = False
    """Whether to enable debug slash commands for testing."""

    load_skills: bool = True
    """Whether to load workspace skills from .claude/skills and .agents/skills."""

    server: ACPServer | None = field(default=None)
    """Reference to the ACPServer for pool hot-switching."""

    def __post_init__(self) -> None:
        """Initialize derived attributes and setup after field assignment."""
        self.client_capabilities: v2.ClientCapabilities = v2.ClientCapabilities()
        self.client_info: v2.Implementation | None = None
        self.session_manager = ACPSessionManager(pool=self.agent_pool)
        self.tasks = TaskManager()
        self.subagents = SubagentSessions()
        """The connection's child sessions (subagent runs)."""
        self._waiting: dict[str, int] = {}
        """Requests waiting for the user (permissions, elicitations), per session."""
        self._deliveries: dict[str, SessionDeliveryQueue] = {}
        """Per-session active turn and pending steer/queue prompt delivery state."""
        self._initialized = False
        self._metadata_pool = self.agent_pool
        self._metadata_pool.storage.metadata_generated.connect(self._on_metadata_generated)
        self._watching_connection = False
        self.mcp_caller = McpOverAcpCaller(
            client_info={"name": "agentpool", "version": _version("agentpool")}
        )
        """Sends the requests to the client's MCP-over-ACP servers (``"type": "acp"``)."""
        self._quota_advertised = False
        """Whether ``initialize`` advertised ``quota`` (the default agent reports it)."""
        self._quota_agent: BaseAgent[Any, Any] | None = None
        """The agent whose ``quota_changed`` this connection forwards."""
        self._quota_sent: list[v2.QuotaPool] | None = None
        """The last snapshot sent on this connection (result or update), to skip repeats."""
        self._answering_quota = 0
        """``quota/status`` requests in progress: their results carry the newest snapshot."""

    async def _close_when_disconnected(self, wait_closed: Callable[[], Awaitable[Any]]) -> None:
        try:
            await wait_closed()
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        """The client disconnected: stop its turns, close its sessions, stop listening.

        Turns are cancelled first (as ``session/close`` does), and the connection's
        tasks (detached turns, rules loading, command updates) end before the sessions
        release what those use.
        """
        with contextlib.suppress(ValueError):
            self._metadata_pool.storage.metadata_generated.disconnect(self._on_metadata_generated)
        self._watch_quota(None)
        # Drop pending prompts first so cancelling turns does not start follow-up turns
        # for prompts belonging to the closed connection.
        for queue in list(self._deliveries.values()):
            await queue.drop_all()
        self._deliveries.clear()
        for session in self.session_manager.active_sessions:
            await session.cancel()
        await self.tasks.cancel_tasks()
        await self.session_manager.__aexit__(None, None, None)

    def _watch_quota(self, agent: BaseAgent[Any, Any] | None) -> None:
        """Forward ``agent``'s quota changes as ``quota/status_update`` (None: stop)."""
        if self._quota_agent is not None:
            with contextlib.suppress(ValueError):
                self._quota_agent.quota_changed.disconnect(self._on_quota_changed)
        self._quota_agent = agent
        if agent is not None:
            agent.quota_changed.connect(self._on_quota_changed)

    async def _on_quota_changed(self, status: QuotaStatus) -> None:
        """Send the default agent's new quota snapshot, unless the client has it already."""
        if self._answering_quota:  # The result of the request carries it (or a newer one)
            return
        pools = to_quota_pools(status)
        if pools == self._quota_sent:
            return
        self._quota_sent = pools
        try:
            await self.conn.quota_status_update(v2.QuotaStatusUpdateNotification(pools=pools))
        except Exception:
            logger.warning("Failed to send quota/status_update", exc_info=True)

    async def _on_metadata_generated(self, event: SessionMetadataGeneratedEvent) -> None:
        """Handle metadata generation - notify active sessions of the update."""
        session = self.session_manager.get_session(event.session_id)
        if session is None:
            logger.debug("Metadata generated for inactive session", session_id=event.session_id)
            return
        if event.metadata.title is None:
            return
        try:
            await self.send_update(
                event.session_id, v2.SessionInfoUpdate(title=event.metadata.title)
            )
            logger.info(
                "Sent session info update",
                session_id=event.session_id,
                title=event.metadata.title,
            )
        except Exception:
            logger.exception("Failed to send session info update", session_id=event.session_id)

    @property
    def agent_pool(self) -> AgentPool[Any]:
        """Get the agent pool from the default agent."""
        assert self.default_agent.agent_pool
        return self.default_agent.agent_pool

    # --- Client-bound calls & state transitions --------------------------------------

    async def send_update(self, session_id: str, update: v2.SessionUpdate) -> None:
        """Send a v2 ``session/update`` notification to the client."""
        notification = v2.UpdateSessionNotification(session_id=session_id, update=update)
        await self.conn.session_update(notification)

    async def _send_state(self, session_id: str, state: v2.StateSessionUpdate) -> None:
        await self.send_update(session_id, state)
        if (child := self.subagents.child(session_id)) is not None:  # Mirrored on the parent
            mirror = v2.SubagentUpdate(session_id=child.session_id, state=_association_state(state))
            await self.send_update(child.parent_id, mirror)

    def _current_background(self, session_id: str) -> Any:
        """Current background subagents of ``session_id`` (``MISSING`` when none)."""
        bg = self.subagents.background_of(session_id)
        return bg if bg else MISSING

    def _delivery(self, session_id: str) -> SessionDeliveryQueue:
        queue = self._deliveries.get(session_id)
        if queue is None:
            queue = self._deliveries[session_id] = SessionDeliveryQueue(session_id)
        return queue

    def _is_turn_running(self, session_id: str) -> bool:
        queue = self._deliveries.get(session_id)
        return queue is not None and queue.turn_running

    async def on_agent_streaming(self, session: ACPSession) -> None:
        """Mark the session's agent stream live and dispatch any steers waiting for it."""
        if (queue := self._deliveries.get(session.session_id)) is None:
            return
        queue.agent_streaming = True
        await queue.dispatch_waiting_steers(
            session, self.send_update, requires_action=bool(self._waiting.get(session.session_id))
        )

    async def dispatch_waiting_steers(self, session: ACPSession) -> None:
        """Try forwarding any waiting steers once the backend's turn is ready to accept them."""
        if (queue := self._deliveries.get(session.session_id)) is None or not queue.waiting_steers:
            return
        await queue.dispatch_waiting_steers(
            session, self.send_update, requires_action=bool(self._waiting.get(session.session_id))
        )

    async def on_steer_inserted(self, session_id: str, steer_id: str) -> None:
        """Emit ``user_message`` and resolve the waiting ``session/prompt`` at its safe point."""
        if (queue := self._deliveries.get(session_id)) is None:
            return
        await queue.on_steer_inserted(steer_id, self.send_update)

    async def _drop_session_pending(self, session_id: str) -> None:
        if (queue := self._deliveries.get(session_id)) is not None:
            await queue.drop_all()

    async def notify_background_changed(self, session_id: str) -> None:
        """Emit a fresh ``state_update`` reflecting ``session_id``'s updated background work."""
        if self.session_manager.get_session(session_id) is None:
            return
        bg: Sequence[v2.BackgroundWork] = self.subagents.background_of(session_id)
        if self._waiting.get(session_id):
            state: v2.StateSessionUpdate = v2.RequiresActionStateSessionUpdate(background=bg)
        elif self._is_turn_running(session_id):
            state = v2.RunningStateSessionUpdate(background=bg)
        else:
            state = v2.IdleStateSessionUpdate(background=bg)
        await self._send_state(session_id, state)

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
        try:  # Counted down however it ends (also when sending the state fails)
            if self._waiting[session_id] == 1:
                await self._send_state(
                    session_id,
                    v2.RequiresActionStateSessionUpdate(
                        background=self._current_background(session_id)
                    ),
                )
            yield
        finally:
            self._waiting[session_id] -= 1
            if not self._waiting[session_id]:
                del self._waiting[session_id]
                await self._send_state(
                    session_id,
                    v2.RunningStateSessionUpdate(background=self._current_background(session_id)),
                )
                if (session := self.session_manager.get_session(session_id)) is not None:
                    await self.dispatch_waiting_steers(session)

    async def request_permission(
        self, params: v2.RequestPermissionRequest
    ) -> v2.RequestPermissionResponse:
        """Ask the client for permission, routing child tool calls and ``requires_action``."""
        owner = self.subagents.session_of_tool_call(
            _permission_tool_call_id(params), params.session_id
        )
        if owner != params.session_id:
            params = params.model_copy(update={"session_id": owner})
        async with self._awaiting_user(params.session_id):
            return await self.conn.request_permission(params)

    async def create_elicitation(
        self, params: v2.CreateElicitationRequest
    ) -> v2.CreateElicitationResponse:
        """Ask the client for structured input, routing child tool calls and ``requires_action``."""
        session_id: str | None = None
        if isinstance(params, v2.FormElicitationRequest | v2.UrlElicitationRequest):
            session_id = params.session_id if v2.is_set(params.session_id) else None
            tool_call_id = params.tool_call_id if v2.is_set(params.tool_call_id) else None
            if session_id is not None:
                owner = self.subagents.session_of_tool_call(tool_call_id, session_id)
                if owner != session_id:
                    params = params.model_copy(update={"session_id": owner})
                session_id = owner
        async with self._awaiting_user(session_id):
            return await self.conn.create_elicitation(params)

    async def complete_elicitation(self, params: v2.CompleteElicitationNotification) -> None:
        """Report completion of a forwarded URL elicitation."""
        await self.conn.complete_elicitation(params)

    # --- Connection & Auth ------------------------------------------------------------

    async def initialize(self, params: v2.InitializeRequest) -> v2.InitializeResponse:
        """Initialize the agent and advertise v2 capabilities."""
        caps = params.capabilities if v2.is_set(params.capabilities) else None
        self.client_capabilities = caps if caps is not None else v2.ClientCapabilities()
        self.client_info = params.info
        logger.info("Client info", request=params.model_dump_json())
        self._initialized = True
        if isinstance(self.conn, V2AgentSideConnection) and not self._watching_connection:
            self._watching_connection = True  # Clean up once the client disconnected
            self.tasks.create_task(self._close_when_disconnected(self.conn.wait_closed))
        reports_quota = self.default_agent.capabilities.quota
        if reports_quota and not self._quota_advertised:
            self._quota_advertised = True
            self._watch_quota(self.default_agent)
        return v2.InitializeResponse(
            protocol_version=2,
            info=v2.Implementation(
                name="agentpool",
                version=_version("agentpool"),
                title="AgentPool",
            ),
            capabilities=v2.AgentCapabilities(
                session=v2.SessionCapabilities(
                    prompt=v2.PromptCapabilities(
                        image=v2.PromptImageCapabilities(),
                        audio=v2.PromptAudioCapabilities(),
                        embedded_context=v2.PromptEmbeddedContextCapabilities(),
                        delivery=v2.PromptDeliveryCapabilities(
                            steer=v2.PromptDeliverySteerCapabilities(),
                            queue=v2.PromptDeliveryQueueCapabilities(),
                        ),
                    ),
                    mcp=v2.McpCapabilities(
                        stdio=v2.McpStdioCapabilities(),
                        http=v2.McpHttpCapabilities(),
                        acp=v2.McpAcpCapabilities(),  # MCP over this connection
                    ),
                    delete=v2.SessionDeleteCapabilities(),
                    additional_directories=v2.SessionAdditionalDirectoriesCapabilities(),
                    # Only `append` mode: agentpool always keeps its own agent instructions
                    system_prompt=v2.SessionSystemPromptCapabilities(),
                    fork=v2.SessionForkCapabilities(),
                    status=v2.SessionStatusCapabilities(),
                    options=v2.SessionOptionsCapabilities(),
                    title=v2.SessionTitleCapabilities(),
                ),
                auth=v2.AgentAuthCapabilities(status=v2.AuthStatusCapabilities()),
                # The default agent's account (Claude Code, Codex, a nested ACP agent, ...)
                quota=v2.QuotaCapabilities() if reports_quota else MISSING,
            ),
        )

    async def login(self, params: v2.LoginAuthRequest) -> v2.LoginAuthResponse:
        """Authenticate with the agent."""
        logger.info("Authentication requested", method_id=params.method_id)
        return v2.LoginAuthResponse()

    async def logout(self, params: v2.LogoutAuthRequest) -> v2.LogoutAuthResponse:
        """Log out of the current authenticated state."""
        logger.info("Logout requested")
        return v2.LogoutAuthResponse()

    async def auth_status(self, params: v2.AuthStatusRequest) -> v2.AuthStatusResponse:
        """Report the auth state of the default agent's backend."""
        status = await self.default_agent.get_auth_status()
        return to_auth_status_response(status)

    async def quota_status(self, params: v2.QuotaStatusRequest) -> v2.QuotaStatusResponse:
        """Report the quota of the default agent's account (``quota`` advertised).

        Raises:
            RequestError: The agent reports no quota, or could not get it
        """
        if not self._quota_advertised:
            raise RequestError.method_not_found("quota/status")
        if (agent := self._quota_agent) is None:  # Swapped to an agent without quota
            return v2.QuotaStatusResponse(pools=[])
        self._answering_quota += 1
        try:
            status = await agent.get_quota_status()
        except Exception as exc:
            logger.warning("Failed to get the quota", exc_info=True)
            raise RequestError.internal_error({"details": str(exc)}) from exc
        finally:
            self._answering_quota -= 1
        # At least as recent as any update sent: a change may have come in meanwhile
        pools = to_quota_pools(agent.last_quota or status)
        self._quota_sent = pools
        return v2.QuotaStatusResponse(pools=pools)

    async def mcp_notification(self, params: v2.MessageMcpNotification) -> None:
        """Pass a notification of a client's MCP-over-ACP server to its request."""
        await self.mcp_caller.handle_notification(self.conn, params)

    async def ext_method(self, method: str, params: Any) -> Any:
        """No extension methods are implemented."""
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: Any) -> None:
        """Unknown extension notifications are ignored, as the protocol requires."""
        logger.debug("Ignoring extension notification", method=method)

    # --- Sessions ---------------------------------------------------------------------

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise RequestError.invalid_request({"details": "Connection not initialized"})

    def _require_session(self, session_id: str) -> ACPSession:
        if session := self.session_manager.get_session(session_id):
            return session
        raise RequestError.resource_not_found(session_id)

    def _stored_agent(self, agent_name: str) -> BaseAgent[Any, Any]:
        """The agent a stored session ran with (it may have switched), else the default."""
        pool = self.default_agent.agent_pool
        if pool is not None and agent_name in pool.all_agents:
            return pool.all_agents[agent_name]
        if agent_name != self.default_agent.name:
            logger.warning("Session agent no longer exists, using default", agent=agent_name)
        return self.default_agent

    async def _create_session(
        self,
        params: v2.NewSessionRequest | v2.ResumeSessionRequest | v2.ForkSessionRequest,
        session_id: str | None = None,
        agent: BaseAgent[Any, Any] | None = None,
    ) -> ACPSession:
        """Create an ACP session from a v2 session setup request.

        Raises:
            RequestError: The session's agent failed to start
        """
        agent = agent or self.default_agent
        if (pool := agent.agent_pool) is not None:
            try:
                pool.check_node(agent.name)
            except RuntimeError as e:
                raise RequestError.internal_error({"details": str(e)}) from e
        mcp_servers = params.mcp_servers if v2.is_set(params.mcp_servers) else None
        additional_dirs = (
            params.additional_directories if v2.is_set(params.additional_directories) else ()
        )
        session = await self.session_manager.create_session(
            agent=agent,
            cwd=params.cwd or "",
            acp_agent=self,
            mcp_servers=mcp_servers,
            client_capabilities=self.client_capabilities,
            client_info=self.client_info,
            session_id=session_id,
            additional_directories=additional_dirs,
            system_prompt=system_prompt_text(params.system_prompt),
        )
        if v2.is_set(params.config_options) and params.config_options:
            await session.apply_initial_config_options(params.config_options)
        return session

    async def _attach_stored_session(self, params: v2.ResumeSessionRequest) -> ACPSession:
        """Return the active session, or recreate it from storage.

        Raises:
            RequestError: The session exists neither in memory nor in storage.
        """
        if session := self.session_manager.get_session(params.session_id):
            return session
        if not (stored := await self.session_manager.storage.load_session(params.session_id)):
            raise RequestError.resource_not_found(params.session_id)
        agent = self._stored_agent(stored.agent_name)
        return await self._create_session(params, session_id=params.session_id, agent=agent)

    async def _restore_session(self, session: ACPSession, action: str) -> MessageHistory:
        """Have the agent restore ``session`` (its history, its backend session).

        Raises:
            RequestError: The agent could not restore it.
        """
        agent = session.agent
        pool_session = await session.pool_session()
        with agent.use_session(pool_session), use_session_environment(session.environment):
            loaded = await agent.load_session(session.session_id)
        if not loaded:
            details = f"Agent {agent.name!r} failed to {action} the session"
            raise RequestError.internal_error({"details": details})
        return pool_session.history if pool_session is not None else agent.conversation

    def _schedule_session_setup(self, session: ACPSession, *, new: bool = False) -> None:
        """Send commands, load rules and workspace skills once the session response is out."""
        with use_session_environment(session.environment):
            self._start_session_tasks(session, new=new)

    def _start_session_tasks(self, session: ACPSession, *, new: bool) -> None:
        """Start the setup tasks of ``session``."""
        session.open_acp_mcp_servers()  # The client knows the session from here on
        self.tasks.create_task(session.send_available_commands_update())
        self.tasks.create_task(session.register_mcp_prompts_as_commands())
        if new:
            session.rules_loading = self.tasks.create_task(session.agent.read_rules(session.cwd))
        if self.load_skills:
            coro = session.init_client_skills()
            name = f"init_client_skills_{session.session_id}"
            session.skills_loading = self.tasks.create_task(coro, name=name)

    def _commands(self, session: ACPSession) -> list[v2.AvailableCommand]:
        """The slash commands of ``session`` for a session response."""
        return session.output.available_commands(session.list_commands())

    async def new_session(self, params: v2.NewSessionRequest) -> v2.NewSessionResponse:
        """Create a new session."""
        self._require_initialized()
        _validate_mcp_servers(params)
        logger.info("Creating new session", default_agent=self.default_agent.name)
        session = await self._create_session(params)
        config_options = await session.config_options()
        self._schedule_session_setup(session, new=True)
        self.tasks.create_task(session._register_prompt_hub_commands())
        logger.info("Created session", session_id=session.session_id)
        return v2.NewSessionResponse(
            session_id=session.session_id,
            config_options=config_options if config_options else MISSING,
            available_commands=self._commands(session),
        )

    async def resume_session(self, params: v2.ResumeSessionRequest) -> v2.ResumeSessionResponse:
        """Resume an existing session; with ``replayFrom``, replay history + ``replay_complete``."""
        self._require_initialized()
        self._refuse_child(params.session_id, "session/resume")
        _validate_mcp_servers(params)
        session = await self._attach_stored_session(params)
        conversation = await self._restore_session(session, "resume")
        if v2.is_set(params.replay_from) and params.replay_from is not None:
            model_messages: list[ModelMessage] = [
                model_msg
                for chat_msg in conversation.chat_messages
                for model_msg in chat_msg.messages
            ]
            for update in model_messages_to_session_updates(model_messages):
                await session.send_update(update)
            await session.send_update(v2.ReplayComplete())
            logger.info(
                "Conversation replayed",
                session_id=params.session_id,
                message_count=len(model_messages),
            )
        config_options = await session.config_options()
        self._schedule_session_setup(session)
        logger.info("Session resumed", session_id=params.session_id)
        return v2.ResumeSessionResponse(
            config_options=config_options if config_options else MISSING,
            available_commands=self._commands(session),
        )

    async def fork_session(self, params: v2.ForkSessionRequest) -> v2.ForkSessionResponse:
        """Fork an existing session."""
        self._require_initialized()
        self._refuse_child(params.session_id, "session/fork")
        _validate_mcp_servers(params)
        logger.info("Forking session", session_id=params.session_id)
        source = self.session_manager.get_session(params.session_id)
        if source is None and not await self.session_manager.storage.load_session(
            params.session_id
        ):
            raise RequestError.resource_not_found(params.session_id)
        if v2.is_set(params.cursor_id) and params.cursor_id is not None:
            raise RequestError.invalid_params({
                "cursorId": params.cursor_id,
                "details": f"Unknown session cursor: {params.cursor_id}",
            })
        forked_id = await self._fork_history(params)
        session = await self._create_session(params, session_id=forked_id)
        if source is not None:
            await _copy_config_options(source, session)
        config_options = await session.config_options()
        self._schedule_session_setup(session, new=forked_id is None)
        return v2.ForkSessionResponse(
            session_id=session.session_id,
            config_options=config_options if config_options else MISSING,
            available_commands=self._commands(session),
        )

    async def _fork_history(self, params: v2.ForkSessionRequest) -> str | None:
        """Have the agent fork the source's history (and per-session settings)."""
        from agentpool.agents.exceptions import UnsupportedOperationError

        agent = self.default_agent
        if not agent.capabilities.native_fork or agent.agent_pool is None:
            return None
        sessions = agent.agent_pool.sessions
        source = await sessions.open(
            params.session_id, agent.name, cwd=params.cwd, agent_type=agent.AGENT_TYPE
        )
        try:
            with agent.use_session(source):
                forked = await agent.fork_session(session=source)
        except UnsupportedOperationError, ValueError:
            logger.exception("Agent could not fork the session", session_id=params.session_id)
            return None
        return forked.session_id

    async def close_session(self, params: v2.CloseSessionRequest) -> v2.CloseSessionResponse:
        """Close an active session and free its resources."""
        self._refuse_child(params.session_id, "session/close")
        logger.info("Stopping session", session_id=params.session_id)
        await self._drop_session_pending(params.session_id)
        if session := self.session_manager.get_session(params.session_id):
            await session.cancel()
        await self.session_manager.close_session(params.session_id)
        self._deliveries.pop(params.session_id, None)
        logger.info("Session stopped", session_id=params.session_id)
        return v2.CloseSessionResponse()

    async def delete_session(self, params: v2.DeleteSessionRequest) -> v2.DeleteSessionResponse:
        """Delete a session, closing it first if it is active."""
        self._refuse_child(params.session_id, "session/delete")
        logger.info("Deleting session", session_id=params.session_id)
        await self._drop_session_pending(params.session_id)
        if session := self.session_manager.get_session(params.session_id):
            await session.cancel()
        await self.session_manager.close_session(params.session_id, delete=True)
        self._deliveries.pop(params.session_id, None)
        return v2.DeleteSessionResponse()

    async def list_sessions(self, params: v2.ListSessionsRequest) -> v2.ListSessionsResponse:
        """List available sessions."""
        self._require_initialized()
        first_session = next(iter(self.session_manager._active.values()), None)
        agent = first_session.agent if first_session else self.default_agent
        logger.info("Listing sessions for agent", agent_name=agent.name)
        agent_sessions = await agent.list_sessions()
        sessions = [to_session_info(s) for s in agent_sessions]
        logger.info("Listed sessions", count=len(sessions))
        return v2.ListSessionsResponse(sessions=sessions)

    async def session_status(self, params: v2.SessionStatusRequest) -> v2.SessionStatusResponse:
        """Report whether a session is active in memory or only stored."""
        self._refuse_child(params.session_id, "session/status")
        if self.session_manager.get_session(params.session_id):
            return v2.SessionStatusResponse(status="open")
        if await self.session_manager.storage.load_session(params.session_id):
            return v2.SessionStatusResponse(status="saved")
        raise RequestError.resource_not_found(params.session_id)

    async def session_options(self, params: v2.SessionOptionsRequest) -> v2.SessionOptionsResponse:
        """Report the config options and commands a session has (or would start with)."""
        session_id = params.session_id if v2.is_set(params.session_id) else None
        self._refuse_child(session_id, "session/options")
        session = self.session_manager.get_session(session_id) if session_id else None
        if session is not None:
            options = await session.config_options()
            available: Any = self._commands(session)
        else:
            options = await get_session_config_options(self.default_agent)
            commands = merge_commands(
                get_all_commands(debug=self.debug_commands), self.default_agent
            )
            available = acp_commands(commands)
        return v2.SessionOptionsResponse(
            config_options=options if options else MISSING,
            available_commands=available,
        )

    async def set_session_title(
        self, params: v2.SetSessionTitleRequest
    ) -> v2.SetSessionTitleResponse:
        """Rename a session and notify the client if it is active."""
        self._refuse_child(params.session_id, "session/set_title")
        title = params.title.strip()
        await self.session_manager.storage.update_session_title(params.session_id, title)
        if session := self.session_manager.get_session(params.session_id):
            await session.send_update(v2.SessionInfoUpdate(title=title))
        return v2.SetSessionTitleResponse(title=title)

    async def set_session_config_option(
        self, params: v2.SetSessionConfigOptionRequest
    ) -> v2.SetSessionConfigOptionResponse:
        """Set a session config option and return the updated options."""
        self._refuse_child(params.session_id, "session/set_config_option")
        session = self._require_session(params.session_id)
        match params:
            case v2.SetConfigOptionIdRequest(config_id=cid, value=value):
                mode_value = value
            case v2.SetConfigOptionBooleanRequest(config_id=cid, value=flag):
                mode_value = str(flag).lower()
            case v2.SetConfigOptionUnknownRequest(type=kind):
                raise RequestError.invalid_params({"details": f"unknown option type {kind!r}"})
            case _ as unreachable:
                assert_never(unreachable)
        logger.info(
            "Set config option",
            config_id=cid,
            value=mode_value,
            session_id=params.session_id,
        )
        await _set_mode(session, mode_value, category_id=cid)
        config_options = await session.config_options()
        return v2.SetSessionConfigOptionResponse(config_options=config_options)

    # --- Prompt turns -----------------------------------------------------------------

    async def _recreate_session(self, session_id: str) -> ACPSession:
        """Recreate a session that is not active anymore (e.g. after a pool swap)."""
        stored = await self.session_manager.storage.load_session(session_id)
        if stored is None:
            raise RequestError.resource_not_found(session_id)
        logger.info("Session not active, recreating", session_id=session_id)
        session = await self.session_manager.create_session(
            agent=self._stored_agent(stored.agent_name),
            cwd=stored.cwd or ".",
            acp_agent=self,
            session_id=session_id,
            client_capabilities=self.client_capabilities,
            client_info=self.client_info,
        )
        self._schedule_session_setup(session)
        return session

    async def session_for_prompt(self, session_id: str) -> ACPSession:
        """The active session, or the stored one recreated (e.g. after a pool swap).

        Raises:
            RequestError: The session exists neither in memory nor in storage.
        """
        if session := self.session_manager.get_session(session_id):
            return session
        return await self._recreate_session(session_id)

    async def prompt(self, params: v2.PromptRequest) -> v2.PromptResponse:
        """Accept the prompt and run, steer, or queue it per ACP v2 prompt delivery rules.

        The response is returned only once the message is inserted into the conversation
        (accompanied by a ``user_message`` update with the same ``messageId``):
        - Idle session: inserted immediately and starts a turn.
        - Busy with ``delivery: "steer"`` (or omitted): inserted at the next safe point
          without an ``idle`` transition in between; if the turn ends first, all waiting
          steers start the next turn together after ``idle``.
        - Busy with ``delivery: "queue"``: held until ``idle``, then inserted to start
          its own turn in arrival order.
        - ``$/cancel_request`` before insertion withdraws the prompt (``-32800``, nothing
          inserted); after insertion begins, returns its ``messageId``.

        A retry with the ``idempotencyKey`` of a pending or already-inserted prompt waits
        for insertion and returns that prompt's ``messageId`` without inserting twice.
        """
        self._require_initialized()
        self._refuse_child(params.session_id, "session/prompt")
        session = await self.session_for_prompt(params.session_id)
        delivery: v2.PromptDelivery = (
            params.delivery
            if v2.is_set(params.delivery) and params.delivery is not None
            else "steer"
        )
        store = idempotency_store(self.session_manager.storage)
        async with store.claim(params.session_id, params.idempotency_key) as claim:
            if claim.message_id is not None:  # A retry: the message is already in
                return v2.PromptResponse(message_id=claim.message_id)
            contents = session.convert_prompt(params.prompt)
            message_id = str(uuid.uuid4())
            queue = self._delivery(params.session_id)
            if queue.turn_running:
                pending = PendingPrompt(
                    message_id=message_id,
                    raw_blocks=params.prompt,
                    contents=contents,
                    delivery=delivery,
                    record_claim=claim.record,
                )
                await queue.enqueue_busy(
                    session,
                    pending,
                    requires_action=bool(self._waiting.get(params.session_id)),
                    send_update=self.send_update,
                )
                inserted_id = await queue.wait_or_withdraw(pending)
                return v2.PromptResponse(message_id=inserted_id)
            # Idle session: claim the turn slot synchronously before any await
            queue.turn_running = True
            try:
                await self.send_update(
                    params.session_id,
                    v2.UserMessage(message_id=message_id, content=params.prompt),
                )
                await claim.record(message_id)
            except BaseException:
                queue.turn_running = False
                if queue.empty:
                    self._deliveries.pop(params.session_id, None)
                raise
        self.tasks.create_task(
            self._run_turn(session, queue, contents, user_message_id=message_id),
            name=f"acp-turn-{message_id[:8]}",
        )
        return v2.PromptResponse(message_id=message_id)

    async def _run_turn(
        self,
        session: ACPSession,
        queue: SessionDeliveryQueue,
        contents: Sequence[Any],
        *,
        user_message_id: str | None = None,
    ) -> None:
        """Run one turn, report ``idle``, then start any waiting steers or queued prompts."""
        session_id = session.session_id
        current_contents: Sequence[Any] = contents
        current_user_msg_id: str | None = user_message_id
        try:
            while True:
                await self._send_state(
                    session_id,
                    v2.RunningStateSessionUpdate(background=self._current_background(session_id)),
                )
                session.output.new_turn()
                try:
                    outcome = await session.run_turn(
                        current_contents,
                        session.output.turn(),
                        user_message_id=current_user_msg_id,
                    )
                except Exception as exc:  # Ends foreground work: clients wait for idle
                    logger.exception("Turn failed outside the agent run")
                    outcome = TurnFailed(error=exc)
                queue.reclaim_uninserted_steers()
                await self._send_state(
                    session_id,
                    idle_state(outcome, session, background=self._current_background(session_id)),
                )
                # Pick next turn synchronously: all waiting steers together, else one queued
                batch = queue.pop_next_turn_batch()
                if not batch:
                    break
                for pending in batch:
                    await queue.commit_insert(pending, self.send_update)
                current_contents = [c for p in batch for c in p.contents]
                current_user_msg_id = batch[0].message_id if len(batch) == 1 else None
        finally:
            queue.agent_streaming = False
            queue.turn_running = False
            if queue.empty:
                self._deliveries.pop(session_id, None)

    async def cancel_tool_call(self, params: v2.CancelToolCallRequest) -> v2.CancelToolCallResponse:
        """Cancel a tool call that offers it: stop the task it started.

        Raises:
            RequestError: The session is unknown, or the tool call can't be cancelled
                (``invalid_params``)
        """
        from agentpool.agents.exceptions import UnsupportedOperationError

        session = self.session_manager.get_session(params.session_id)
        if session is None:
            raise RequestError.invalid_params({"details": f"No session {params.session_id!r}"})
        if (task_id := session.output.cancellable.task_of(params.tool_call_id)) is None:
            msg = f"Tool call {params.tool_call_id!r} can't be cancelled"
            raise RequestError.invalid_params({"details": msg})
        try:
            await session.agent.stop_task(task_id)
        except (KeyError, UnsupportedOperationError) as exc:
            raise RequestError.invalid_params({"details": str(exc)}) from exc
        return v2.CancelToolCallResponse()

    async def cancel(self, params: v2.CancelSessionNotification) -> None:
        """Cancel foreground work for a session (or stop a child session's task)."""
        if (child := self.subagents.child(params.session_id)) is not None:
            await self._cancel_child(child)
            return
        logger.info("Cancelling session", session_id=params.session_id)
        try:
            if session := self.session_manager.get_session(params.session_id):
                await session.cancel()
                logger.info("Cancelled operations", session_id=params.session_id)
            else:
                logger.warning("Session not found for cancellation", session_id=params.session_id)
        except Exception:
            logger.exception("Failed to cancel session", session_id=params.session_id)

    async def _cancel_child(self, child: ChildSession) -> None:
        """``session/cancel`` on a child: stop its task (ignored unless it advertises cancel)."""
        from agentpool.agents.exceptions import UnsupportedOperationError

        if not child.stoppable or not child.active or child.task_id is None:
            return  # Per spec: ignored for a child without the capability
        session = self.session_manager.get_session(child.root_id)
        if session is None:
            return
        try:
            await session.agent.stop_task(child.task_id)
        except KeyError, UnsupportedOperationError:  # Already ended, or no longer stoppable
            logger.debug("Child session's task not stopped", child=child.session_id)

    def _refuse_child(self, session_id: str | None, method: str) -> None:
        """Reject a method on a child session: a child takes only ``session/cancel``.

        Raises:
            RequestError: ``session_id`` is a child session (``invalid_params``)
        """
        if session_id is not None and self.subagents.child(session_id) is not None:
            details = f"{method} is not permitted on subagent session {session_id!r}"
            raise RequestError.invalid_params({"details": details})

    # --- Pool hot-swapping ------------------------------------------------------------

    async def swap_pool(self, config_path: str, agent_name: str | None = None) -> list[str]:
        """Swap the agent pool with a new one from configuration.

        Args:
            config_path: Path to the new agent configuration file
            agent_name: Optional specific agent name to use as default

        Returns:
            List of agent names in the new pool

        Raises:
            RuntimeError: If server reference is not set
            ValueError: If config is invalid or agent not found
        """
        if not self.server:
            msg = "Server reference not set - cannot swap pool"
            raise RuntimeError(msg)

        logger.info("Swapping pool", config_path=config_path, agent=agent_name)
        closed_count = await self.session_manager.close_all_sessions()
        logger.info("Closed sessions before pool swap", count=closed_count)
        new_agent = await self.server.swap_pool(config_path, agent_name)
        self.default_agent = new_agent
        if self._quota_advertised:  # Follow the new agent's account
            self._watch_quota(new_agent if new_agent.capabilities.quota else None)
            if self._quota_agent is None:  # Its quota is unknown: no pools apply
                from agentpool.agents.quota import QuotaStatus

                await self._on_quota_changed(QuotaStatus())
        pool = new_agent.agent_pool
        assert pool
        self.session_manager._pool = pool
        with contextlib.suppress(ValueError):  # Listen to the new pool's titles instead
            self._metadata_pool.storage.metadata_generated.disconnect(self._on_metadata_generated)
        self._metadata_pool = pool
        pool.storage.metadata_generated.connect(self._on_metadata_generated)
        agent_names = list(pool.all_agents.keys())
        logger.info("Pool swap complete", agent_names=agent_names)
        return agent_names
