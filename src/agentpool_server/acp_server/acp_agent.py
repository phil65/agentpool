"""ACP v2 Agent implementation for AgentPool.

Serves ACP v2 clients directly and ACP v1 clients transparently through
``aclientp``'s agent-side v1 adapter (``RoutedAgentConnection`` / ``wrap_v1_client``).
See ``README.md`` in this package.

One ``AgentPoolACPAgent`` serves one connection. The sessions belong to the server's
``ACPSessionManager``: the connection attaches to them, and when it goes away they go on
without it (``DETACHED_SESSIONS.md``).
"""

import asyncio
from collections import Counter
import contextlib
from dataclasses import KW_ONLY, dataclass, field
from importlib.metadata import version as _version
import os
from pathlib import PurePosixPath, PureWindowsPath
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
from agentpool.utils.tasks import TaskManager
from agentpool_server.acp_server import decisions, realtime
from agentpool_server.acp_server.converters import (
    given,
    system_prompt_text,
    to_auth_status_response,
    to_quota_pools,
    to_session_config_option,
    to_session_info,
)
from agentpool_server.acp_server.delivery import PendingPrompt
from agentpool_server.acp_server.idempotency import idempotency_store
from agentpool_server.acp_server.replay import history_to_session_updates, whole_first
from agentpool_server.acp_server.session import (
    SessionClosedError,
    get_all_commands,
    merge_commands,
)
from agentpool_server.acp_server.session_manager import ACPSessionManager
from agentpool_server.acp_server.v2_output import acp_commands


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Generator

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.capabilities import AgentCapabilities
    from agentpool.agents.quota import QuotaStatus
    from agentpool.messaging import MessageHistory
    from agentpool_server.acp_server.server import ACPServer
    from agentpool_server.acp_server.session import ACPSession
    from agentpool_server.acp_server.v2_subagents import ChildSession, SubagentSessions

logger = get_logger(__name__)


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
    target._suppress_state_updates = True
    try:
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
    finally:
        target._suppress_state_updates = False


async def _set_mode(session: ACPSession, mode_id: str, *, category_id: str) -> None:
    """Switch a mode for ``session``, reporting unknown modes/categories as invalid params."""
    try:
        await session.set_mode(mode_id, category_id=category_id)
    except (UnknownModeError, UnknownCategoryError) as exc:
        raise RequestError.invalid_params({"details": str(exc)}) from exc


def _is_absolute_path(path: str) -> bool:
    """Whether ``path`` is an absolute POSIX or Windows path."""
    return bool(path) and (PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute())


def _validate_session_setup(
    params: v2.NewSessionRequest | v2.ResumeSessionRequest | v2.ForkSessionRequest,
) -> None:
    """Validate common session setup parameters before creating or looking up a session."""
    if not _is_absolute_path(params.cwd):
        raise RequestError.invalid_params({
            "cwd": params.cwd,
            "details": "cwd must be an absolute path",
        })
    if v2.is_set(params.additional_directories):
        for directory in params.additional_directories:
            if not _is_absolute_path(directory):
                raise RequestError.invalid_params({
                    "additionalDirectories": directory,
                    "details": "additionalDirectories entries must be absolute paths",
                })
    if v2.is_set(params.mcp_servers):
        seen_names: set[str] = set()
        for server in params.mcp_servers:
            if isinstance(server, v2.UnknownMcpServer):
                raise RequestError.invalid_params({
                    "details": f"Unsupported MCP transport: {server.type!r}"
                })
            if server.name in seen_names:
                raise RequestError.invalid_params({
                    "details": f"Duplicate MCP server name: {server.name!r}"
                })
            seen_names.add(server.name)
            if isinstance(server, v2.McpServerStdio) and not _is_absolute_path(server.command):
                msg = f"Stdio MCP server command must be an absolute path: {server.command!r}"
                raise RequestError.invalid_params({"details": msg})
    system_prompt_text(params.system_prompt)
    if v2.is_set(params.config_options) and params.config_options:
        seen_configs: set[str] = set()
        for option in params.config_options:
            if option.config_id in seen_configs:
                raise RequestError.invalid_params({
                    "configId": option.config_id,
                    "details": f"Duplicate initial config option: {option.config_id!r}",
                })
            seen_configs.add(option.config_id)


@dataclass(eq=False)  # Connections compare (and hash) by identity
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

    decider: decisions.Decider | None = None
    """Answers questions to decision models (see ``decisions``)."""

    sessions: ACPSessionManager | None = None
    """The sessions this connection attaches to: the server's (default), these, or (with
    neither) its own, closed with the connection since no other connection reaches them."""

    def __post_init__(self) -> None:
        """Initialize derived attributes and setup after field assignment."""
        self.client_capabilities: v2.ClientCapabilities = v2.ClientCapabilities()
        self.client_info: v2.Implementation | None = None
        manager = self.sessions or (self.server.session_manager if self.server else None)
        self._owns_sessions = manager is None
        self.session_manager = manager or ACPSessionManager(pool=self.agent_pool)
        self.tasks = TaskManager()
        """The connection's own tasks (sessions run theirs: they outlive it)."""
        self._initialized = False
        self._watching_connection = False
        self._joins: Counter[str] = Counter()
        """Requests under way that attach this connection to a session, by session ID."""
        self._pending_prompts: dict[str, set[PendingPrompt]] = {}
        """This connection's prompts waiting for insertion, by session."""
        self.closed = False
        """The client disconnected (``aclose``): sessions no longer attach here."""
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
        if self.server is not None:  # A pool swap from any connection reaches this one
            self.server.connections.add(self)

    async def _close_when_disconnected(self, wait_closed: Callable[[], Awaitable[Any]]) -> None:
        try:
            await wait_closed()
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        """The client disconnected: detach from its sessions, stop listening.

        The sessions go on without the connection: running turns end, queued prompts
        follow, requests for the user wait for the next connection (see
        ``ACPSessionManager``). Sessions only this connection could reach close.
        """
        self.closed = True
        if self.server is not None:
            self.server.connections.discard(self)
        self._watch_quota(None)
        for session in self.session_manager.active_sessions:
            if session.is_attached(self):
                self.session_manager.detach(session, self)
        await self.tasks.cancel_tasks()
        if self._owns_sessions:
            await self.session_manager.__aexit__(None, None, None)

    @property
    def subagents(self) -> SubagentSessions:
        """The child sessions (subagent runs) of the sessions."""
        return self.session_manager.subagents

    def _connection_gone(self) -> bool:
        """Whether the client disconnected (a cancelled request is not withdrawn then)."""
        return isinstance(self.conn, V2AgentSideConnection) and self.conn.connection.closed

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

    @property
    def agent_pool(self) -> AgentPool[Any]:
        """Get the agent pool from the default agent."""
        assert self.default_agent.agent_pool
        return self.default_agent.agent_pool

    # --- Client-bound calls (the attached sessions route theirs here) -----------------

    async def send_update(self, session_id: str, update: v2.SessionUpdate) -> None:
        """Send a v2 ``session/update`` notification to the client."""
        notification = v2.UpdateSessionNotification(session_id=session_id, update=update)
        await self.conn.session_update(notification)

    async def request_permission(
        self, params: v2.RequestPermissionRequest
    ) -> v2.RequestPermissionResponse:
        """Ask the client for permission."""
        return await self.conn.request_permission(params)

    async def create_elicitation(
        self, params: v2.CreateElicitationRequest
    ) -> v2.CreateElicitationResponse:
        """Ask the client for structured input."""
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
        capabilities = self.default_agent.capabilities
        reports_quota = capabilities.quota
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
                    fork=v2.SessionForkCapabilities() if capabilities.native_fork else MISSING,
                    status=v2.SessionStatusCapabilities(),
                    options=v2.SessionOptionsCapabilities(),
                    title=v2.SessionTitleCapabilities(),
                ),
                auth=v2.AgentAuthCapabilities(status=v2.AuthStatusCapabilities()),
                # The default agent's account (Claude Code, Codex, a nested ACP agent, ...)
                quota=v2.QuotaCapabilities() if reports_quota else MISSING,
                field_meta=given(self._extensions(capabilities)),
            ),
        )

    def _extensions(self, capabilities: AgentCapabilities) -> dict[str, Any] | None:
        """What the capabilities' ``_meta`` tells: voice calls, decision models."""
        meta = realtime.realtime_meta(capabilities) or {}
        if self.decider:
            meta[decisions.CAPABILITY] = self.decider.capability
        return meta or None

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
        """Voice calls (see ``realtime``) and decision models (see ``decisions``)."""
        self._require_initialized()
        match method:
            case realtime.START:
                start = realtime.parse_params(realtime.StartRealtimeParams, params)
                session = self._require_session(start.session_id)
                answer = await session.realtime.start(self, start.sdp)
                return {"sdp": answer}
            case realtime.STOP:
                stop = realtime.parse_params(realtime.StopRealtimeParams, params)
                await self._require_session(stop.session_id).realtime.stop()
                return {}
            case decisions.CREATE if self.decider:
                return await self.decider.create(params)
            case decisions.MODELS if self.decider:
                return await self.decider.models()
            case _:
                raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: Any) -> None:
        """Unknown extension notifications are ignored, as the protocol requires."""
        logger.debug("Ignoring extension notification", method=method)

    # --- Sessions ---------------------------------------------------------------------

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise RequestError.invalid_request({"details": "Connection not initialized"})

    def _require_session(self, session_id: str) -> ACPSession:
        """The active session, unless only other connections are attached to it.

        Raises:
            RequestError: The session is not active (``resource_not_found``), or active
                on other connections only (``invalid_request``)
        """
        if (session := self.session_manager.get_session(session_id)) is None:
            raise RequestError.session_not_found(session_id)
        self._refuse_elsewhere(session)
        return session

    def _refuse_elsewhere(self, session: ACPSession) -> None:
        """Reject a request for a session that is active on other connections only.

        Attached clients are equal (``MULTI_CLIENT.md``): one that wants to act on the
        session resumes it first. A session without a connection takes any.

        Raises:
            RequestError: This connection is not attached, others are (``invalid_request``)
        """
        if session.connections and not session.is_attached(self):
            details = f"Session {session.session_id!r} is active on another connection only"
            raise RequestError.invalid_request({"details": details})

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
            client_info=self.client_info,
            session_id=session_id,
            additional_directories=additional_dirs,
            system_prompt=system_prompt_text(params.system_prompt),
        )
        if v2.is_set(params.config_options) and params.config_options:
            try:
                await session.apply_initial_config_options(params.config_options)
            except BaseException:  # The client never learns of the session
                await self.session_manager.close_session(session.session_id)
                raise
        return session

    async def _open_stored_session(self, params: v2.ResumeSessionRequest) -> ACPSession:
        """Recreate a session from storage, attached to this connection.

        A session of the default agent's backend without a record in storage (one
        ``session/list`` lists from the backend, e.g. made by another client of an
        OpenCode server) gets one, bound to the backend session by its ID.

        Raises:
            RequestError: Neither storage nor the default agent's backend has the session.
        """
        session_id = params.session_id
        storage = self.session_manager.storage
        if stored := await storage.load_session(session_id):
            agent = self._stored_agent(stored.agent_name)
            return await self._create_session(params, session_id=session_id, agent=agent)
        agent = self.default_agent
        if not await agent.has_backend_session(session_id):
            raise RequestError.session_not_found(session_id)
        logger.info("Opening a backend session", session_id=session_id, agent=agent.name)
        session = await self._create_session(params, session_id=session_id, agent=agent)
        await storage.update_sdk_session_id(session_id, session_id)
        return session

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
        if pool_session is not None:
            return pool_session.history
        # Restored onto the agent's own session: what it emits between turns (a turn
        # another client of its backend drives) is this session's
        agent.bind_default_session(session.session_id)
        return agent.conversation

    def _schedule_session_setup(self, session: ACPSession, *, new: bool = False) -> None:
        """Send commands, load rules and workspace skills once the session response is out."""
        with use_session_environment(session.environment):
            self._start_session_tasks(session, new=new)

    def _start_session_tasks(self, session: ACPSession, *, new: bool) -> None:
        """Start the setup tasks of ``session`` (its own: a turn may wait for them)."""
        session.open_acp_mcp_servers()  # The client knows the session from here on
        tasks = session.tasks

        async def _send_commands_after_response() -> None:
            # Flush setup response before notifying available_commands (ACP-SESSION-207).
            await asyncio.sleep(0.05)
            await session.send_available_commands_update()

        tasks.create_task(_send_commands_after_response())
        tasks.create_task(session.register_mcp_prompts_as_commands())
        if new:
            session.rules_loading = tasks.create_task(session.agent.read_rules(session.cwd))
        if self.load_skills:
            coro = session.init_client_skills()
            name = f"init_client_skills_{session.session_id}"
            session.skills_loading = tasks.create_task(coro, name=name)

    def _commands(self, session: ACPSession) -> list[v2.AvailableCommand]:
        """The slash commands of ``session`` for a session response."""
        return session.output.available_commands(session.list_commands())

    async def new_session(self, params: v2.NewSessionRequest) -> v2.NewSessionResponse:
        """Create a new session."""
        self._require_initialized()
        _validate_session_setup(params)
        logger.info("Creating new session", default_agent=self.default_agent.name)
        session = await self._create_session(params)
        config_options = await session.config_options()
        commands = self._commands(session)
        await session.flushed(self)
        self._schedule_session_setup(session, new=True)
        session.tasks.create_task(session._register_prompt_hub_commands())
        logger.info("Created session", session_id=session.session_id)
        return v2.NewSessionResponse(
            session_id=session.session_id,
            config_options=config_options if config_options else MISSING,
            available_commands=commands,
        )

    async def resume_session(self, params: v2.ResumeSessionRequest) -> v2.ResumeSessionResponse:
        """Resume a session; with ``replayFrom``, replay history + ``replay_complete``.

        A session still active in this process (its turn may be running, other
        connections may be attached: they stay) is attached to this connection: it gets
        the history, the running turn's updates so far, ``replay_complete``, the current
        ``state_update``, then the live updates. Another session is restored from storage.
        """
        self._require_initialized()
        self._refuse_child(params.session_id, "session/resume")
        _validate_session_setup(params)
        if (
            v2.is_set(params.replay_from)
            and params.replay_from is not None
            and not isinstance(params.replay_from, v2.ReplayFromStart)
        ):
            raise RequestError.invalid_params({
                "details": f"Unsupported replayFrom cursor: {params.replay_from}"
            })
        replay = v2.is_set(params.replay_from) and params.replay_from is not None
        stored = await self.session_manager.storage.load_session(params.session_id)
        info_update = v2.SessionInfoUpdate(
            title=given(stored.title) if stored else MISSING,
            updated_at=given(stored.updated_at) if stored else MISSING,
        )
        # Clients opening a stored session together: the first restores it, the others join
        async with self.session_manager.opening(params.session_id):
            session = self.session_manager.get_session(params.session_id)
            if restored := session is None:
                try:
                    session = await self._resume_stored(params, info_update, replay=replay)
                except BaseException:  # Nobody may join a session restored halfway
                    await self.session_manager.close_session(params.session_id)
                    raise
                self.session_manager.client_closed.discard(params.session_id)
        mcp_servers = params.mcp_servers if v2.is_set(params.mcp_servers) else ()
        try:
            with self._joining(params.session_id):
                if not restored:
                    await self.session_manager.attach(
                        session, self, replay=replay, mcp_servers=mcp_servers or ()
                    )
                    await session.send_update(info_update, only=self)
                await session.flushed(self)  # Replay and session_info_update come first
                config_options = await session.config_options()
        except SessionClosedError:  # Its idle timeout closed it meanwhile: restore it
            logger.info("Session closed while resuming", session_id=params.session_id)
            return await self.resume_session(params)
        logger.info("Session resumed", session_id=params.session_id, restored=restored)
        return v2.ResumeSessionResponse(
            config_options=config_options if config_options else MISSING,
            available_commands=self._commands(session),
        )

    @contextlib.contextmanager
    def _joining(self, session_id: str) -> Generator[None]:
        """Around a request that attaches this connection, unless it is attached already.

        If it fails or is cancelled its client doesn't know that it is attached, so it
        would never leave: detach it again, unless another request attached it as well.
        """
        self._joins[session_id] += 1
        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            self._joins[session_id] -= 1
            session = self.session_manager.get_session(session_id)
            viewer = session.viewer(self) if session is not None else None
            if session is not None and viewer is not None:
                if succeeded:
                    viewer.confirmed = True
                elif not viewer.confirmed and not self._joins[session_id]:
                    self.session_manager.detach(session, self)
            if not self._joins[session_id]:
                del self._joins[session_id]

    async def _resume_stored(
        self, params: v2.ResumeSessionRequest, info_update: v2.SessionInfoUpdate, *, replay: bool
    ) -> ACPSession:
        """Restore a session from storage for this connection (and send it the replay)."""
        session = await self._open_stored_session(params)
        conversation = await self._restore_session(session, "resume")
        if replay:
            messages = list(conversation.chat_messages)
            replayed = (
                v2.UpdateSessionNotification(session_id=session.session_id, update=update)
                for update in history_to_session_updates(messages)
            )
            for notification in whole_first(replayed):
                await session.send_update(notification.update)
            await session.send_update(v2.ReplayComplete())
            logger.info(
                "Conversation replayed",
                session_id=params.session_id,
                message_count=len(messages),
            )
        await session.send_update(info_update)
        if (viewer := session.viewer(self)) is not None:
            viewer.confirmed = False  # Until the response
        # Not once this client has read its replay: the others' turns need the setup too
        self._schedule_session_setup(session)
        return session

    async def fork_session(self, params: v2.ForkSessionRequest) -> v2.ForkSessionResponse:
        """Fork an existing session."""
        self._require_initialized()
        self._refuse_child(params.session_id, "session/fork")
        _validate_session_setup(params)
        logger.info("Forking session", session_id=params.session_id)
        source = self.session_manager.get_session(params.session_id)
        if source is not None:
            agent = source.agent
        elif stored := await self.session_manager.storage.load_session(params.session_id):
            agent = self._stored_agent(stored.agent_name)
        else:
            raise RequestError.session_not_found(params.session_id)
        if v2.is_set(params.cursor_id) and params.cursor_id is not None:
            raise RequestError.invalid_params({
                "cursorId": params.cursor_id,
                "details": f"Unknown session cursor: {params.cursor_id}",
            })
        forked_id = await self._fork_history(params, agent)
        session = await self._create_session(params, session_id=forked_id, agent=agent)
        if source is not None:
            await _copy_config_options(source, session)
            if v2.is_set(params.config_options) and params.config_options:
                await session.apply_initial_config_options(params.config_options)
        config_options = await session.config_options()
        commands = self._commands(session)
        await session.flushed(self)
        self._schedule_session_setup(session)
        return v2.ForkSessionResponse(
            session_id=session.session_id,
            config_options=config_options if config_options else MISSING,
            available_commands=commands,
        )

    async def _fork_history(self, params: v2.ForkSessionRequest, agent: BaseAgent[Any, Any]) -> str:
        """Have the source's agent fork the source's history (and per-session settings)."""
        from agentpool.agents.exceptions import UnsupportedOperationError

        details = f"Agent {agent.name!r} cannot fork this session"
        if not agent.capabilities.native_fork or agent.agent_pool is None:
            raise RequestError.invalid_request({"details": details})
        sessions = agent.agent_pool.sessions
        source = await sessions.open(
            params.session_id, agent.name, cwd=params.cwd, agent_type=agent.AGENT_TYPE
        )
        try:
            with agent.use_session(source):
                forked = await agent.fork_session(session=source)
        except (UnsupportedOperationError, ValueError) as exc:
            raise RequestError.invalid_request({"details": details}) from exc
        return forked.session_id

    async def close_session(self, params: v2.CloseSessionRequest) -> v2.CloseSessionResponse:
        """Close a session on this connection; the last one to close it stops its work.

        While other connections are attached this one only leaves: closing ends a session
        on the connection, and its work goes on for the others. The requests for the user
        are withdrawn here, prompts of this connection not inserted yet are cancelled.
        """
        session_id = params.session_id
        self._refuse_child(session_id, "session/close")
        session = self.session_manager.get_session(session_id)
        if session is not None:
            self._refuse_elsewhere(session)
            if len(session.connections) > 1:
                prompts = self._pending_prompts.pop(session_id, set())
                await self.session_manager.leave(session, self, prompts.copy())
                logger.info("Left session", session_id=session_id)
                return v2.CloseSessionResponse()
        logger.info("Stopping session", session_id=session_id)
        self.session_manager.client_closed.add(session_id)
        await self.session_manager.close_session(session_id)
        logger.info("Session stopped", session_id=session_id)
        return v2.CloseSessionResponse()

    async def delete_session(self, params: v2.DeleteSessionRequest) -> v2.DeleteSessionResponse:
        """Delete a session, closing it first if it is active (on every connection)."""
        self._refuse_child(params.session_id, "session/delete")
        if (session := self.session_manager.get_session(params.session_id)) is not None:
            self._refuse_elsewhere(session)
        logger.info("Deleting session", session_id=params.session_id)
        await self.session_manager.delete_session(params.session_id)
        return v2.DeleteSessionResponse()

    async def list_sessions(self, params: v2.ListSessionsRequest) -> v2.ListSessionsResponse:
        """List available sessions."""
        self._require_initialized()
        if v2.is_set(params.cursor) and params.cursor is not None:
            raise RequestError.invalid_params({
                "cursor": params.cursor,
                "details": f"Invalid pagination cursor: {params.cursor!r}",
            })
        cwd_filter: str | None = None
        if v2.is_set(params.cwd) and params.cwd is not None:
            if not _is_absolute_path(params.cwd):
                raise RequestError.invalid_params({
                    "cwd": params.cwd,
                    "details": "cwd filter must be an absolute path",
                })
            cwd_filter = os.path.normpath(params.cwd)
        first_session = next(iter(self.session_manager._active.values()), None)
        agent = first_session.agent if first_session else self.default_agent
        logger.info("Listing sessions for agent", agent_name=agent.name)
        agent_sessions = await agent.list_sessions()
        if cwd_filter is not None:
            agent_sessions = [
                s for s in agent_sessions if s.cwd and os.path.normpath(s.cwd) == cwd_filter
            ]
        agent_sessions = sorted(
            agent_sessions,
            key=lambda s: s.updated_at or "",
            reverse=True,
        )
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
        raise RequestError.session_not_found(params.session_id)

    async def session_options(self, params: v2.SessionOptionsRequest) -> v2.SessionOptionsResponse:
        """Report the config options and commands a session has (or would start with)."""
        session_id = params.session_id if v2.is_set(params.session_id) else None
        self._refuse_child(session_id, "session/options")
        session = self.session_manager.get_session(session_id) if session_id else None
        if session is not None:
            options = await session.config_options()
            available: Any = self._commands(session)
        elif session_id is not None:
            stored = await self.session_manager.storage.load_session(session_id)
            if stored is None:
                raise RequestError.session_not_found(session_id)
            agent = self._stored_agent(stored.agent_name)
            options = await get_session_config_options(agent)
            commands = merge_commands(get_all_commands(debug=self.debug_commands), agent)
            available = acp_commands(commands)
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
        if not title:
            raise RequestError.invalid_params({"details": "Session title must not be empty"})
        session = self.session_manager.get_session(params.session_id)
        if session is None and not await self.session_manager.storage.load_session(
            params.session_id
        ):
            raise RequestError.session_not_found(params.session_id)
        await self.session_manager.storage.update_session_title(params.session_id, title)
        if session is not None:
            await session.send_update(v2.SessionInfoUpdate(title=title))
            await session.flushed(self)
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
        await session.flushed(self)  # Updates the change sent come first
        return v2.SetSessionConfigOptionResponse(config_options=config_options)

    # --- Prompt turns -----------------------------------------------------------------

    async def _recreate_session(self, session_id: str) -> ACPSession:
        """Recreate a session that is not active anymore (e.g. after a pool swap)."""
        stored = await self.session_manager.storage.load_session(session_id)
        if stored is None:
            raise RequestError.session_not_found(session_id)
        logger.info("Session not active, recreating", session_id=session_id)
        session = await self.session_manager.create_session(
            agent=self._stored_agent(stored.agent_name),
            cwd=stored.cwd or ".",
            acp_agent=self,
            session_id=session_id,
            client_info=self.client_info,
        )
        self._schedule_session_setup(session)
        return session

    async def session_for_prompt(self, session_id: str) -> ACPSession:
        """The active session, or the stored one recreated (e.g. after a pool swap).

        An active session this connection is not attached to is attached (without replay).

        Raises:
            RequestError: The session exists neither in memory nor in storage, or a client
                closed it and none resumed it since.
        """
        async with self.session_manager.opening(session_id):
            session = self.session_manager.get_session(session_id)
            if session is None:
                if session_id in self.session_manager.client_closed:
                    raise RequestError.session_not_found(session_id)
                return await self._recreate_session(session_id)
        if not session.is_attached(self):
            try:
                await self.session_manager.attach(session, self)
            except SessionClosedError:  # Its idle timeout closed it meanwhile
                return await self.session_for_prompt(session_id)
        return session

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
        with self._joining(params.session_id):
            return await self._prompt(params)

    async def _prompt(self, params: v2.PromptRequest) -> v2.PromptResponse:
        session = await self.session_for_prompt(params.session_id)
        delivery: v2.PromptDelivery = (
            params.delivery
            if v2.is_set(params.delivery) and params.delivery is not None
            else "steer"
        )
        key = params.idempotency_key if v2.is_set(params.idempotency_key) else None
        queue = session.delivery
        store = idempotency_store(self.session_manager.storage)
        waiting: PendingPrompt | None = None
        # The claim covers the decision and the insertion into the queue, not the wait:
        # a retry meanwhile (e.g. from the next connection) waits for the same prompt
        # through ``pending_with_key``, and can withdraw it
        async with store.claim(params.session_id, params.idempotency_key) as claim:
            if claim.message_id is not None:  # A retry: the message is already in
                return v2.PromptResponse(message_id=claim.message_id)
            if session.closed or not (session.is_attached(self) or self._connection_gone()):
                raise asyncio.CancelledError  # Its client closed the session meanwhile
            contents = session.convert_prompt(params.prompt)
            message_id = str(uuid.uuid4())
            if (waiting := queue.pending_with_key(key)) is not None:
                pass  # An earlier attempt is still waiting for its insertion
            elif queue.turn_running:
                waiting = PendingPrompt(
                    message_id=message_id,
                    raw_blocks=params.prompt,
                    contents=contents,
                    delivery=delivery,
                    record_claim=claim.record,
                    idempotency_key=key,
                )
                with self._withdrawable(session, waiting):
                    try:
                        await queue.enqueue_busy(
                            session,
                            waiting,
                            requires_action=session.requires_action,
                            send_update=session.send_update,
                        )
                    except asyncio.CancelledError:
                        if not waiting.committing or self._connection_gone():
                            raise
                        if (request := asyncio.current_task()) is not None:
                            request.uncancel()  # ``$/cancel_request`` came too late
                session.start_waiting_turns()  # The turn may have ended meanwhile
            else:
                session.begin_turn()  # Idle session: claim the turn slot before any await

                async def start() -> None:
                    message = v2.UserMessage(message_id=message_id, content=params.prompt)
                    try:
                        await session.send_update(message)
                        await claim.record(message_id)
                    except BaseException:
                        session.abandon_turn()
                        raise
                    if session.closed:  # Meanwhile: the message is in, but no turn runs
                        session.abandon_turn()
                    else:
                        session.start_turns(contents, user_message_id=message_id)

                await self._past_cancellation(start())
        if waiting is not None:
            with self._withdrawable(session, waiting):
                message_id = await queue.wait_or_withdraw(
                    waiting, keep_on_cancel=self._connection_gone
                )
        # Its user_message comes first
        await self._past_cancellation(session.flushed(self))
        return v2.PromptResponse(message_id=message_id)

    async def _past_cancellation(self, step: Coroutine[Any, Any, None]) -> None:
        """Finish ``step`` of an inserted prompt, whose ``session/prompt`` has to succeed.

        ``$/cancel_request`` comes too late for it and is ignored. If the request is
        cancelled because its connection went away, it ends cancelled after ``step``.
        """
        task = asyncio.create_task(step)
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled():
                    raise
                if self._connection_gone():
                    await asyncio.wait([task])
                    raise
                if (request := asyncio.current_task()) is not None:
                    request.uncancel()
        task.result()

    @contextlib.contextmanager
    def _withdrawable(self, session: ACPSession, pending: PendingPrompt) -> Generator[None]:
        """``pending`` is this connection's: closing the session here withdraws it."""
        prompts = self._pending_prompts.setdefault(session.session_id, set())
        prompts.add(pending)
        try:
            yield
        finally:
            prompts.discard(pending)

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
        self._refuse_elsewhere(session)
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
            session = self.session_manager.get_session(params.session_id)
            if session is not None and session.connections and not session.is_attached(self):
                logger.warning("Not cancelling a session of other connections")
            elif session is not None:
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

    async def _use_default_agent(self, agent: BaseAgent[Any, Any]) -> None:
        """New sessions use ``agent`` (the new pool's, after a swap); follow its quota."""
        self.default_agent = agent
        if self._quota_advertised:  # Follow the new agent's account
            self._watch_quota(agent if agent.capabilities.quota else None)
            if self._quota_agent is None:  # Its quota is unknown: no pools apply
                from agentpool.agents.quota import QuotaStatus

                await self._on_quota_changed(QuotaStatus())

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
        # The sessions of every connection: their agents belong to the old pool
        closed_count = await self.session_manager.close_all_sessions()
        logger.info("Closed sessions before pool swap", count=closed_count)
        new_agent = await self.server.swap_pool(config_path, agent_name)
        pool = new_agent.agent_pool
        assert pool
        self.session_manager.set_pool(pool)
        # Every open connection: their next session/new must not use the closed pool
        for connection in {self, *self.server.connections}:
            await connection._use_default_agent(new_agent)
        agent_names = list(pool.all_agents.keys())
        logger.info("Pool swap complete", agent_names=agent_names)
        return agent_names
