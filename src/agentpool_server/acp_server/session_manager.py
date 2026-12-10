"""The ACP sessions of a server: they belong to it, connections attach to them.

A session outlives the connection that opened it (``DETACHED_SESSIONS.md``): a connection
that goes away detaches from its sessions, whose running turns go on. A session without a
connection is closed (it stays in storage, resumable) once it has been idle for
``idle_timeout`` seconds.
"""

import asyncio
import contextlib
from typing import TYPE_CHECKING, Any, Self

from aclientp.schema import v2

from agentpool.log import get_logger
from agentpool.mcp_server.shared import SharedMCPConnections
from agentpool.sessions import SessionData
from agentpool.utils.tasks import TaskManager
from agentpool_server.acp_server.client_link import DEFAULT_REQUEST_TIMEOUT
from agentpool_server.acp_server.session import ACPSession
from agentpool_server.acp_server.v2_subagents import SubagentSessions


if TYPE_CHECKING:
    from collections.abc import Sequence

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.storage.manager import SessionMetadataGeneratedEvent, StorageManager
    from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


logger = get_logger(__name__)

DEFAULT_IDLE_TIMEOUT = 1800.0
"""Seconds an idle session without a connection stays open (30 minutes)."""


class ACPSessionManager:
    """Manages ACP sessions, delegating persistence to pool's StorageManager.

    This is a thin coordinator that:
    - Creates and tracks active ACP sessions
    - Delegates session persistence to pool.storage (StorageManager)
    - Handles ACP-specific session initialization
    """

    def __init__(
        self,
        pool: AgentPool[Any],
        *,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        """Initialize ACP session manager.

        Args:
            pool: Agent pool containing StorageManager for persistence
            idle_timeout: Seconds an idle session without a connection stays open
                (0: closed as soon as it is idle and detached)
            request_timeout: Seconds a permission request or elicitation waits while
                no connection is attached, before it is refused
        """
        self._pool = pool
        self._active: dict[str, ACPSession] = {}
        self._lock = asyncio.Lock()
        self._command_update_task: asyncio.Task[None] | None = None
        self.client_mcp = SharedMCPConnections(name="client_mcp")
        """The MCP servers clients send with their sessions, shared by the sessions."""
        self.idle_timeout = idle_timeout
        self.request_timeout = request_timeout
        self.subagents = SubagentSessions()
        """The child sessions (subagent runs) of all sessions."""
        self.tasks = TaskManager()
        """Closing of idle sessions without a connection."""
        self._idle_timers: dict[str, asyncio.TimerHandle] = {}
        self._closing: dict[str, asyncio.Future[None]] = {}
        """Idle sessions being closed: reopening one waits until it is."""
        pool.storage.metadata_generated.connect(self._on_metadata_generated)
        logger.info("Initialized ACP session manager")

    @property
    def pool(self) -> AgentPool[Any]:
        """The pool the sessions' agents belong to."""
        return self._pool

    def set_pool(self, pool: AgentPool[Any]) -> None:
        """Serve the sessions of ``pool`` (after a pool swap closed the old pool's)."""
        with contextlib.suppress(ValueError):
            self._pool.storage.metadata_generated.disconnect(self._on_metadata_generated)
        self._pool = pool
        pool.storage.metadata_generated.connect(self._on_metadata_generated)

    async def _on_metadata_generated(self, event: SessionMetadataGeneratedEvent) -> None:
        """Tell the client of an active session its generated title."""
        session = self.get_session(event.session_id)
        if session is None or event.metadata.title is None:
            return
        await session.send_update(v2.SessionInfoUpdate(title=event.metadata.title))
        logger.info("Sent session title", session_id=event.session_id, title=event.metadata.title)

    # --- Connections ------------------------------------------------------------------

    async def attach(
        self,
        session: ACPSession,
        handler: AgentPoolACPAgent,
        *,
        replay: bool = False,
        mcp_servers: Sequence[v2.McpServer] = (),
    ) -> None:
        """Attach ``handler``'s connection to an active session (see ``ACPSession.attach``).

        Raises:
            SessionClosedError: The session closed meanwhile
            ConnectionError: ``handler``'s connection is gone
        """
        self._stop_idle_timer(session.session_id)
        try:
            await session.attach(handler, replay=replay, mcp_servers=mcp_servers)
        finally:
            # A timer armed while it waited (its turn ended) is stale once attached, and
            # one is due if it did not attach after all
            self._stop_idle_timer(session.session_id)
            self.session_idle(session)

    def detach(self, session: ACPSession, handler: AgentPoolACPAgent) -> None:
        """``handler``'s connection went away: the session goes on without it."""
        session.detach(handler)
        self.session_idle(session)

    def session_idle(self, session: ACPSession) -> None:
        """Start the idle timeout if ``session`` is idle and has no connection."""
        session_id = session.session_id
        if (
            self._active.get(session_id) is not session
            or session.acp_agent is not None
            or session.delivery.turn_running
            or session_id in self._idle_timers
        ):
            return
        loop = asyncio.get_running_loop()
        self._idle_timers[session_id] = loop.call_later(
            self.idle_timeout, self._close_if_idle, session
        )

    def _close_if_idle(self, session: ACPSession) -> None:
        session_id = session.session_id
        self._idle_timers.pop(session_id, None)
        if (
            self._active.get(session_id) is not session
            or session.acp_agent is not None
            or session.delivery.turn_running
        ):
            return
        logger.info("Closing idle session without a connection", session=session_id)
        # Inactive at once: a resume from now on restores it from storage (once closed)
        del self._active[session_id]
        self.tasks.create_task(self._close(session), name=f"close-idle-{session_id}")

    def _closing_now(self, session_id: str) -> asyncio.Future[None]:
        closed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._closing[session_id] = closed
        return closed

    async def _close(self, session: ACPSession, closed: asyncio.Future[None] | None = None) -> None:
        """Close an inactive session; reopening it waits until it is closed.

        Its close removes what the session ID names in the pool (its pool session, file
        changes, permission callbacks): a new session of the same ID must come after.
        Closed in the caller's task: a session closed from its own turn (``/switch-pool``)
        does not cancel the caller.
        """
        session_id = session.session_id
        closed = closed or self._closing_now(session_id)
        try:
            await session.close()
        finally:
            closed.set_result(None)
            if self._closing.get(session_id) is closed:
                del self._closing[session_id]

    async def _closed(self, session_id: str) -> None:
        """Wait until a session being closed is closed."""
        if (closing := self._closing.get(session_id)) is not None:
            await asyncio.wait({closing})

    def _stop_idle_timer(self, session_id: str) -> None:
        if (timer := self._idle_timers.pop(session_id, None)) is not None:
            timer.cancel()

    @property
    def storage(self) -> StorageManager:
        """Get the pool's storage manager for persistence."""
        return self._pool.storage

    async def create_session(
        self,
        agent: BaseAgent[Any, Any],
        cwd: str,
        acp_agent: AgentPoolACPAgent,
        mcp_servers: Sequence[v2.McpServer] | None = None,
        session_id: str | None = None,
        client_capabilities: v2.ClientCapabilities | None = None,
        client_info: v2.Implementation | None = None,
        additional_directories: Sequence[str] = (),
        system_prompt: str | None = None,
    ) -> ACPSession:
        """Create a new ACP session.

        Args:
            agent: The agent instance to use for this session
            cwd: Working directory for the session
            acp_agent: ACP agent handler
            mcp_servers: Optional MCP server configurations
            session_id: Optional specific session ID (generated if None)
            client_capabilities: Client capabilities from ``initialize``
            client_info: Client implementation info (name, version)
            additional_directories: Additional workspace roots
            system_prompt: Client-provided system instructions

        Returns:
            The created session

        Raises:
            ValueError: A session with this ID is already active
        """
        from agentpool.utils.identifiers import generate_session_id

        if session_id is not None:
            await self._closed(session_id)
        async with self._lock:
            if session_id is None:
                session_id = generate_session_id()

            if session_id in self._active:
                logger.warning("Session ID already exists", session_id=session_id)
                msg = f"Session {session_id} already exists"
                raise ValueError(msg)
            # Persist session data. A loaded/resumed session keeps its stored record
            # (title, creation time, SDK session id, ...) and only gets refreshed.
            metadata = {"protocol": "acp", "mcp_server_count": len(mcp_servers or [])}
            if stored := await self.storage.load_session(session_id):
                data = stored.with_agent(agent.name).with_metadata(**metadata)
                data = data.model_copy(update={"cwd": cwd or stored.cwd})
            else:
                data = SessionData(
                    session_id=session_id, agent_name=agent.name, cwd=cwd, metadata=metadata
                )
            await self.storage.save_session(data)
            session = ACPSession(
                session_id=session_id,
                agent=agent,
                cwd=cwd,
                mcp_servers=mcp_servers,
                additional_directories=additional_directories,
                system_prompt=system_prompt,
                acp_agent=acp_agent,
                client_capabilities=client_capabilities or v2.ClientCapabilities(),
                client_info=client_info,
                manager=self,
                subagents=self.subagents,
                request_timeout=self.request_timeout,
            )
            session.register_update_callback(self._on_commands_updated)
            await session.initialize()
            await session.initialize_mcp_servers()
            self._active[session_id] = session
            if acp_agent.closed is True:  # Its disconnect detached the others already
                self.detach(session, acp_agent)
            logger.info("Created ACP session", session_id=session_id, agent=agent.name)
        return session

    def get_session(self, session_id: str) -> ACPSession | None:
        """Get an active session by ID."""
        return self._active.get(session_id)

    async def resume_session(
        self,
        session_id: str,
        acp_agent: AgentPoolACPAgent,
        client_capabilities: v2.ClientCapabilities | None = None,
        client_info: v2.Implementation | None = None,
    ) -> ACPSession | None:
        """Resume a session from storage.

        Args:
            session_id: Session identifier
            acp_agent: ACP agent handler
            client_capabilities: Client capabilities
            client_info: Client implementation info (name, version)

        Returns:
            Resumed ACPSession if found, None otherwise
        """
        await self._closed(session_id)
        async with self._lock:
            if session_id in self._active:
                return self._active[session_id]
            data = await self.storage.load_session(session_id)
            if data is None:
                logger.warning("Session not found in store", session_id=session_id)
                return None

            if data.agent_name not in self._pool.all_agents:
                msg = "Session agent no longer exists"
                logger.warning(msg, session_id=session_id, agent=data.agent_name)
                return None
            agent = self._pool.all_agents[data.agent_name]
            session = ACPSession(
                session_id=session_id,
                agent=agent,
                cwd=data.cwd or "",
                mcp_servers=None,
                acp_agent=acp_agent,
                client_capabilities=client_capabilities or v2.ClientCapabilities(),
                client_info=client_info,
                manager=self,
                subagents=self.subagents,
                request_timeout=self.request_timeout,
            )
            session.register_update_callback(self._on_commands_updated)
            await session.initialize()
            self._active[session_id] = session
            logger.info("Resumed ACP session", session_id=session_id)
            return session

    async def close_session(self, session_id: str, *, delete: bool = False) -> None:
        """Close and optionally delete a session.

        Args:
            session_id: Session identifier to close
            delete: Whether to also delete from persistent storage
        """
        async with self._lock:
            session = self._active.pop(session_id, None)
        self._stop_idle_timer(session_id)
        if session:
            await self._close(session)
            logger.info("Closed ACP session", session_id=session_id)
        await self._closed(session_id)  # Closing for its idle timeout, maybe
        if delete:
            await self.storage.delete_session(session_id)
            logger.info("Deleted session from store", session_id=session_id)

    async def update_session_agent(self, session_id: str, agent_name: str) -> None:
        """Update the agent for a session and persist.

        Args:
            session_id: Session identifier
            agent_name: New agent name
        """
        if not self._active.get(session_id):
            return
        data = await self.storage.load_session(session_id)
        if data:
            updated = data.with_agent(agent_name)
            await self.storage.save_session(updated)

    async def list_sessions(self, *, active_only: bool = False) -> list[str]:
        """List session IDs.

        Args:
            active_only: Only return currently active sessions

        Returns:
            List of session IDs
        """
        if active_only:
            return list(self._active.keys())

        return await self.storage.list_session_ids()

    async def close_all_sessions(self) -> int:
        """Close all active sessions.

        This is used during pool hot-switching to cleanly shut down
        all sessions before swapping the pool.

        Returns:
            Number of sessions that were closed
        """
        async with self._lock:
            sessions = list(self._active.values())
            self._active.clear()
        for session_id in list(self._idle_timers):
            self._stop_idle_timer(session_id)
        closing = [(session, self._closing_now(session.session_id)) for session in sessions]
        closed_count = 0
        for session, closed in closing:
            try:
                await self._close(session, closed)
                closed_count += 1
            except Exception:
                logger.exception("Error closing session", session=session.session_id)
        logger.info("Closed all sessions.", count=closed_count)
        return closed_count

    async def __aenter__(self) -> Self:
        """Async context manager entry."""
        return self

    @property
    def active_sessions(self) -> list[ACPSession]:
        """The open sessions (attached to a connection or not)."""
        return list(self._active.values())

    async def __aexit__(self, *args: object) -> None:
        """Async context manager exit - close all active sessions."""
        with contextlib.suppress(ValueError):
            self._pool.storage.metadata_generated.disconnect(self._on_metadata_generated)
        if (task := self._command_update_task) is not None:
            self._command_update_task = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        count = await self.close_all_sessions()  # Stops the idle timers first
        await self.tasks.complete_tasks()  # Sessions closing for their idle timeout
        await self.client_mcp.close()
        logger.info("Closed all %d ACP sessions", count)

    def _on_commands_updated(self) -> None:
        """Handle command updates by notifying all active sessions."""
        if (previous := self._command_update_task) is not None and not previous.done():
            previous.cancel()
        task = asyncio.create_task(self._update_all_sessions_commands())
        self._command_update_task = task

    async def _update_all_sessions_commands(self) -> None:
        """Update available commands for all active sessions."""
        async with self._lock:
            for session in self._active.values():
                try:
                    await session.send_available_commands_update()
                except Exception:
                    msg = "Failed to update commands"
                    logger.exception(msg, session_id=session.session_id)
