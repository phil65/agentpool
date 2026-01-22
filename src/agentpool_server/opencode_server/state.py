"""Server state management."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
import time
from typing import TYPE_CHECKING, Any

from agentpool.diagnostics.lsp_manager import LSPManager


if TYPE_CHECKING:
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.delegation import AgentPool
    from agentpool.models.manifest import AgentsManifest
    from agentpool_server.opencode_server.input_provider import OpenCodeInputProvider
    from agentpool_server.opencode_server.models import (
        Config,
        Event,
        MessageWithParts,
        QuestionInfo,
        Session,
        SessionStatus,
        Todo,
    )

# Type alias for async callback
OnFirstSubscriberCallback = Callable[[], Coroutine[Any, Any, None]]


@dataclass
class PendingQuestion:
    """Pending question awaiting user response."""

    session_id: str
    """Session that owns this question."""

    questions: list[QuestionInfo]
    """Questions to ask."""

    future: asyncio.Future[list[list[str]]]
    """Future that resolves when user answers."""

    tool: dict[str, str] | None = None
    """Optional tool context: {message_id, call_id}."""


@dataclass
class ServerState:
    """Shared state for the OpenCode server.

    Each session gets its own AgentPool for complete isolation.
    A default pool is used for server-level operations (listing sessions, etc.).
    """

    working_dir: str
    manifest: AgentsManifest
    main_agent_name: str | None = None
    start_time: float = field(default_factory=time.time)
    # Default pool for server-level operations (listing sessions, storage access)
    # This pool is NOT used for running agents - each session has its own
    _default_pool: AgentPool[Any] | None = field(default=None, repr=False)
    # Per-session pools - each session gets its own isolated pool
    session_pools: dict[str, AgentPool[Any]] = field(default_factory=dict)
    # Configuration (mutable runtime config)
    # Initialized after state creation
    config: Config | None = None
    # Active sessions cache (session_id -> OpenCode Session model)
    # This is a cache of sessions loaded from pool.sessions
    sessions: dict[str, Session] = field(default_factory=dict)
    session_status: dict[str, SessionStatus] = field(default_factory=dict)
    # Message storage (session_id -> messages)
    # Runtime cache - messages are also persisted via pool.storage
    messages: dict[str, list[MessageWithParts]] = field(default_factory=dict)
    # Reverted messages storage (session_id -> removed messages)
    # Stores messages removed during revert for unrevert operation
    reverted_messages: dict[str, list[MessageWithParts]] = field(default_factory=dict)
    # Todo storage (session_id -> todos)
    # Uses pool.todos for persistence
    todos: dict[str, list[Todo]] = field(default_factory=dict)
    # Input providers for permission handling (session_id -> provider)
    input_providers: dict[str, OpenCodeInputProvider] = field(default_factory=dict)
    # Question storage (question_id -> pending question info)
    pending_questions: dict[str, PendingQuestion] = field(default_factory=dict)
    # SSE event subscribers
    event_subscribers: list[asyncio.Queue[Event]] = field(default_factory=list)
    # Callback for first subscriber connection (e.g., for update check)
    on_first_subscriber: OnFirstSubscriberCallback | None = None
    _first_subscriber_triggered: bool = field(default=False, repr=False)
    # Background tasks (for cleanup on shutdown)
    background_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    # LSP manager for language server integration (initialized lazily)
    lsp_manager: LSPManager | None = None

    @property
    def pool(self) -> AgentPool[Any]:
        """Get the default pool for server-level operations."""
        if self._default_pool is None:
            msg = "Default pool not initialized - server lifespan not started"
            raise RuntimeError(msg)
        return self._default_pool

    @property
    def agent(self) -> BaseAgent[Any, Any]:
        """Get the main agent from the default pool.

        Note: For session-specific operations, use get_session_agent() instead.
        """
        return self.pool.main_agent

    def get_session_pool(self, session_id: str) -> AgentPool[Any] | None:
        """Get the pool for a specific session."""
        return self.session_pools.get(session_id)

    def get_session_agent(self, session_id: str) -> BaseAgent[Any, Any]:
        """Get the agent for a specific session.

        Raises:
            KeyError: If session doesn't have a pool
        """
        pool = self.session_pools.get(session_id)
        if pool is None:
            msg = f"No pool for session {session_id}"
            raise KeyError(msg)
        return pool.main_agent

    async def create_session_pool(self, session_id: str) -> AgentPool[Any]:
        """Create and initialize a new pool for a session.

        Args:
            session_id: The session identifier

        Returns:
            The initialized pool for this session
        """
        from agentpool import AgentPool

        pool = AgentPool(self.manifest, main_agent_name=self.main_agent_name)
        await pool.__aenter__()

        # Load agent rules from global and project locations
        await pool.main_agent.load_rules(self.working_dir)

        self.session_pools[session_id] = pool
        return pool

    async def close_session_pool(self, session_id: str) -> None:
        """Close and remove the pool for a session.

        Args:
            session_id: The session identifier
        """
        pool = self.session_pools.pop(session_id, None)
        if pool is not None:
            await pool.__aexit__(None, None, None)

    async def close_all_session_pools(self) -> None:
        """Close all session pools. Called during server shutdown."""
        for session_id in list(self.session_pools.keys()):
            await self.close_session_pool(session_id)

    def create_background_task(self, coro: Any, *, name: str | None = None) -> asyncio.Task[Any]:
        """Create and track a background task."""
        task = asyncio.create_task(coro, name=name)
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)
        return task

    async def cleanup_tasks(self) -> None:
        """Cancel and wait for all background tasks."""
        for task in self.background_tasks:
            task.cancel()
        if self.background_tasks:
            import asyncio

            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        self.background_tasks.clear()

    async def broadcast_event(self, event: Event) -> None:
        """Broadcast an event to all SSE subscribers."""
        print(f"Broadcasting event: {event.type} to {len(self.event_subscribers)} subscribers")
        for queue in self.event_subscribers:
            await queue.put(event)

    def get_or_create_lsp_manager(self) -> LSPManager:
        """Get or create the LSP manager.

        Creates the LSP manager lazily using the agent's execution environment.

        Returns:
            The LSP manager instance.

        Raises:
            RuntimeError: If the agent doesn't have an execution environment.
        """
        if self.lsp_manager is not None:
            return self.lsp_manager
        # Get the execution environment from the agent
        env = getattr(self.agent, "env", None)
        if env is None:
            raise RuntimeError("Agent does not have an execution environment for LSP")

        self.lsp_manager = LSPManager(env=env)
        self.lsp_manager.register_defaults()
        return self.lsp_manager
