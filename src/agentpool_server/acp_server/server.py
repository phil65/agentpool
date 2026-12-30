"""ACP (Agent Client Protocol) server implementation for agentpool.

This module provides the main server class for exposing AgentPool via
the Agent Client Protocol (ACP v2 core; v1 clients are served transparently
through ``aclientp``'s agent-side v1 adapter).
"""

import asyncio
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Self
import weakref

from aclientp import serve

from agentpool import AgentPool
from agentpool.log import get_logger
from agentpool.models.manifest import AgentsManifest
from agentpool_server import BaseServer
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from agentpool_server.acp_server.client_link import DEFAULT_REQUEST_TIMEOUT
from agentpool_server.acp_server.decisions import create_decider
from agentpool_server.acp_server.session_manager import DEFAULT_IDLE_TIMEOUT, ACPSessionManager


if TYPE_CHECKING:
    from aclientp import Transport
    from aclientp.v2.agent import AgentSideConnection as V2AgentSideConnection
    from upathtools import JoinablePathLike

    from agentpool.agents.base_agent import BaseAgent


logger = get_logger(__name__)


class ACPServer(BaseServer):
    """ACP (Agent Client Protocol) server for agentpool.

    Exposes AgentPool over ACP v2 via ``aclientp.serve(v2_agent=...)``;
    v1 clients are automatically adapted by ``aclientp.v1_adapter``.

    The sessions belong to the server (``session_manager``), not to a connection: a
    client that disconnects leaves its turns running and can resume them later
    (``DETACHED_SESSIONS.md``).
    """

    def __init__(
        self,
        pool: AgentPool[Any],
        *,
        name: str | None = None,
        debug_messages: bool = False,
        debug_file: str | None = None,
        debug_commands: bool = False,
        agent: str | None = None,
        load_skills: bool = True,
        config_path: str | None = None,
        transport: Transport = "stdio",
        detached_session_timeout: float = DEFAULT_IDLE_TIMEOUT,
        detached_request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        decision_model: str | None = None,
    ) -> None:
        """Initialize ACP server with configuration.

        Args:
            pool: AgentPool containing available agents
            name: Optional Server name (auto-generated if None)
            debug_messages: Whether to enable debug message logging
            debug_file: File path for debug message logging
            debug_commands: Whether to enable debug slash commands for testing
            agent: Optional specific agent name to use (defaults to first agent)
            load_skills: Whether to load workspace skills from .claude/skills and .agents/skills
            config_path: Path to the configuration file (for tracking/hot-switching)
            transport: Transport configuration ("stdio", "websocket", "http", or transport object)
            detached_session_timeout: Seconds an idle session without a connection stays
                open (0: closed as soon as it is idle); it stays resumable from storage
            detached_request_timeout: Seconds a permission request or elicitation waits
                while no connection is attached, before it is refused
            decision_model: Decision model that clients can ask (pydantic-ai's name for it,
                e.g. "openrouter-decisions:liquid/d1.2"); they can name others of its provider
        """
        super().__init__(pool, name=name, raise_exceptions=True)
        self.session_manager = ACPSessionManager(
            pool, idle_timeout=detached_session_timeout, request_timeout=detached_request_timeout
        )
        """The sessions of all connections."""
        self.connections: weakref.WeakSet[AgentPoolACPAgent] = weakref.WeakSet()
        """The open connections (a pool swap gives each the new default agent)."""
        self.debug_messages = debug_messages
        self.debug_file = debug_file
        self.debug_commands = debug_commands
        self.agent = agent
        self.load_skills = load_skills
        self.config_path = config_path
        self.transport: Transport = transport
        self.decider = create_decider(decision_model) if decision_model else None

    @classmethod
    def from_config(
        cls,
        config: JoinablePathLike | AgentsManifest,
        *,
        debug_messages: bool = False,
        debug_file: str | None = None,
        debug_commands: bool = False,
        agent: str | None = None,
        load_skills: bool = True,
        transport: Transport = "stdio",
        detached_session_timeout: float = DEFAULT_IDLE_TIMEOUT,
        detached_request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        decision_model: str | None = None,
    ) -> Self:
        """Create ACP server from configuration path or manifest.

        Args:
            config: Path to YAML config file or pre-loaded AgentsManifest
            debug_messages: Enable saving JSON messages to file
            debug_file: Path to debug file
            debug_commands: Enable debug slash commands for testing
            agent: Optional specific agent name to use (defaults to first agent)
            load_skills: Whether to load workspace skills from .claude/skills and .agents/skills
            transport: Transport configuration ("stdio", "websocket", "http", or transport object)
            detached_session_timeout: Seconds an idle session without a connection stays open
            detached_request_timeout: Seconds a request for the user waits without a connection
            decision_model: Decision model that clients can ask

        Returns:
            Configured ACP server instance with agent pool
        """
        pool = AgentPool(manifest=config, main_agent_name=agent)
        config_path = config.config_file_path if isinstance(config, AgentsManifest) else str(config)

        server = cls(
            pool,
            debug_messages=debug_messages,
            debug_file=debug_file or "acp-debug.jsonl" if debug_messages else None,
            debug_commands=debug_commands,
            agent=agent,
            load_skills=load_skills,
            config_path=config_path,
            transport=transport,
            detached_session_timeout=detached_session_timeout,
            detached_request_timeout=detached_request_timeout,
            decision_model=decision_model,
        )
        agent_names = list(server.pool.all_agents.keys())

        if agent and agent not in pool.manifest.agents:
            msg = f"Specified agent {agent!r} not found in config. Available agents: {agent_names}"
            raise ValueError(msg)

        server.log.info("Created ACP server", agent_names=agent_names, config_path=config_path)
        if agent:
            server.log.info("ACP session agent", agent=agent)
        return server

    def _resolve_default_agent(self) -> BaseAgent[Any, Any]:
        """Resolve the default agent from name or get pool's default agent.

        Returns:
            The resolved agent instance

        Raises:
            RuntimeError: If no agents are available
            ValueError: If specified agent doesn't exist
        """
        if self.agent:
            if self.agent not in self.pool.all_agents:
                raise ValueError(f"Agent {self.agent!r} not found in pool")
            return self.pool.all_agents[self.agent]
        return self.pool.main_agent

    async def _start_async(self) -> None:
        """Start the ACP server (blocking async - runs until stopped)."""
        transport_name = (
            type(self.transport).__name__ if not isinstance(self.transport, str) else self.transport
        )
        self.log.info("Starting ACP server", transport=transport_name)
        default_agent = self._resolve_default_agent()
        self.log.info("Using default agent", agent=default_agent.name)

        # Resolved per connection so connections after swap_pool see the new pool's agent
        def create_acp_agent(conn: V2AgentSideConnection) -> AgentPoolACPAgent:
            return AgentPoolACPAgent(
                conn,
                default_agent=self._resolve_default_agent(),
                debug_commands=self.debug_commands,
                load_skills=self.load_skills,
                server=self,
                decider=self.decider,
            )

        debug_file = self.debug_file if self.debug_messages else None
        self.log.info("ACP server started")
        try:
            async with self.decider or nullcontext():
                await serve(
                    transport=self.transport,
                    v2_agent=create_acp_agent,
                    shutdown_event=self._shutdown_event,
                    debug_file=debug_file,
                )
        except asyncio.CancelledError:
            self.log.info("ACP server shutdown requested")
            raise
        except KeyboardInterrupt:
            self.log.info("ACP server shutdown requested")
        except Exception:
            self.log.exception("ACP server error")
        finally:
            await self.session_manager.__aexit__(None, None, None)

    async def swap_pool(
        self, config_path: str, agent_name: str | None = None
    ) -> BaseAgent[Any, Any]:
        """Swap the current pool with a new one from config.

        Args:
            config_path: Path to the new agent configuration file
            agent_name: Optional specific agent name to use as default

        Returns:
            The resolved default agent instance from the new pool

        Raises:
            ValueError: If config is invalid or specified agent not found
            FileNotFoundError: If config file doesn't exist
        """
        self.log.info("Loading new pool configuration", config_path=config_path)
        new_manifest = AgentsManifest.from_file(config_path)
        new_pool = AgentPool(manifest=new_manifest)
        agent_names = list(new_pool.all_agents.keys())
        if not agent_names:
            msg = "New configuration contains no agents"
            raise ValueError(msg)
        if agent_name and agent_name not in agent_names:
            msg = f"Agent {agent_name!r} not found in new config. Available: {agent_names}"
            raise ValueError(msg)
        try:
            await new_pool.__aenter__()
        except Exception as e:
            self.log.exception("Failed to initialize new pool")
            msg = f"Failed to initialize new pool: {e}"
            raise ValueError(msg) from e
        old_pool = self.pool
        try:
            await old_pool.__aexit__(None, None, None)
        except Exception:
            self.log.exception("Error closing old pool (continuing with swap)")
        self.pool = new_pool
        self.agent = agent_name
        self.config_path = config_path
        default_agent = self._resolve_default_agent()
        self.log.info(
            "Pool swapped successfully", agent_names=agent_names, default_agent=default_agent.name
        )
        return default_agent
