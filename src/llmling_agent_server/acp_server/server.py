"""ACP (Agent Client Protocol) server implementation for llmling-agent.

This module provides the main server class for exposing llmling agents via
the Agent Client Protocol. Supports both explicit configuration and deferred
pool creation with manifest detection from client filesystem.
"""

from __future__ import annotations

import asyncio
import functools
from typing import TYPE_CHECKING, Any, Self

import logfire

from acp import AgentSideConnection
from acp.stdio import stdio_streams
from llmling_agent import AgentPool
from llmling_agent.log import get_logger
from llmling_agent.models.manifest import AgentsManifest
from llmling_agent_server import BaseServer
from llmling_agent_server.acp_server.acp_agent import LLMlingACPAgent


if TYPE_CHECKING:
    from tokonomics.model_discovery import ProviderType
    from tokonomics.model_discovery.model_info import ModelInfo
    from upath.types import JoinablePathLike

    from acp import Client


logger = get_logger(__name__)

# Manifest file names to search for (in order of priority)
MANIFEST_FILE_NAMES = [
    "llmling-agent.yml",
    "llmling-agent.yaml",
    ".llmling-agent.yml",
    ".llmling-agent.yaml",
    "agents.yml",
    "agents.yaml",
]


class ACPServer(BaseServer):
    """ACP (Agent Client Protocol) server for llmling-agent using external library.

    Provides a bridge between llmling-agent's Agent system and the standard ACP
    JSON-RPC protocol using the external acp library for robust communication.

    Supports two modes:
    - Explicit configuration: Pool created at startup from config file
    - Deferred/discovery mode: Pool created lazily on first session, detecting
      manifest from client's working directory

    The actual client communication happens via the AgentSideConnection created
    when start() is called, which communicates with the external process over stdio.
    """

    def __init__(
        self,
        pool: AgentPool[Any] | None = None,
        *,
        name: str | None = None,
        file_access: bool = True,
        terminal_access: bool = True,
        providers: list[ProviderType] | None = None,
        debug_messages: bool = False,
        debug_file: str | None = None,
        debug_commands: bool = False,
        agent: str | None = None,
    ) -> None:
        """Initialize ACP server with optional configuration.

        Args:
            pool: Optional AgentPool containing available agents. If None, pool
                will be created lazily on first session from client's manifest.
            name: Optional Server name (auto-generated if None)
            file_access: Whether to support file access operations
            terminal_access: Whether to support terminal access operations
            providers: List of providers to use for model discovery (None = openrouter)
            debug_messages: Whether to enable debug message logging
            debug_file: File path for debug message logging
            debug_commands: Whether to enable debug slash commands for testing
            agent: Optional specific agent name to use (defaults to first agent)
        """
        super().__init__(pool, name=name, raise_exceptions=True)
        self.file_access = file_access
        self.terminal_access = terminal_access
        self.providers = providers or ["openrouter"]
        self.debug_messages = debug_messages
        self.debug_file = debug_file
        self.debug_commands = debug_commands
        self.agent = agent

        self._available_models: list[ModelInfo] = []
        self._models_initialized = False
        self._manifest: AgentsManifest | None = None
        self._pool_initialized = pool is not None

    @property
    def is_discovery_mode(self) -> bool:
        """Check if server is in discovery mode (no upfront config)."""
        return not self._pool_initialized

    @classmethod
    def from_config(
        cls,
        config_path: JoinablePathLike,
        *,
        file_access: bool = True,
        terminal_access: bool = True,
        providers: list[ProviderType] | None = None,
        debug_messages: bool = False,
        debug_file: str | None = None,
        debug_commands: bool = False,
        agent: str | None = None,
    ) -> Self:
        """Create ACP server from existing llmling-agent configuration.

        Args:
            config_path: Path to llmling-agent YAML config file
            file_access: Enable file system access
            terminal_access: Enable terminal access
            providers: List of provider types to use for model discovery
            debug_messages: Enable saving JSON messages to file
            debug_file: Path to debug file
            debug_commands: Enable debug slash commands for testing
            agent: Optional specific agent name to use (defaults to first agent)

        Returns:
            Configured ACP server instance with agent pool from config
        """
        manifest = AgentsManifest.from_file(config_path)
        pool = AgentPool(manifest=manifest)
        server = cls(
            pool,
            file_access=file_access,
            terminal_access=terminal_access,
            providers=providers,  # pyright: ignore[reportArgumentType]
            debug_messages=debug_messages,
            debug_file=debug_file or "acp-debug.jsonl" if debug_messages else None,
            debug_commands=debug_commands,
            agent=agent,
        )
        server._manifest = manifest
        agent_names = list(server.pool.agents.keys())  # type: ignore[union-attr]

        # Validate specified agent exists if provided
        if agent and agent not in agent_names:
            msg = f"Specified agent {agent!r} not found in config. Available agents: {agent_names}"
            raise ValueError(msg)

        server.log.info("Created ACP server with agent pool", agent_names=agent_names)
        if agent:
            server.log.info("ACP session agent", agent=agent)
        return server

    async def detect_and_load_manifest(self, cwd: str, client: Client) -> AgentsManifest | None:
        """Detect and load manifest from client's working directory.

        Searches for known manifest file names in the client's cwd using
        ACP's read_text_file capability.

        Args:
            cwd: Client's current working directory
            client: ACP client for file operations

        Returns:
            Loaded AgentsManifest or None if not found
        """
        from acp.acp_requests import ACPRequests

        requests = ACPRequests(client, session_id="manifest-detection")

        for filename in MANIFEST_FILE_NAMES:
            path = f"{cwd}/{filename}"
            try:
                content = await requests.read_text_file(path)
                if content:
                    self.log.info("Found manifest file", path=path)
                    manifest = AgentsManifest.from_yaml(content)
                    return manifest
            except Exception:
                # File doesn't exist or can't be read, try next
                continue

        self.log.debug("No manifest file found in cwd", cwd=cwd)
        return None

    async def get_or_create_pool(self, cwd: str, client: Client) -> AgentPool[Any]:
        """Get existing pool or create one from detected manifest.

        This is the lazy pool creation entry point. Called from new_session()
        when no pool exists yet.

        Args:
            cwd: Client's current working directory
            client: ACP client for file operations

        Returns:
            AgentPool (existing, from manifest, or minimal fallback)
        """
        # Return existing pool if already initialized
        if self._pool is not None:
            return self._pool

        # Try to detect and load manifest from client filesystem
        manifest = await self.detect_and_load_manifest(cwd, client)

        if manifest:
            self._manifest = manifest
            pool = AgentPool(manifest=manifest)
            self.log.info(
                "Created pool from detected manifest",
                agent_count=len(pool.agents),
                agents=list(pool.agents.keys()),
            )
        else:
            # Create minimal fallback pool
            pool = self._create_minimal_pool()
            self.log.info("Created minimal fallback pool")

        self.set_pool(pool)
        self._pool_initialized = True

        # Enter pool context since server context is already entered
        await pool.__aenter__()

        return pool

    def _create_minimal_pool(self) -> AgentPool[Any]:
        """Create a minimal fallback pool with a generic agent.

        Returns:
            AgentPool with a single general-purpose agent
        """
        from llmling_agent import Agent

        agent_name = self.agent or "llmling-agent"
        default_agent = Agent(
            name=agent_name,
            description="A general-purpose AI assistant",
            system_prompt=[
                "You are a helpful AI assistant that can help with various tasks.",
                "You have access to file operations and can assist with coding, writing,",
                " analysis, and more.",
                "Be concise but thorough in your responses.",
            ],
        )

        pool: AgentPool[Any] = AgentPool()
        pool.register(agent_name, default_agent)
        return pool

    async def _start_async(self) -> None:
        """Start the ACP server (blocking async - runs until stopped)."""
        if self._pool is not None:
            agent_names = list(self._pool.agents.keys())
            self.log.info("Starting ACP server on stdio", agent_names=agent_names)
        else:
            self.log.info("Starting ACP server on stdio (discovery mode - pool deferred)")

        await self._initialize_models()

        create_acp_agent = functools.partial(
            LLMlingACPAgent,
            server=self,
            available_models=self._available_models,
            file_access=self.file_access,
            terminal_access=self.terminal_access,
            debug_commands=self.debug_commands,
            default_agent=self.agent,
        )
        reader, writer = await stdio_streams()
        file = self.debug_file if self.debug_messages else None
        conn = AgentSideConnection(create_acp_agent, writer, reader, debug_file=file)
        self.log.info(
            "ACP server started",
            file_access=self.file_access,
            terminal_access=self.terminal_access,
            discovery_mode=self.is_discovery_mode,
        )
        try:
            while not self._shutdown_event.is_set():
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            self.log.info("ACP server shutdown requested")
            raise
        except KeyboardInterrupt:
            self.log.info("ACP server shutdown requested")
        except Exception:
            self.log.exception("Connection receive task failed")
        finally:
            await conn.close()

    @logfire.instrument("ACP: Initializing models.")
    async def _initialize_models(self) -> None:
        """Initialize available models using tokonomics model discovery."""
        from tokonomics.model_discovery import get_all_models

        if self._models_initialized:
            return
        try:
            self.log.info("Discovering available models...")
            self._available_models = await get_all_models(providers=self.providers)
            self._models_initialized = True
            self.log.info("Discovered models", count=len(self._available_models))
        except Exception:
            self.log.exception("Failed to discover models")
            self._available_models = []
        finally:
            self._models_initialized = True
