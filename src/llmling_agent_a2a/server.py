"""Main A2A server implementation for llmling-agent."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated, Any

from llmling_agent.log import get_logger
from llmling_agent_a2a.wrappers import A2AAgentWrapper, A2ATeamWrapper


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from a2a.types import Message
    from beeai_sdk.server.context import RunContext

    from llmling_agent import Agent, StructuredAgent
    from llmling_agent.delegation.base_team import BaseTeam


logger = get_logger(__name__)


class A2AServer:
    """A2A Server for llmling-agent integration.

    Provides a bridge between llmling-agent's Agent system and the A2A protocol,
    allowing llmling agents to be exposed as A2A-compatible services for BeeAI v0.3.x+.
    """

    def __init__(self, *, host: str = "localhost", port: int = 8000):
        """Initialize A2A server.

        Args:
            host: Host to bind the server to
            port: Port to bind the server to
        """
        try:
            from beeai_sdk.server import Server
        except ImportError as e:
            msg = "beeai-sdk is required for A2A server functionality"
            raise ImportError(msg) from e

        self._a2a_server = Server()
        self.host = host
        self.port = port
        self._agents: dict[str, Agent[Any] | StructuredAgent[Any, Any]] = {}
        self._teams: dict[str, BaseTeam[Any, Any]] = {}
        self._wrappers: dict[str, A2AAgentWrapper | A2ATeamWrapper] = {}

    def agent(
        self,
        agent: Agent[Any] | StructuredAgent[Any, Any] | None = None,
        *,
        name: str | None = None,
        default_input_modes: list[str] | None = None,
        default_output_modes: list[str] | None = None,
        streaming: bool = True,
        session_management: bool = True,
        tool_integration: bool = True,
        detail: dict[str, Any] | None = None,
        skills: list[dict[str, Any]] | None = None,
    ) -> Callable[..., Any]:
        """Register a llmling Agent as an A2A agent.

        Args:
            agent: llmling Agent to register (can be provided via decorator)
            name: Optional name override for the agent
            default_input_modes: Input modes supported (text, application/pdf, etc.)
            default_output_modes: Output modes supported
            streaming: Whether to enable streaming responses
            session_management: Whether to handle A2A session state
            tool_integration: Whether to integrate tools with BeeAI framework
            detail: Agent detail information for A2A
            skills: Agent skills for A2A registration

        Returns:
            Decorator function or registered agent function

        Example:
            ```python
            server = A2AServer()

            # Method 1: Direct registration
            my_agent = Agent("my-agent", model="gpt-4")
            server.agent(my_agent, name="chat_agent")

            # Method 2: Decorator
            @server.agent(name="expert_agent", streaming=False)
            def create_expert():
                return Agent("expert", model="gpt-4", tools=["search"])
            ```
        """

        def decorator(
            agent_or_factory: Agent[Any]
            | StructuredAgent[Any, Any]
            | Callable[[], Agent[Any]],
        ) -> Callable[[Message, RunContext], Any]:
            # Handle different input types
            if callable(agent_or_factory) and not hasattr(agent_or_factory, "run"):
                # It's a factory function
                actual_agent = agent_or_factory()
            else:
                # It's an agent instance
                actual_agent = agent_or_factory  # type: ignore[assignment]

            agent_name = name or actual_agent.name

            # Create wrapper
            wrapper = A2AAgentWrapper(
                actual_agent,  # type: ignore[arg-type]
                streaming=streaming,
                session_management=session_management,
                tool_integration=tool_integration,
            )

            # Store references
            self._agents[agent_name] = actual_agent  # type: ignore[assignment]
            self._wrappers[agent_name] = wrapper

            # Prepare A2A registration parameters
            from llmling_agent_a2a.converters import format_agent_detail_tools

            # Default input/output modes
            input_modes = default_input_modes or ["text", "text/plain"]
            output_modes = default_output_modes or ["text", "text/plain"]

            # Build agent detail
            agent_detail = detail or {}
            if not agent_detail.get("interaction_mode"):
                agent_detail["interaction_mode"] = "multi-turn"
            if not agent_detail.get("version"):
                agent_detail["version"] = "1.0.0"

            # Format tools for A2A
            if hasattr(actual_agent, "tools") and actual_agent.tools:
                agent_detail.setdefault(
                    "tools", format_agent_detail_tools(actual_agent.tools)
                )

            # Build skills
            agent_skills = skills or []
            if not agent_skills and hasattr(actual_agent, "description"):
                agent_skills = [
                    {
                        "id": "chat",
                        "name": "Chat",
                        "description": actual_agent.description or f"Agent: {agent_name}",
                        "tags": ["Chat"],
                        "examples": ["Hello!", "How can you help me?"],
                    }
                ]

            # Register with A2A server using extensions
            @self._a2a_server.agent(
                name=agent_name,
                default_input_modes=input_modes,
                default_output_modes=output_modes,
                detail=agent_detail,
                skills=agent_skills,
            )
            async def a2a_agent_func(
                message: Message,
                context: RunContext,
                trajectory: Annotated[
                    Any,
                    "TrajectoryExtensionServer",  # Will be properly typed when imported
                ] = None,
                citation: Annotated[
                    Any, "CitationExtensionServer"  # Will be properly typed when imported
                ] = None,
                llm_ext: Annotated[
                    Any,
                    "LLMServiceExtensionServer",  # Will be properly typed when imported
                ] = None,
            ):
                async for result in wrapper(
                    message, context, trajectory, citation, llm_ext
                ):
                    yield result

            return a2a_agent_func

        # Handle direct registration vs decorator usage
        if agent is not None:
            return decorator(agent)
        return decorator

    def team(
        self,
        team: BaseTeam[Any, Any] | None = None,
        *,
        name: str | None = None,
        orchestration_mode: str = "sequential",
        default_input_modes: list[str] | None = None,
        default_output_modes: list[str] | None = None,
        detail: dict[str, Any] | None = None,
        skills: list[dict[str, Any]] | None = None,
    ) -> Callable[..., Any]:
        """Register a llmling Team as an A2A orchestrator.

        Args:
            team: llmling Team/TeamRun to register
            name: Optional name override for the team
            orchestration_mode: How to orchestrate ('sequential', 'parallel')
            default_input_modes: Input modes supported
            default_output_modes: Output modes supported
            detail: Agent detail information
            skills: Team skills for A2A registration

        Returns:
            Decorator function or registered team function
        """

        def decorator(
            team_or_factory: BaseTeam[Any, Any] | Callable[[], BaseTeam[Any, Any]],
        ) -> Callable[[Message, RunContext], Any]:
            # Handle different input types
            if callable(team_or_factory) and not hasattr(team_or_factory, "run"):
                # It's a factory function
                actual_team = team_or_factory()
            else:
                # It's a team instance
                actual_team = team_or_factory

            team_name = name or getattr(actual_team, "name", "team")

            # Create wrapper
            wrapper = A2ATeamWrapper(
                actual_team,
                orchestration_mode=orchestration_mode,
            )

            # Store references
            self._teams[team_name] = actual_team  # type: ignore[assignment]
            self._wrappers[team_name] = wrapper

            # Prepare A2A registration
            input_modes = default_input_modes or ["text", "text/plain"]
            output_modes = default_output_modes or ["text", "text/plain"]

            team_detail = detail or {
                "interaction_mode": "multi-turn",
                "version": "1.0.0",
                "orchestration_mode": orchestration_mode,
            }

            team_skills = skills or [
                {
                    "id": "orchestration",
                    "name": "Team Orchestration",
                    "description": f"Team orchestration in {orchestration_mode} mode",
                    "tags": ["Orchestration", orchestration_mode.title()],
                    "examples": ["Process this request through the team pipeline"],
                }
            ]

            @self._a2a_server.agent(
                name=team_name,
                default_input_modes=input_modes,
                default_output_modes=output_modes,
                detail=team_detail,
                skills=team_skills,
            )
            async def a2a_team_func(
                message: Message,
                context: RunContext,
                trajectory: Annotated[Any, "TrajectoryExtensionServer"] = None,
                citation: Annotated[Any, "CitationExtensionServer"] = None,
                llm_ext: Annotated[Any, "LLMServiceExtensionServer"] = None,
            ):
                async for result in wrapper(
                    message, context, trajectory, citation, llm_ext
                ):
                    yield result

            return a2a_team_func

        # Handle direct registration vs decorator usage
        if team is not None:
            return decorator(team)
        return decorator

    @classmethod
    async def from_config(
        cls,
        config_path: str | Path,
        *,
        host: str = "localhost",
        port: int = 8000,
        streaming: bool = True,
        session_management: bool = True,
        tool_integration: bool = True,
        **kwargs: Any,
    ) -> A2AServer:
        """Create A2A server from existing llmling-agent configuration.

        Args:
            config_path: Path to llmling-agent YAML config file
            host: Host to bind server to
            port: Port to bind server to
            streaming: Enable streaming responses for all agents
            session_management: Enable A2A session management for all agents
            tool_integration: Enable tool integration for all agents
            **kwargs: Additional server initialization parameters

        Returns:
            Configured A2A server instance with agents from config
        """
        # Load the existing agent manifest
        from pathlib import Path

        from llmling_agent.models.manifest import AgentsManifest
        from llmling_agent_a2a.converters import format_agent_detail_tools

        config_str = Path(config_path).read_text()
        manifest = AgentsManifest.from_yaml(config_str)

        # Create server
        server = cls(host=host, port=port, **kwargs)

        # Create agent pool from manifest to get configured agents
        async with manifest.pool as pool:
            # Register each agent from the config as A2A agent
            for agent_name in manifest.agents:
                agent = pool.get_agent(agent_name)

                # Build A2A agent detail
                detail = {
                    "interaction_mode": "multi-turn",
                    "version": "1.0.0",
                    "author": {"name": "llmling-agent"},
                }

                if agent.description:
                    detail["description"] = agent.description

                # Add tools information
                if agent.tools:
                    detail["tools"] = format_agent_detail_tools(agent.tools)

                # Build skills
                skills = [
                    {
                        "id": agent_name,
                        "name": agent_name.replace("_", " ").title(),
                        "description": agent.description or f"Agent: {agent_name}",
                        "tags": [
                            agent.model_name.split(":")[-1]
                            if ":" in agent.model_name
                            else agent.model_name
                        ],
                        "examples": ["Hello!", "How can you help me?"],
                    }
                ]

                # Register with A2A server
                server.agent(
                    agent,
                    name=agent_name,
                    default_input_modes=[
                        "text",
                        "text/plain",
                        "application/pdf",
                        "text/csv",
                    ],
                    default_output_modes=["text", "text/plain"],
                    streaming=streaming,
                    session_management=session_management,
                    tool_integration=tool_integration,
                    detail=detail,
                    skills=skills,
                )

            # Register teams from config
            for team_name, team_config in manifest.teams.items():
                # Create team based on config mode
                if team_config.mode == "parallel":
                    team = pool.create_team(team_config.members)
                else:  # sequential
                    team = pool.create_team_run(team_config.members)

                # Build team detail
                detail = {
                    "interaction_mode": "multi-turn",
                    "version": "1.0.0",
                    "orchestration_mode": team_config.mode,
                    "members": team_config.members,
                }

                skills = [
                    {
                        "id": team_name,
                        "name": team_name.replace("_", " ").title(),
                        "description": f"Team orchestration with {len(team_config.members)} agents",
                        "tags": ["Team", team_config.mode.title()],
                        "examples": ["Process this through the team pipeline"],
                    }
                ]

                server.team(
                    team,
                    name=team_name,
                    orchestration_mode=team_config.mode,
                    default_input_modes=["text", "text/plain", "application/pdf"],
                    default_output_modes=["text", "text/plain"],
                    detail=detail,
                    skills=skills,
                )

        return server

    def get_agent(self, name: str) -> Agent[Any] | StructuredAgent[Any, Any] | None:
        """Get registered agent by name.

        Args:
            name: Name of the agent

        Returns:
            Agent instance or None if not found
        """
        return self._agents.get(name)

    def get_team(self, name: str) -> BaseTeam[Any, Any] | None:
        """Get registered team by name.

        Args:
            name: Name of the team

        Returns:
            Team instance or None if not found
        """
        return self._teams.get(name)

    def list_agents(self) -> list[str]:
        """List all registered agent names.

        Returns:
            List of agent names
        """
        return list(self._agents.keys())

    def list_teams(self) -> list[str]:
        """List all registered team names.

        Returns:
            List of team names
        """
        return list(self._teams.keys())

    def run(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Run the A2A server.

        Args:
            host: Optional host override
            port: Optional port override
            **kwargs: Additional arguments passed to A2A server
        """
        actual_host = host or self.host
        actual_port = port or self.port

        logger.info(
            "Starting A2A server with %d agents and %d teams on %s:%d",
            len(self._agents),
            len(self._teams),
            actual_host,
            actual_port,
        )

        # Run the underlying A2A server
        self._a2a_server.run(host=actual_host, port=actual_port, **kwargs)

    async def arun(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Run the A2A server asynchronously.

        Args:
            host: Optional host override
            port: Optional port override
            **kwargs: Additional arguments passed to A2A server
        """
        actual_host = host or self.host
        actual_port = port or self.port

        logger.info(
            "Starting A2A server (async) with %d agents and %d teams on %s:%d",
            len(self._agents),
            len(self._teams),
            actual_host,
            actual_port,
        )

        # Run the underlying A2A server asynchronously
        await self._a2a_server.serve(host=actual_host, port=actual_port, **kwargs)

    def shutdown(self) -> None:
        """Shutdown the A2A server and cleanup resources."""
        logger.info("Shutting down A2A server")

        # Cleanup agents
        for agent in self._agents.values():
            try:
                task = asyncio.create_task(agent.__aexit__(None, None, None))
                # Let task complete in background
                _ = task
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to cleanup agent %s: %s", agent.name, e)

        # Clear registrations
        self._agents.clear()
        self._teams.clear()
        self._wrappers.clear()

        logger.info("A2A server shutdown complete")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.shutdown()

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        # Async cleanup for agents
        for agent in self._agents.values():
            try:
                await agent.__aexit__(exc_type, exc_val, exc_tb)
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to cleanup agent %s: %s", agent.name, e)

        self.shutdown()
