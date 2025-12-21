"""Configuration models for A2A protocol agents."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from agentpool_config.nodes import BaseAgentConfig


class A2AAgentConfig(BaseAgentConfig):
    """Configuration for A2A (Agent-to-Agent) protocol agents.

    A2A agents connect to remote endpoints that implement the A2A protocol,
    enabling integration of any A2A compatible agent into the agentpool.

    Example:
        ```yaml
        agents:
          remote_agent:
            type: a2a
            url: https://example.com/agent
            timeout: 300.0

          local_agent:
            type: a2a
            url: http://localhost:8000
            name: my_local_agent
        ```
    """

    model_config = ConfigDict(
        json_schema_extra={"title": "A2A Agent Configuration", "x-icon": "mdi:connection"}
    )

    type: Literal["a2a"] = Field(default="a2a", init=False)
    """Top-level discriminator for agent type."""

    url: str = Field(
        ...,
        examples=["https://example.com/agent", "http://localhost:8000"],
    )
    """URL of the A2A agent (AgentCard will be fetched from .well-known/)."""

    agent_card_path: str | None = Field(
        default=None,
        examples=["/agent-card.json", "/.well-known/agent.json"],
    )
    """Custom path for agent card (default: /.well-known/agent-card.json).

    Some A2A servers use non-standard paths for their agent card.
    Set this to override the default discovery path.
    """

    timeout: float = Field(default=300.0, ge=0.1, examples=[60.0, 300.0, 600.0])
    """Request timeout in seconds."""
