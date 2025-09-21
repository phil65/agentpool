"""A2A (Agent2Agent) integration for llmling-agent.

This package provides seamless integration between llmling-agent and the A2A protocol,
enabling interoperability with BeeAI framework v0.3.x+ and other A2A-compatible systems.

Main components:
- A2AServer: Main server class for exposing agents via A2A
- A2AAgentWrapper: Wraps llmling agents for A2A compatibility
- A2AToolWrapper: Wraps llmling tools for BeeAI framework integration
- Message converters: Handle format conversion between systems
"""

from __future__ import annotations

from llmling_agent_a2a.server import A2AServer
from llmling_agent_a2a.converters import (
    from_a2a_message,
    to_a2a_context,
    to_agent_message,
)
from llmling_agent_a2a.wrappers import (
    A2AAgentWrapper,
    A2ATeamWrapper,
    A2AToolWrapper,
)

__version__ = "0.1.0"

__all__ = [
    "A2AAgentWrapper",
    "A2AServer",
    "A2ATeamWrapper",
    "A2AToolWrapper",
    "from_a2a_message",
    "to_a2a_context",
    "to_agent_message",
]
