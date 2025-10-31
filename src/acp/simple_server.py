"""Simplified ACP Agent Server with clean context-based API."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from acp.agent.connection import AgentSideConnection
from acp.notifications import ACPNotifications
from acp.requests import ACPRequests
from acp.schema import ClientCapabilities


if TYPE_CHECKING:
    from acp.schema.agent_responses import AgentResponse
    from acp.schema.client_requests import ClientRequest


EventHandler = Callable[["ACPContext", "ClientRequest"], Awaitable["AgentResponse"]]


class ACPContext:
    """Context object providing all ACP capabilities through clean APIs."""

    def __init__(
        self,
        session_id: str | None,
        client_capabilities: ClientCapabilities | None,
        agent_connection: AgentSideConnection,
    ):
        """Initialize the context.

        Args:
            session_id: The current session ID (if available)
            client_capabilities: Capabilities supported by the client
            agent_connection: The agent-side connection that can send requests to client
        """
        self.session_id = session_id or "default-session"
        self.client_capabilities = client_capabilities or ClientCapabilities()

        # Use existing AgentSideConnection as the "client" for
        # ACPRequests/ACPNotifications
        # This reuses the existing infrastructure without reimplementation

        self.requests = ACPRequests(agent_connection, self.session_id)
        self.notifications = ACPNotifications(agent_connection, self.session_id)


class SimpleAgentServer:
    """Simplified ACP server that handles all protocol complexity.

    The server takes a single event handler that receives all requests.
    No complex dispatching - the user handles everything in their handler.
    """

    def __init__(self, event_handler: EventHandler):
        """Initialize the server.

        Args:
            event_handler: Function that handles ALL requests - gets full control
        """
        self.event_handler = event_handler
        self._session_id: str | None = None
        self._client_capabilities: ClientCapabilities | None = None

    async def start(
        self,
        input_stream: asyncio.StreamWriter,
        output_stream: asyncio.StreamReader,
    ) -> None:
        """Start the server with the given streams."""

        def create_agent(agent_conn: AgentSideConnection):
            return _SimpleAgent(
                event_handler=self.event_handler, agent_connection=agent_conn, server=self
            )

        # Use existing AgentSideConnection infrastructure
        agent_conn = AgentSideConnection(
            to_agent=create_agent,
            input_stream=input_stream,
            output_stream=output_stream,
        )

        async with agent_conn:
            # Just wait forever - connection handles everything
            await asyncio.Event().wait()


class _SimpleAgent:
    """Internal agent that bridges to user's event handler."""

    def __init__(
        self,
        event_handler: EventHandler,
        agent_connection: AgentSideConnection,
        server: SimpleAgentServer,
    ):
        self.event_handler = event_handler
        self.agent_connection = agent_connection
        self.server = server

    async def handle_request(self, request: ClientRequest) -> AgentResponse:
        """Handle request by creating context and calling user handler."""
        # Extract session info for context
        if hasattr(request, "session_id"):
            self.server._session_id = request.session_id
        if hasattr(request, "client_capabilities"):
            self.server._client_capabilities = request.client_capabilities

        # Create context
        context = ACPContext(
            session_id=self.server._session_id,
            client_capabilities=self.server._client_capabilities,
            agent_connection=self.agent_connection,
        )

        # Call user's event handler - they handle everything!
        return await self.event_handler(context, request)

    async def cancel(self, params):
        """Handle cancellation - could route to user handler too if needed."""


# Simple usage function:
async def run_simple_agent_server(
    event_handler: EventHandler,
    input_stream: asyncio.StreamWriter,
    output_stream: asyncio.StreamReader,
) -> None:
    """Run a simple agent server with the given event handler and streams."""
    server = SimpleAgentServer(event_handler)
    await server.start(input_stream, output_stream)
