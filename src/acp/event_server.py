"""Clean event-driven ACP server interface."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import contextlib
from typing import TYPE_CHECKING

from acp.agent.connection import AgentSideConnection
from acp.agent.protocol import Agent
from acp.notifications import ACPNotifications
from acp.requests import ACPRequests
from acp.schema import ClientCapabilities, InitializeRequest


if TYPE_CHECKING:
    from acp.schema.agent_responses import AgentResponse
    from acp.schema.client_requests import ClientRequest


class ACPContext:
    """Context object providing all ACP capabilities and information."""

    def __init__(
        self,
        client_capabilities: ClientCapabilities | None,
        agent_connection: AgentSideConnection,
    ):
        """Initialize the context."""
        self.client_capabilities = client_capabilities or ClientCapabilities()

        # Clean APIs using existing infrastructure
        # Use "default" session_id - the real session_id is in each request
        self.requests = ACPRequests(agent_connection, "default")
        self.notifications = ACPNotifications(agent_connection, "default")

        # Direct connection access for advanced use cases
        self.connection = agent_connection


EventHandler = Callable[["ACPContext", "ClientRequest"], Awaitable["AgentResponse"]]


class EventServer:
    """Clean event-driven ACP server.

    Usage:
        async def my_handler(ctx: ACPContext, request: ClientRequest) -> AgentResponse:
            match request:
                case InitializeRequest() as req:
                    return InitializeResponse(protocol_version=req.protocol_version)
                case PromptRequest() as req:
                    # session_id is available directly from request
                    print(f"Session ID: {req.session_id}")

                    # Use clean existing APIs
                    content = await ctx.requests.read_text_file("/some/file")
                    await ctx.notifications.send_agent_thought("Processing...")
                    result = await ctx.requests.custom_request("api", {"data": "test"})
                    return PromptResponse(stop_reason="end_turn")

        server = EventServer(my_handler)
        await server.run(input_stream, output_stream)
    """

    def __init__(self, event_handler: EventHandler):
        """Initialize the server."""
        self.event_handler = event_handler
        self._client_capabilities: ClientCapabilities | None = None

    async def run(
        self, input_stream: asyncio.StreamWriter, output_stream: asyncio.StreamReader
    ) -> None:
        """Run the server with given streams."""

        def create_agent(agent_conn: AgentSideConnection):
            return _EventAgent(
                event_handler=self.event_handler,
                agent_connection=agent_conn,
                server=self,
            )

        agent_conn = AgentSideConnection(
            to_agent=create_agent,
            input_stream=input_stream,
            output_stream=output_stream,
        )

        async with agent_conn:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.Event().wait()


class _EventAgent(Agent):
    """Internal agent that routes to event handler."""

    def __init__(
        self,
        event_handler: EventHandler,
        agent_connection: AgentSideConnection,
        server: EventServer,
    ):
        self.event_handler = event_handler
        self.agent_connection = agent_connection
        self.server = server

    async def handle_request(self, request: ClientRequest) -> AgentResponse:
        """Handle request through event handler."""
        # Update client capabilities from initialize request
        if isinstance(request, InitializeRequest):
            self.server._client_capabilities = request.client_capabilities

        # Create context - session_id is available in each request object
        context = ACPContext(
            client_capabilities=self.server._client_capabilities,
            agent_connection=self.agent_connection,
        )

        # Call user's event handler with context and request
        return await self.event_handler(context, request)

    async def cancel(self, params) -> None:
        """Handle cancel notification."""


# Convenience function
async def run_event_server(
    event_handler: EventHandler,
    input_stream: asyncio.StreamWriter,
    output_stream: asyncio.StreamReader,
) -> None:
    """Run event server with handler function."""
    server = EventServer(event_handler)
    await server.run(input_stream, output_stream)
