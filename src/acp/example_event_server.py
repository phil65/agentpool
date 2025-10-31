"""Example of using the clean EventServer interface."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from acp.event_server import EventServer
from acp.schema import (
    AgentCapabilities,
    CustomRequest,
    CustomResponse,
    Implementation,
    InitializeRequest,
    InitializeResponse,
    NewSessionRequest,
    NewSessionResponse,
    PromptRequest,
    PromptResponse,
)


if TYPE_CHECKING:
    from acp.event_server import ACPContext
    from acp.schema import (
        AgentResponse,
        ClientRequest,
    )


async def my_agent_handler(ctx: ACPContext, request: ClientRequest) -> AgentResponse:
    """Simple agent handler demonstrating the clean event-driven API."""
    match request:
        case InitializeRequest() as req:
            print(f"🚀 Initializing agent (protocol v{req.protocol_version})")
            return InitializeResponse(
                protocol_version=req.protocol_version,
                agent_capabilities=AgentCapabilities(load_session=True),
                agent_info=Implementation(name="ExampleAgent", version="1.0.0"),
            )

        case NewSessionRequest() as req:
            print(f"📁 Creating new session in: {req.cwd}")
            return NewSessionResponse(
                session_id=f"session-{asyncio.get_event_loop().time()}"
            )

        case PromptRequest() as req:
            return await _handle_prompt(ctx, req)

        case CustomRequest() as req:
            return await _handle_custom_request(req)

        case _:
            print(f"⚠️ Unhandled request type: {type(request).__name__}")
            return CustomResponse(data={"error": "Unhandled request type"})


async def _handle_prompt(ctx: ACPContext, req: PromptRequest) -> AgentResponse:
    """Handle prompt requests."""
    # Use the clean APIs available in context
    try:
        # Read a file if available
        content = await ctx.requests.read_text_file("/tmp/test.txt")
        print(f"📄 Read file content: {content[:50]}...")
    except OSError:
        print("📄 No file found, continuing...")

    # Send a thought notification
    await ctx.notifications.send_agent_thought("Processing your request...")

    # Make a custom request to demonstrate extensibility
    try:
        result = await ctx.requests.custom_request(
            "ping", {"timestamp": asyncio.get_event_loop().time()}
        )
        print(f"🔧 Custom request result: {result}")
    except OSError as e:
        print(f"🔧 Custom request failed: {e}")

    # Send final notification
    await ctx.notifications.send_agent_text("I've processed your request!")

    return PromptResponse(stop_reason="end_turn")


async def _handle_custom_request(req: CustomRequest) -> CustomResponse:
    """Handle custom requests."""
    print(f"🔧 Custom method '{req.method}' called with data: {req.data}")

    # Handle different custom methods
    match req.method:
        case "ping":
            return CustomResponse(
                data={"pong": True, "timestamp": asyncio.get_event_loop().time()}
            )
        case "echo":
            return CustomResponse(data={"echo": req.data})
        case _:
            return CustomResponse(data={"error": f"Unknown method: {req.method}"})


async def main():
    """Example of how to run the event server."""
    print("Starting Example ACP Agent Server...")
    print("This demonstrates the clean event-driven API.")
    print(
        "The agent will handle all ACP protocol messages through "
        "a single handler function.\n"
    )

    # Create the server with our handler
    EventServer(my_agent_handler)

    # In a real application, you would get these from stdin/stdout or other streams
    # For this example, we'll just show how it would be called
    print("Server created! To run with real streams, use:")
    print("await server.run(input_stream, output_stream)")
    print("\nThe handler function receives:")
    print("- ctx: ACPContext with .requests, .notifications, .session_id, etc.")
    print("- request: Parsed ClientRequest object")
    print("- Must return: AgentResponse object")

    print("\nKey features:")
    print("✅ Single event handler for all requests")
    print("✅ Clean context object with all ACP capabilities")
    print("✅ Reuses existing ACPRequests and ACPNotifications APIs")
    print("✅ Full access to custom methods")
    print("✅ Type-safe request/response handling")


if __name__ == "__main__":
    asyncio.run(main())
