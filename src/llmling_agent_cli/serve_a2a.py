"""Command for running agents as an A2A server."""

from __future__ import annotations

import asyncio
import logging

import typer as t

from llmling_agent.log import get_logger
from llmling_agent_cli import resolve_agent_config


logger = get_logger(__name__)


def a2a_command(
    config: str = t.Argument(None, help="Path to agent configuration"),
    host: str = t.Option("localhost", help="Host to bind server to"),
    port: int = t.Option(8000, help="Port to listen on"),
    streaming: bool = t.Option(True, help="Enable streaming responses"),
    session_management: bool = t.Option(True, help="Enable A2A session management"),
    show_messages: bool = t.Option(
        False, "--show-messages", help="Show message activity"
    ),
    log_level: str = t.Option("INFO", help="Logging level"),
):
    r"""Run agents as an A2A (Agent2Agent) server.

    This creates an A2A-compatible server that exposes your agents for use
    with BeeAI framework v0.3.x+ and other A2A-compatible clients.

    Examples:
        # Run A2A server on default port
        llmling-agent a2a config.yml

        # Run on custom port with streaming disabled
        llmling-agent a2a config.yml --port 8080 --no-streaming

        # Test with curl:
        curl -X POST http://localhost:8000/agents/chat_agent/run \\
             -H 'Content-Type: application/json' \\
             -d '{"message":{"parts":[{"root":{"kind":"text","text":"Hello!"}}]}}'
    """
    try:
        from llmling_agent_a2a import A2AServer
    except ImportError as e:
        msg = (
            "beeai-sdk is required for A2A server functionality. "
            "Install with: pip install beeai-sdk"
        )
        raise t.BadParameter(msg) from e

    level = getattr(logging, log_level.upper())
    logging.basicConfig(level=level)

    def on_message(message):
        print(message.format(style="simple"))

    async def run_a2a_server():
        try:
            config_path = resolve_agent_config(config)
        except ValueError as e:
            msg = str(e)
            raise t.BadParameter(msg) from e

        # Create A2A server from config
        a2a_server = await A2AServer.from_config(
            config_path,
            host=host,
            port=port,
            streaming=streaming,
            session_management=session_management,
        )

        # Set up message logging if requested
        if show_messages:
            for agent_name in a2a_server.list_agents():
                agent = a2a_server.get_agent(agent_name)
                if agent:
                    agent.message_sent.connect(on_message)

        logger.info(
            "Starting A2A server with %d agents and %d teams on %s:%d",
            len(a2a_server.list_agents()),
            len(a2a_server.list_teams()),
            host,
            port,
        )

        try:
            await a2a_server.arun()
        except KeyboardInterrupt:
            logger.info("A2A server shutdown requested")

    asyncio.run(run_a2a_server())


if __name__ == "__main__":
    import typer

    typer.run(a2a_command)
