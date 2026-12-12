"""Command for running agents as an AG-UI server."""

import os
from typing import TYPE_CHECKING, Annotated, Any

import typer as t

from agentpool_cli import resolve_agent_config
from agentpool_cli.log import get_logger


if TYPE_CHECKING:
    from agentpool import ChatMessage


logger = get_logger(__name__)


def agui_command(
    ctx: t.Context,
    config: Annotated[str | None, t.Argument(help="Path to agent configuration")] = None,
    host: Annotated[str, t.Option(help="Host to bind server to")] = "localhost",
    port: Annotated[int, t.Option(help="Port to listen on")] = 8002,
    token: Annotated[
        str | None,
        t.Option(
            "--token",
            envvar="AGENTPOOL_AGUI_TOKEN",
            help="Require 'Authorization: Bearer <token>' (needed for a non-loopback --host)",
        ),
    ] = None,
    show_messages: Annotated[
        bool, t.Option("--show-messages", help="Show message activity")
    ] = False,
) -> None:
    """Run agents as an AG-UI server.

    This creates an AG-UI protocol server that makes your agents available
    through the AG-UI interface, compatible with AG-UI clients like Toad.

    Each agent is accessible at /{agent_name} route.

    Without --token the server only binds to loopback hosts and needs no
    authentication.
    """
    import anyio

    from agentpool import AgentPool, AgentsManifest
    from agentpool_server.agui_server import AGUIServer
    from agentpool_server.base import is_loopback_host

    if not token and not is_loopback_host(host):
        msg = f"Serving on {host!r} requires --token (or AGENTPOOL_AGUI_TOKEN)"
        raise t.BadParameter(msg)

    logger.info("Server PID", pid=os.getpid())

    def on_message(message: ChatMessage[Any]) -> None:
        print(message.format(style="simple"))

    try:
        config_path = resolve_agent_config(config)
    except ValueError as e:
        msg = str(e)
        raise t.BadParameter(msg) from e

    manifest = AgentsManifest.from_file(config_path)

    async def run_server() -> None:
        async with AgentPool(manifest) as pool:
            if show_messages:
                for agent in pool.all_agents.values():
                    agent.message_sent.connect(on_message)

            server = AGUIServer(pool, host=host, port=port, token=token or None)
            async with server:
                logger.info(
                    "AG-UI server started",
                    host=host,
                    port=port,
                    agents=list(pool.all_agents.keys()),
                )
                # List agent routes
                for name, url in server.list_agent_routes().items():
                    logger.info("Agent route", agent=name, url=url)

                async with server.run_context():
                    # Keep running until interrupted
                    try:
                        while True:
                            await anyio.sleep(1)
                    except KeyboardInterrupt:
                        logger.info("Shutting down AG-UI server")

    anyio.run(run_server)


if __name__ == "__main__":
    import typer

    typer.run(agui_command)
