"""Command for running agents as an A2A (Agent-to-Agent) server."""

import os
from typing import TYPE_CHECKING, Annotated, Any

import typer as t

from agentpool_cli import resolve_agent_config
from agentpool_cli.log import get_logger


if TYPE_CHECKING:
    from agentpool import ChatMessage


logger = get_logger(__name__)


def a2a_command(
    ctx: t.Context,
    config: Annotated[str | None, t.Argument(help="Path to agent configuration")] = None,
    host: Annotated[str, t.Option(help="Host to bind server to")] = "localhost",
    port: Annotated[int, t.Option(help="Port to listen on")] = 8001,
    public_url: Annotated[
        str | None,
        t.Option(
            "--public-url",
            help="Base URL advertised in agent cards (defaults to http://<host>:<port>)",
        ),
    ] = None,
    token: Annotated[
        str | None,
        t.Option(
            "--token",
            envvar="AGENTPOOL_A2A_TOKEN",
            help="Require 'Authorization: Bearer <token>' (needed for a non-loopback --host)",
        ),
    ] = None,
    show_messages: Annotated[
        bool, t.Option("--show-messages", help="Show message activity")
    ] = False,
) -> None:
    """Run agents as an A2A (Agent-to-Agent) server.

    Exposes each agent at /{agent_name} with its Agent Card at
    /{agent_name}/.well-known/agent-card.json.

    Without --token the server only binds to loopback hosts and needs no
    authentication.
    """
    import anyio

    from agentpool import AgentPool, AgentsManifest
    from agentpool_server.a2a_server import A2AServer
    from agentpool_server.base import is_loopback_host

    if not token and not is_loopback_host(host):
        msg = f"Serving on {host!r} requires --token (or AGENTPOOL_A2A_TOKEN)"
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

            server = A2AServer(
                pool,
                host=host,
                port=port,
                public_url=public_url,
                token=token or None,
            )
            async with server:
                logger.info(
                    "A2A server started",
                    host=host,
                    port=port,
                    agents=list(pool.all_agents.keys()),
                )
                for name, urls in server.list_agent_routes().items():
                    logger.info("Agent route", agent=name, **urls)

                async with server.run_context():
                    try:
                        while True:
                            await anyio.sleep(1)
                    except KeyboardInterrupt:
                        logger.info("Shutting down A2A server")

    anyio.run(run_server)


if __name__ == "__main__":
    import typer

    typer.run(a2a_command)
