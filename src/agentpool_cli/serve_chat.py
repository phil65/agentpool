"""Command for running agents on chat platforms (Telegram, Slack, Discord, email)."""

import os
from typing import Annotated

import typer as t

from agentpool_cli import resolve_agent_config
from agentpool_cli.log import get_logger


logger = get_logger(__name__)


def chat_command(
    ctx: t.Context,
    config: Annotated[str | None, t.Argument(help="Path to agent configuration")] = None,
    agent: Annotated[
        str | None,
        t.Option("--agent", "-a", help="Agent of the channels that name none"),
    ] = None,
) -> None:
    """Run agents on chat platforms: the channels of the config's `chat_server` section.

    Each chat continues its own conversation (kept in the pool's storage, resumed after a
    restart); `/new` in a chat starts a fresh one, `/help` explains the commands. Only
    senders on a channel's `allow_from` list are answered. Runs until interrupted.
    """
    import anyio

    from agentpool import AgentPool, AgentsManifest
    from agentpool_server.chat_server import ChatServer

    try:
        config_path = resolve_agent_config(config)
    except ValueError as e:
        raise t.BadParameter(str(e)) from e
    manifest = AgentsManifest.from_file(config_path)
    if not manifest.chat_server.channels:
        msg = f"{config_path} configures no chat channels (chat_server.channels)"
        raise t.BadParameter(msg)
    logger.info("Server PID", pid=os.getpid())

    async def run_server() -> None:
        async with AgentPool(manifest) as pool:
            server = ChatServer(pool, manifest.chat_server, agent=agent, raise_exceptions=True)
            channels = [channel.name for channel in server.channels]
            logger.info("Chat server starting", channels=channels)
            async with server:
                await server.start()  # Until the channels end or the process is interrupted

    try:
        anyio.run(run_server)
    except KeyboardInterrupt:
        logger.info("Chat server stopped")


if __name__ == "__main__":
    import typer

    typer.run(chat_command)
