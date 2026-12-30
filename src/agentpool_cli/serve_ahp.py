"""Command for serving an agent pool over the Agent Host Protocol (AHP).

Several clients can follow and steer the same sessions at once. VS Code connects to it as a
remote agent host (setting ``chat.remoteAgentHosts``).

Configuration is resolved from multiple layers (in precedence order):
1. Global config (~/.config/agentpool/agentpool.yml)
2. Custom config (AGENTPOOL_CONFIG env var)
3. Project config (agentpool.yml in project/git root)
4. Explicit CLI argument (highest precedence)
5. Built-in fallback (only if no agents defined elsewhere)
"""

import asyncio
from typing import Annotated

from platformdirs import user_log_path
import typer as t

from agentpool_cli import log


logger = log.get_logger(__name__)


def ahp_command(
    config: Annotated[str | None, t.Argument(help="Path to agent configuration (optional)")] = None,
    host: Annotated[str, t.Option("--host", "-h", help="Host to bind to")] = "127.0.0.1",
    port: Annotated[int, t.Option("--port", "-p", help="Port to listen on")] = 8770,
    agent: Annotated[
        str | None,
        t.Option("--agent", help="Default agent for new sessions (defaults to the pool's)"),
    ] = None,
    working_dir: Annotated[
        str | None,
        t.Option(
            "--working-dir",
            "-w",
            help="Directory of sessions that name none (defaults to the current directory)",
        ),
    ] = None,
    token: Annotated[
        str | None,
        t.Option(
            "--token",
            envvar="AGENTPOOL_AHP_TOKEN",
            help=(
                "Token clients must send (as a bearer token, or as ?tkn= in the URL). "
                "Required when binding to a non-loopback host"
            ),
        ),
    ] = None,
    allow_origin: Annotated[
        list[str] | None,
        t.Option(
            "--allow-origin",
            help="Web origin whose pages may connect, e.g. https://ahp.example (repeatable)",
        ),
    ] = None,
) -> None:
    """Serve the agent pool over the Agent Host Protocol (AHP).

    Every pool agent is an AHP provider. Clients connect to ws://127.0.0.1:8770; what they
    see of a session stays the same for all of them, and turns go on without any.
    """
    from agentpool import AgentPool, log as ap_log
    from agentpool.config_resources import CLAUDE_CODE_ASSISTANT
    from agentpool.models.manifest import AgentsManifest
    from agentpool.observability import registry
    from agentpool_config.resolution import resolve_config
    from agentpool_server.ahp_server import AHPServer

    try:
        resolved = resolve_config(explicit_path=config, fallback_config=CLAUDE_CODE_ASSISTANT)
    except ValueError as e:
        raise t.BadParameter(str(e)) from e
    for warning in resolved.warnings:
        t.echo(f"Warning: {warning}", err=True)
    try:
        manifest = AgentsManifest.from_resolved_config(resolved)
    except Exception as e:
        raise t.BadParameter(f"Invalid merged configuration: {e}") from e

    registry.configure_observability(manifest.observability)
    log_dir = user_log_path("agentpool", appauthor=False)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "ahp.log"
    ap_log.configure_logging(force=True, log_file=str(log_file))
    if resolved.layers:
        sources = [f"{layer.source}:{layer.path}" for layer in resolved.layers if layer.path]
        logger.info("Config layers loaded", sources=sources, host=host, port=port)
    pool = AgentPool(manifest, main_agent_name=agent)
    try:
        server = AHPServer(
            pool,
            host=host,
            port=port,
            working_dir=working_dir,
            token=token,
            allowed_origins=allow_origin or [],
            raise_exceptions=True,
        )
    except ValueError as e:
        raise t.BadParameter(str(e)) from e

    async def run_server() -> None:
        async with pool:
            for pool_agent in pool.all_agents.values():
                await pool_agent.load_rules(working_dir)
            logger.info("AHP server starting", url=server.websocket_url)
            t.echo(f"AHP server listening on {server.websocket_url}")
            await server.start()

    try:
        asyncio.run(run_server())
    except KeyboardInterrupt:
        logger.info("AHP server shutdown requested")
    except Exception as e:
        logger.exception("AHP server error")
        raise t.Exit(1) from e


if __name__ == "__main__":
    t.run(ahp_command)
