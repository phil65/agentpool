"""AG-UI server: exposes a pool's agents to AG-UI clients, each at its own route.

All agent types are served (native, ACP, Claude Code, Codex, AG-UI, ...). What a request
means for a thread's session is in ``threads``, how a run goes in ``runs``.
"""

from contextlib import aclosing
from typing import TYPE_CHECKING, Any

from agentpool.log import get_logger
from agentpool_server.http_server import HTTPServer
from agentpool_server.served_turns.live_turns import DEFAULT_TIMEOUT


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from ag_ui.core import RunAgentInput
    from starlette.requests import Request
    from starlette.responses import Response
    from starlette.routing import Route

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool_server.agui_server.runs import ThreadRuns


logger = get_logger(__name__)

DEFAULT_PORT = 8002


class AGUIServer(HTTPServer):
    """AG-UI server for exposing pool agents on separate routes.

    Provides a unified HTTP server that exposes all agents in the pool via
    the AG-UI protocol. Each agent is accessible at `/{agent_name}` route.

    Example:
        ```python
        pool = AgentPool(manifest)

        server = AGUIServer(pool, host="localhost", port=8002)

        async with server:
            async with server.run_context():
                # Agents accessible at:
                # POST http://localhost:8002/agent1
                # POST http://localhost:8002/agent2
                await do_other_work()
        ```
    """

    def __init__(
        self,
        pool: AgentPool,
        *,
        name: str | None = None,
        host: str = "localhost",
        port: int = DEFAULT_PORT,
        raise_exceptions: bool = False,
        wait_timeout: float = DEFAULT_TIMEOUT,
        token: str | None = None,
    ) -> None:
        """Initialize AG-UI server.

        Args:
            pool: AgentPool containing available agents
            name: Optional server name (auto-generated if None)
            host: Host to bind server to. A non-loopback host requires ``token``.
            port: Port to bind server to
            raise_exceptions: Whether to raise exceptions during server start
            wait_timeout: Seconds a turn waits for the application (results of its tools,
                its user's approvals and input) before it is cancelled
            token: Token clients must send as ``Authorization: Bearer <token>``. None:
                no authentication (only allowed on a loopback host).

        Raises:
            ValueError: A non-loopback host without a token
        """
        super().__init__(
            pool,
            name=name,
            host=host,
            port=port,
            raise_exceptions=raise_exceptions,
            token=token,
        )
        self.wait_timeout = wait_timeout
        self._runs: ThreadRuns | None = None

    @property
    def runs(self) -> ThreadRuns:
        """The runs of all threads (made on first use: they need the ``ag-ui`` extra)."""
        if self._runs is None:
            from agentpool_server.agui_server.runs import ThreadRuns

            self._runs = ThreadRuns(self.pool, self.wait_timeout)
        return self._runs

    async def shutdown(self) -> None:
        """Cancel the turns waiting for their clients, then shut down."""
        if self._runs is not None:
            await self._runs.close()
        await super().shutdown()

    async def run_agent(self, request: Request, agent: BaseAgent[Any, Any]) -> Response:
        """Answer a run request with its event stream."""
        from pydantic import ValidationError
        from pydantic_ai.ui.ag_ui import AGUIAdapter
        from starlette.responses import JSONResponse, StreamingResponse

        try:
            run_input = AGUIAdapter.build_run_input(await request.body())
        except ValidationError as e:  # Before the run starts, so it is no RUN_ERROR
            errors = e.errors(include_url=False, include_context=False, include_input=False)
            return JSONResponse({"error": "Invalid RunAgentInput", "detail": errors}, 422)
        return StreamingResponse(
            self._stream(agent, run_input),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    async def _stream(
        self, agent: BaseAgent[Any, Any], run_input: RunAgentInput
    ) -> AsyncGenerator[str]:
        from ag_ui.encoder import EventEncoder

        encoder = EventEncoder()
        # Closed with the stream: a client gone stops the turn now, not once it is collected
        async with aclosing(self.runs.run(agent, run_input)) as events:
            async for event in events:
                yield encoder.encode(event)

    async def get_routes(self) -> list[Route]:
        """Get Starlette routes for AG-UI protocol.

        Returns:
            List of Route objects for each agent plus root listing endpoint
        """
        from starlette.responses import JSONResponse
        from starlette.routing import Route

        routes: list[Route] = []

        # Create route for each agent in the pool (all agent types supported)
        for agent_name in self.pool.all_agents:

            async def agent_handler(request: Request, agent_name: str = agent_name) -> Response:
                """Handle AG-UI requests for a specific agent."""
                if (agent := self.pool.all_agents.get(agent_name)) is None:
                    msg = f"Agent {agent_name!r} not found"
                    return JSONResponse({"error": msg}, status_code=404)
                return await self.run_agent(request, agent)

            routes.append(Route(f"/{agent_name}", agent_handler, methods=["POST"]))
            self.log.debug("Registered AG-UI route", agent=agent_name, route=f"/{agent_name}")

        # Add root endpoint that lists available agents
        async def list_agents(request: Request) -> Response:
            """List all available agents."""
            agent_list = [
                {"name": name, "route": f"/{name}", "model": agent.model_name}
                for name, agent in self.pool.all_agents.items()
            ]
            return JSONResponse({"agents": agent_list, "count": len(agent_list)})

        routes.append(Route("/", list_agents, methods=["GET"]))
        self.log.info("Created AG-UI routes", agent_count=len(self.pool.all_agents))
        return routes

    def get_agent_url(self, agent_name: str) -> str:
        """Get the endpoint URL for a specific agent."""
        return f"{self.base_url}/{agent_name}"

    def list_agent_routes(self) -> dict[str, str]:
        """List all agent routes.

        Returns:
            Dictionary mapping agent names to their URLs
        """
        return {name: self.get_agent_url(name) for name in self.pool.all_agents}
