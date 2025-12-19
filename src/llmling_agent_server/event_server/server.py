"""Event server implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from evented.event_manager import EventManager

from llmling_agent.log import get_logger
from llmling_agent_server.base import BaseServer


if TYPE_CHECKING:
    from evented.configs import EventConfig
    from evented.event_data import EventData

    from llmling_agent import AgentPool
    from llmling_agent_config.pool_server import EventPoolServerConfig

logger = get_logger(__name__)


class EventServer(BaseServer):
    """Server that receives events and dispatches them to nodes.

    Manages event sources (file watchers, webhooks, cron, email) and routes
    incoming events to appropriate nodes in the pool based on configuration.

    Example:
        ```python
        from evented.configs import FileWatchConfig, TimeEventConfig
        from llmling_agent_config.pool_server import EventPoolServerConfig, EventRoute

        config = EventPoolServerConfig(
            routing=[
                EventRoute(
                    node="code-reviewer",
                    sources=[FileWatchConfig(name="watch", paths=["./src"])],
                ),
                EventRoute(
                    node="reporter",
                    sources=[TimeEventConfig(name="daily", schedule="0 9 * * *", prompt="Report")],
                ),
            ],
        )
        async with EventServer(pool, config) as server:
            await server.start()
        ```
    """

    def __init__(
        self,
        pool: AgentPool[Any],
        config: EventPoolServerConfig,
        *,
        name: str | None = None,
    ) -> None:
        """Initialize event server.

        Args:
            pool: AgentPool containing target nodes
            config: Event server configuration with routing
            name: Optional server name for logging
        """
        super().__init__(
            pool,
            name=name or "EventServer",
            raise_exceptions=config.raise_exceptions,
        )
        self.config = config
        self._event_managers: list[EventManager] = []
        # Build reverse lookup: source name -> node name
        self._source_to_node: dict[str, str] = {}
        for route in config.routing:
            for source in route.sources:
                self._source_to_node[source.name] = route.node

    async def _create_dispatch_for_node(self, node_name: str):
        """Create a dispatch callback for a specific node.

        Args:
            node_name: Name of the target node
        """

        async def dispatch(event: EventData) -> None:
            node = self.pool.nodes.get(node_name)
            if not node:
                self.log.error(
                    "Target node not found",
                    target=node_name,
                    source=event.source,
                    available_nodes=list(self.pool.nodes.keys()),
                )
                return

            prompt = event.to_prompt()
            if not prompt:
                self.log.debug("Event produced no prompt", source=event.source)
                return

            self.log.info("Dispatching event", source=event.source, target=node_name)
            try:
                await node.run(prompt)
            except Exception:
                self.log.exception(
                    "Failed to dispatch event",
                    source=event.source,
                    target=node_name,
                )

        return dispatch

    async def _start_async(self) -> None:
        """Start the event server."""
        if not self.config.routing:
            self.log.warning("No event routes configured")
            await self._shutdown_event.wait()
            return

        total_sources = sum(len(route.sources) for route in self.config.routing)
        self.log.info(
            "Starting event server",
            route_count=len(self.config.routing),
            source_count=total_sources,
        )

        # Create an EventManager for each route
        for route in self.config.routing:
            if not route.sources:
                continue

            configs: list[EventConfig] = list(route.sources)
            dispatch = await self._create_dispatch_for_node(route.node)

            manager = EventManager(
                configs=configs,
                event_callbacks=[dispatch],
            )
            self._event_managers.append(manager)

        try:
            # Enter all managers
            for manager in self._event_managers:
                await manager.__aenter__()

            node_names = [route.node for route in self.config.routing]
            self.log.info("Event server running", target_nodes=node_names)
            await self._shutdown_event.wait()
        finally:
            # Exit all managers
            for manager in self._event_managers:
                try:
                    await manager.__aexit__(None, None, None)
                except Exception:
                    self.log.exception("Error closing event manager")
            self._event_managers.clear()

    async def shutdown(self) -> None:
        """Shutdown the event server."""
        for manager in self._event_managers:
            try:
                await manager.cleanup()
            except Exception:
                self.log.exception("Error during event manager cleanup")
        await super().shutdown()
