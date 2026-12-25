"""Event triggers of a router's nodes: their sources run here, their events run the nodes."""

import asyncio
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, Self

from agentpool.log import get_logger
from agentpool.talk.event_sources import EventSource
from agentpool.talk.mcp_events import CursorStore, MCPEventSource
from agentpool.talk.sessions import check_policy_target, run_in
from agentpool.utils.inspection import execute
from agentpool_config.events import ConnectionTriggerConfig, MCPEventTriggerConfig


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine
    from types import TracebackType

    from agentpool.messaging import MessageNode
    from agentpool.messaging.events import ConnectionEventData
    from agentpool.sessions import Session
    from agentpool.talk.event_sources import EventData
    from agentpool.talk.sessions import SessionPicker
    from agentpool_config.events import EventConfig

    ConnectionEventCallback = Callable[[ConnectionEventData[Any]], Awaitable[None] | None]


logger = get_logger(__name__)


class Triggers:
    """Runs the event triggers of a router's nodes and delivers each event to its node.

    A trigger is bound to the node whose config holds it. Event sources (file watches,
    schedules, functions, MCP event subscriptions) run while the triggers are started: the
    pool starts them once its nodes are up, a node outside a pool starts its own. Connection
    triggers have no source: the router's connections report their events here
    (``connection_event``).
    """

    def __init__(self, sessions: SessionPicker, cursors: CursorStore | None = None) -> None:
        self._sessions = sessions
        self.cursors = cursors if cursors is not None else CursorStore()
        """Positions of resumable MCP event subscriptions."""
        self._configs: list[tuple[MessageNode[Any, Any], EventConfig]] = []
        self._sources: dict[tuple[MessageNode[Any, Any], str], EventSource] = {}
        self._pumps: set[asyncio.Task[None]] = set()
        self._pump_of: dict[tuple[MessageNode[Any, Any], str], asyncio.Task[None]] = {}
        """The task feeding each running source's events to its node."""
        self._callbacks: list[ConnectionEventCallback] = []
        self._running = 0

    def __repr__(self) -> str:
        return f"Triggers({len(self._configs)} configured, running={bool(self._running)})"

    @property
    def configs(self) -> list[tuple[MessageNode[Any, Any], EventConfig]]:
        """The triggers, each with the node it runs."""
        return list(self._configs)

    def of(self, node: MessageNode[Any, Any]) -> list[EventConfig]:
        """The triggers that run ``node``."""
        return [config for owner, config in self._configs if owner is node]

    # --- Configuration ----------------------------------------------------------------

    def add(self, node: MessageNode[Any, Any], config: EventConfig) -> None:
        """Bind a trigger to ``node`` (its source starts now if the triggers run)."""
        if any(owner is node and c.name == config.name for owner, c in self._configs):
            raise ValueError(f"Trigger {config.name!r} already exists for {node.name!r}")
        check_policy_target(node, config.session, what=f"Trigger {config.name!r}")
        self._configs.append((node, config))
        if self._running and self._has_source(config):
            self._spawn(self._start(node, config), name=f"start-trigger-{config.name}")

    async def remove(self, node: MessageNode[Any, Any], name: str | None = None) -> None:
        """Unbind ``node``'s trigger ``name`` (all of its triggers without a name)."""
        removed = [
            (owner, c)
            for owner, c in self._configs
            if owner is node and (name is None or c.name == name)
        ]
        self._configs = [entry for entry in self._configs if entry not in removed]
        for owner, config in removed:
            await self._stop(owner, config.name)

    def adopt(self, other: Triggers) -> None:
        """Take over the triggers of ``other`` (a node's own, as the node joins a pool).

        Sources ``other`` runs for them stop; they start here if these triggers run.
        """
        for node, config in other.configs:
            other._configs.remove((node, config))
            if (node, config.name) in other._sources:
                other._spawn(other._stop(node, config.name), name=f"stop-{config.name}")
            self.add(node, config)

    # --- Lifecycle --------------------------------------------------------------------

    async def __aenter__(self) -> Self:
        """Start the event sources (nested entries count)."""
        self._running += 1
        if self._running == 1:
            for node, config in self.configs:
                if self._has_source(config):
                    await self._start(node, config)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop the event sources once the last entry exits."""
        self._running -= 1
        if self._running:
            return
        for node, name in list(self._sources):
            await self._stop(node, name)
        for task in list(self._pumps):
            task.cancel()
        await asyncio.gather(*self._pumps, return_exceptions=True)

    @staticmethod
    def _has_source(config: EventConfig) -> bool:
        return config.enabled and not isinstance(config, ConnectionTriggerConfig)

    def _spawn(self, coro: Coroutine[Any, Any, None], *, name: str) -> asyncio.Task[None]:
        task = asyncio.create_task(coro, name=name)
        self._pumps.add(task)
        task.add_done_callback(self._pumps.discard)
        return task

    async def _start(self, node: MessageNode[Any, Any], config: EventConfig) -> None:
        key = (node, config.name)
        if key in self._sources or isinstance(config, ConnectionTriggerConfig):
            return
        try:
            if isinstance(config, MCPEventTriggerConfig):
                source: EventSource = MCPEventSource(config, node, self.cursors)
            else:
                source = EventSource.from_config(config)
            await source.__aenter__()
        except Exception:
            logger.exception("Failed to start trigger", node=node.name, trigger=config.name)
            return
        self._sources[key] = source
        pump = self._pump(node, config, source)
        self._pump_of[key] = self._spawn(pump, name=f"trigger-{node.name}-{config.name}")

    async def _stop(self, node: MessageNode[Any, Any], name: str) -> None:
        """Stop the trigger's pump (no more runs from it), then its source."""
        key = (node, name)
        pump = self._pump_of.pop(key, None)
        if pump is not None and pump is not asyncio.current_task():  # Not a run removing it
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
        if (source := self._sources.pop(key, None)) is not None:
            await source.__aexit__(None, None, None)

    async def _pump(
        self, node: MessageNode[Any, Any], config: EventConfig, source: EventSource
    ) -> None:
        try:
            async with aclosing(source.events()) as events:
                async for event in events:
                    await self._run(node, config, event)
                    if self._pump_of.get((node, config.name)) is not asyncio.current_task():
                        return  # The trigger was stopped (by its own run, say)
                    # Stopped during the run, whose node may have swallowed the cancel (a native
                    # agent ends its turn with what it has): stop now, not with the next event
                    if (task := asyncio.current_task()) is not None and task.cancelling():
                        return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Trigger source failed", node=node.name, trigger=config.name)

    async def _run(
        self,
        node: MessageNode[Any, Any],
        config: EventConfig,
        event: EventData | ConnectionEventData[Any],
    ) -> None:
        try:
            if not (prompt := event.to_prompt()):
                return
            if (session := await self._session(node, config)) is None:
                await node.run(prompt)
            else:
                await run_in(node, prompt, session)
        except Exception:
            logger.exception("Triggered run failed", node=node.name, source=event.source)

    async def _session(self, node: MessageNode[Any, Any], config: EventConfig) -> Session | None:
        """The session the trigger's event runs in: None for the node's own."""
        from agentpool.agents.base_agent import BaseAgent

        if not isinstance(node, BaseAgent):
            return None
        match config.session:
            case "target":
                return None
            case "standing":
                session_id = f"trigger/{node.name}/{config.name}"
                return await self._sessions.open(node, session_id, parent_id=None)
            case "per_event":
                return self._sessions.new(node, parent_id=None)

    # --- Connection events ------------------------------------------------------------

    def on_connection_event(self, callback: ConnectionEventCallback) -> None:
        """Call ``callback`` with every connection event."""
        self._callbacks.append(callback)

    def remove_connection_callback(self, callback: ConnectionEventCallback) -> None:
        """Stop calling ``callback``."""
        self._callbacks.remove(callback)

    async def connection_event(self, event: ConnectionEventData[Any]) -> None:
        """Deliver an event of a connection: to the callbacks, and to matching triggers.

        A matching trigger runs its node in the node's background tasks, not inline: the
        event comes from routing in progress, which must not wait for (or re-enter) it.
        """
        for callback in list(self._callbacks):
            try:
                await execute(callback, event)
            except Exception:
                logger.exception("Connection event callback failed", event_type=event.event_type)
        for node, config in self.configs:
            if not (isinstance(config, ConnectionTriggerConfig) and config.enabled):
                continue
            if await config.matches_event(event):
                node.task_manager.create_task(
                    self._run(node, config, event), name=f"trigger-{node.name}-{config.name}"
                )
