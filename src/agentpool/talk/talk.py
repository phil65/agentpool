"""Manages message flow between agents/groups."""

from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Self, overload

from anyenv.signals import Signal

from agentpool.log import get_logger
from agentpool.messaging import ChatMessage
from agentpool.talk.stats import TALK_STATS_HISTORY, AggregatedTalkStats, TalkStats
from agentpool.utils.inspection import execute
from agentpool.utils.tasks import run_all
from agentpool.utils.time_utils import get_now


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Iterator
    from datetime import datetime, timedelta

    from agentpool.common_types import (
        AnyFilterFn,
        AnyTransformFn,
        ProcessorCallback,
        PromptCompatible,
        QueueStrategy,
    )
    from agentpool.messaging import MessageNode
    from agentpool.messaging.events import ConnectionEventData
    from agentpool.sessions import Session
    from agentpool.talk.router import Router
    from agentpool_config.events import ConnectionEventType
    from agentpool_config.forward_targets import ConnectionSessionPolicy, ConnectionType

logger = get_logger(__name__)


class Talk[TTransmittedData = Any]:
    """Manages message flow between agents/groups."""

    @dataclass(frozen=True)
    class ConnectionProcessed:
        """Event emitted when a message flows through a connection."""

        message: ChatMessage[Any]
        source: MessageNode[Any, Any]
        targets: list[MessageNode[Any, Any]]
        queued: bool
        connection_type: ConnectionType
        timestamp: datetime = field(default_factory=get_now)

    # Original message "coming in"
    message_received = Signal[ChatMessage[Any]]()
    # After any transformation (one for each message, not per target)
    message_forwarded = Signal[ChatMessage[Any]]()
    # Comprehensive signal capturing all information about one "message handling process"
    connection_processed = Signal[ConnectionProcessed]()

    def __init__(
        self,
        source: MessageNode[Any, Any],
        targets: Sequence[MessageNode[Any, Any]],
        group: TeamTalk | None = None,
        *,
        name: str | None = None,
        connection_type: ConnectionType = "run",
        wait_for_connections: bool = False,
        delay: timedelta | None = None,
        queued: bool = False,
        queue_strategy: QueueStrategy = "latest",
        transform: AnyTransformFn[ChatMessage[TTransmittedData]] | None = None,
        filter_condition: AnyFilterFn | None = None,
        stop_condition: AnyFilterFn | None = None,
        exit_condition: AnyFilterFn | None = None,
        session: ConnectionSessionPolicy = "target",
        parallel: bool = False,
        stats_history: int | None = TALK_STATS_HISTORY,
    ) -> None:
        """Initialize talk connection.

        Args:
            source: Agent sending messages
            targets: Agents receiving messages
            group: Optional group this talk belongs to
            name: Optional name for this talk
            connection_type: How to handle messages:
                - "run": Execute message as a new run in target
                - "context": Add message as context to target
                - "forward": Forward message to target's outbox
            wait_for_connections: Whether to wait for all targets to complete
            delay: Optional delay before processing
            queued: Whether messages should be queued for manual processing
            queue_strategy: How to process queued messages:
                - "concat": Combine all messages with newlines
                - "latest": Use only the most recent message
                - "buffer": Process all messages individually
            transform: Optional function to transform messages
            filter_condition: Optional condition for filtering messages
            stop_condition: Optional condition for disconnecting
            exit_condition: Optional condition for stopping the event loop
            session: Which session of the target the messages run in (``run`` and
                ``context``; see ``ConnectionSessionPolicy``)
            parallel: Process a message for the targets at once (and, in the router,
                together with the neighbouring parallel connections of the source)
                instead of one after another
            stats_history: Messages the connection's stats keep (None: all; the
                totals count every message)
        """
        from agentpool.talk.sessions import check_policy_target

        for target in targets:
            check_policy_target(target, session, what=f"Connection to {target.name!r}")
        self.source = source
        self.targets = list(targets)
        # Could perhaps better be an auto-inferring property
        self.name = name or f"{source.name}->{[t.name for t in targets]}"
        self.group = group
        self.delay = delay
        self.active = True
        self.connection_type: ConnectionType = connection_type
        self.wait_for_connections = wait_for_connections
        self.queued = queued
        self.queue_strategy = queue_strategy
        self._pending_messages = defaultdict[str, list[ChatMessage[TTransmittedData]]](list)
        names = {t.name for t in targets}
        self._stats = TalkStats(source_name=source.name, target_names=names, history=stats_history)
        self.transform_fn = transform
        self.filter_condition = filter_condition
        self.stop_condition = stop_condition
        self.exit_condition = exit_condition
        self.session_policy: ConnectionSessionPolicy = session
        self.parallel = parallel
        self._router: Router | None = None
        """The router holding this connection (set as it is added to one)."""
        self._event_callbacks: list[
            tuple[
                ConnectionEventType,
                Callable[[ConnectionEventData[TTransmittedData]], Awaitable[None] | None],
            ]
        ] = []

    def __repr__(self) -> str:
        targets = [t.name for t in self.targets]
        return f"<Talk({self.connection_type}) {self.source.name} -> {targets}>"

    @overload
    def __rshift__(
        self,
        other: MessageNode[Any, str]
        | ProcessorCallback[str]
        | Sequence[MessageNode[Any, str] | ProcessorCallback[str]],
    ) -> TeamTalk[str]: ...

    @overload
    def __rshift__(
        self,
        other: MessageNode[Any, Any]
        | ProcessorCallback[Any]
        | Sequence[MessageNode[Any, Any] | ProcessorCallback[Any]],
    ) -> TeamTalk[Any]: ...

    def __rshift__(
        self,
        other: MessageNode[Any, Any]
        | ProcessorCallback[Any]
        | Sequence[MessageNode[Any, Any] | ProcessorCallback[Any]],
    ) -> TeamTalk[Any]:
        """Add another node as target to the connection or group.

        Example:
            connection >> other_agent  # Connect to single agent
            connection >> Team([agent2, agent3])  # Connect to a team
        """
        from agentpool import Agent, MessageNode
        from agentpool.talk import TeamTalk

        match other:
            case Callable():
                other = Agent.from_callback(other)
                if pool := self.source.agent_pool:
                    other.agent_pool = pool
                    pool.register(other.name, other)
                return self.__rshift__(other)
            case Sequence():
                team_talks = [self.__rshift__(o) for o in other]
                return TeamTalk([self, *team_talks])
            case MessageNode():
                talks = [t.__rshift__(other) for t in self.targets]
                return TeamTalk([self, *talks])
            case _:
                raise TypeError(f"Invalid agent type: {type(other)}")

    async def _evaluate_condition(
        self,
        condition: Callable[..., bool | Awaitable[bool]] | None,
        message: ChatMessage[Any],
        target: MessageNode[Any, Any],
        *,
        default_return: bool = False,
    ) -> bool:
        """Evaluate a condition with flexible parameter handling."""
        from agentpool.talk.registry import EventContext

        if not condition:
            return default_return
        registry = self._router.registry if self._router is not None else None
        ctx = EventContext(
            message=message,
            target=target,
            stats=self.stats,
            registry=registry,
            talk=self,
        )
        return await execute(condition, ctx)

    def on_event(
        self,
        event_type: ConnectionEventType,
        callback: Callable[[ConnectionEventData[TTransmittedData]], Awaitable[None] | None],
    ) -> Self:
        """Call ``callback`` on this connection's events of ``event_type``."""
        self._event_callbacks.append((event_type, callback))
        return self

    async def _emit_connection_event(
        self,
        event_type: ConnectionEventType,
        message: ChatMessage[TTransmittedData] | None,
    ) -> None:
        """Report an event of this connection: to its callbacks, and to its router's triggers."""
        from agentpool.messaging.events import ConnectionEventData

        if not self._event_callbacks and self._router is None:
            return
        event = ConnectionEventData[Any](
            connection=self,
            source="connection",
            connection_name=self.name,
            event_type=event_type,
            message=message,
        )
        for wanted, callback in list(self._event_callbacks):
            if wanted == event_type:
                await execute(callback, event)
        if self._router is not None:
            await self._router.triggers.connection_event(event)

    async def _handle_message(
        self,
        message: ChatMessage[TTransmittedData],
        prompt: str | None = None,
    ) -> list[ChatMessage[Any]]:
        """Handle message forwarding based on connection configuration."""
        # 2. Early exit checks
        if not (self.active and (not self.group or self.group.active)):
            return []
        await self._emit_connection_event("message_received", message)

        # 3. Check exit condition for any target
        for target in self.targets:
            # Exit if condition returns True
            if await self._evaluate_condition(self.exit_condition, message, target):
                raise SystemExit

        # 4. Check stop condition for any target
        for target in self.targets:
            # Stop if condition returns True
            if await self._evaluate_condition(self.stop_condition, message, target):
                self.disconnect()
                return []

        # 5. Transform if configured
        processed_message = message
        if self.transform_fn:
            processed_message = await execute(self.transform_fn, message)
        # 6. First pass: Determine target list
        target_list = [
            target
            for target in self.targets
            if await self._evaluate_condition(
                self.filter_condition,
                processed_message,
                target,
                default_return=True,
            )
        ]
        # 7. emit connection processed event
        await self.connection_processed.emit(
            self.ConnectionProcessed(
                message=processed_message,
                source=self.source,
                targets=target_list,
                queued=self.queued,
                connection_type=self.connection_type,
            )
        )
        # 8. if we have targets, update stats and emit message forwarded
        if target_list:
            self._stats.record(processed_message)
            await self.message_forwarded.emit(processed_message)
            await self._emit_connection_event("message_forwarded", processed_message)

        # 9. Second pass: Actually process for each target
        responses: list[ChatMessage[Any]] = []
        if self.queued:
            for target in target_list:
                self._pending_messages[target.name].append(processed_message)
                await self._emit_connection_event("queue_filled", processed_message)
        elif self.parallel:
            results = await run_all([
                self._process_for_target(processed_message, target, prompt)
                for target in target_list
            ])
            responses = [r for r in results if r is not None]
        else:
            for target in target_list:
                if response := await self._process_for_target(processed_message, target, prompt):
                    responses.append(response)
        await self._emit_connection_event("message_processed", processed_message)
        return responses

    async def _process_for_target(
        self,
        message: ChatMessage[Any],
        target: MessageNode[Any, Any],
        prompt: PromptCompatible | None = None,
    ) -> ChatMessage[Any] | None:
        """Process message for a single target."""
        from agentpool.agents.base_agent import BaseAgent
        from agentpool.delegation.base_team import BaseTeam

        match self.connection_type:
            case "run":
                if self.delay is not None:
                    target.task_manager.run_background(
                        self._run_target(message, target), delay=self.delay
                    )
                    return None
                return await self._run_target(message, target)

            case "context":

                async def add_context() -> None:
                    match target:
                        case BaseTeam():
                            # Add context to all team members
                            for agent in target.iter_agents():
                                agent.staged_content.add_text(str(message.content))
                        case BaseAgent():
                            session = await self._target_session(message, target)
                            with target.use_session(session):
                                target.staged_content.add_text(str(message.content))

                if self.delay is not None:
                    coro = add_context()
                    target.task_manager.run_background(coro, delay=self.delay)
                else:
                    await add_context()
                return None

            case "forward":
                if self.delay is not None:

                    async def delayed_emit() -> None:
                        await target.router.route(target, message)

                    coro = delayed_emit()
                    target.task_manager.run_background(coro, delay=self.delay)
                else:
                    await target.router.route(target, message)
                return None

    async def _run_target(
        self, message: ChatMessage[Any], target: MessageNode[Any, Any]
    ) -> ChatMessage[Any]:
        """Run ``message`` on ``target``, in the session the connection's policy picks."""
        from agentpool.talk.sessions import routed_message, run_in

        session = await self._target_session(message, target)
        with routed_message.set((target, message)):
            if session is None:
                return await target.run_message(message)
            return await run_in(target, message.content, session, parent_id=message.message_id)

    async def _target_session(
        self, message: ChatMessage[Any], target: MessageNode[Any, Any]
    ) -> Session | None:
        """The session of ``target`` that ``message`` runs in: None for the target's own."""
        from agentpool.agents.base_agent import BaseAgent

        if self.session_policy == "target" or not isinstance(target, BaseAgent):
            return None
        sessions = target.router.sessions
        standing = f"connection/{self.name}/{target.name}"
        match self.session_policy:
            case "per_message":
                return sessions.new(target, parent_id=message.session_id)
            case "standing":
                return await sessions.open(target, standing, parent_id=None)
            case "per_source_session":
                if (source_session := message.session_id) is None:  # Nothing to follow
                    return await sessions.open(target, standing, parent_id=None)
                session_id = f"{source_session}/{self.name}/{target.name}"
                return await sessions.open(target, session_id, parent_id=source_session)

    @contextmanager
    def _requeued_on_error(
        self, target: MessageNode[Any, Any], messages: list[ChatMessage[Any]]
    ) -> Generator[None]:
        """Put ``messages`` back in front of ``target``'s queue if processing them fails."""
        try:
            yield
        except BaseException:
            self._pending_messages[target.name][:0] = messages
            raise

    async def trigger(
        self, prompt: PromptCompatible | None = None
    ) -> list[ChatMessage[TTransmittedData]]:
        """Process queued messages. What the target fails on stays queued."""
        if not any(self._pending_messages.values()):
            return []
        await self._emit_connection_event("queue_triggered", None)
        match self.queue_strategy:
            case "buffer":
                results: list[ChatMessage[TTransmittedData]] = []
                # Process each agent's queue
                for target in self.targets:
                    # What is there now: what arrives meanwhile waits for the next trigger
                    for _ in range(len(self._pending_messages[target.name])):
                        if not (queue := self._pending_messages[target.name]):
                            break  # Another trigger took it
                        msg = queue.pop(0)
                        with self._requeued_on_error(target, [msg]):
                            if resp := await self._process_for_target(msg, target, prompt):
                                results.append(resp)
                return results

            case "latest":
                results = []
                # Get latest message for each agent
                for target in self.targets:
                    # Taken out first: what arrives while it runs waits for the next trigger
                    if queue := self._pending_messages.pop(target.name, None):
                        with self._requeued_on_error(target, queue):
                            if resp := await self._process_for_target(queue[-1], target, prompt):
                                results.append(resp)
                return results

            case "concat":
                results = []
                # Concat messages per agent
                for target in self.targets:
                    # Taken out first: what arrives while it runs waits for the next trigger
                    if not (queue := self._pending_messages.pop(target.name, None)):
                        continue

                    base = queue[-1]
                    contents = [str(m.content) for m in queue]
                    meta = {
                        **base.metadata,
                        "merged_count": len(queue),
                        "queue_strategy": self.queue_strategy,
                    }
                    content = "\n\n".join(contents)
                    merged = replace(base, content=content, metadata=meta)  # type: ignore[arg-type]

                    with self._requeued_on_error(target, queue):
                        if response := await self._process_for_target(merged, target, prompt):
                            results.append(response)

                return results
            case _:
                raise ValueError(f"Invalid queue strategy: {self.queue_strategy}")

    def when(self, condition: AnyFilterFn) -> Self:
        """Add condition for message forwarding."""
        self.filter_condition = condition
        return self

    def transform[TNewData](
        self,
        transformer: Callable[
            [ChatMessage[TTransmittedData]],
            ChatMessage[TNewData] | Awaitable[ChatMessage[TNewData]],
        ],
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Talk[TNewData]:
        """Chain a new transformation after existing ones.

        Args:
            transformer: Function to transform messages
            name: Optional name for debugging
            description: Optional description

        Returns:
            New Talk instance with chained transformation

        Example:
            ```python
            talk = (agent1 >> agent2)
                .transform(parse_json)      # str -> dict
                .transform(extract_values)  # dict -> list
            ```
        """
        new_talk = Talk[TNewData](
            source=self.source,
            targets=self.targets,
            connection_type=self.connection_type,
            session=self.session_policy,
        )

        if self.transform_fn is not None:
            oldtransform_fn = self.transform_fn

            async def chainedtransform_fn(
                data: ChatMessage[TTransmittedData],
            ) -> ChatMessage[TNewData]:
                intermediate = await execute(oldtransform_fn, data)
                return await execute(transformer, intermediate)

            new_talk.transform_fn = chainedtransform_fn  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
        else:
            new_talk.transform_fn = transformer  # type: ignore[assignment]  # ty:ignore[invalid-assignment]

        return new_talk

    @asynccontextmanager
    async def paused(self) -> AsyncGenerator[Self]:
        """Temporarily set inactive."""
        previous = self.active
        self.active = False
        try:
            yield self
        finally:
            self.active = previous

    def disconnect(self) -> None:
        """Permanently disconnect the connection (its router drops it)."""
        self.active = False
        if self._router is not None:
            self._router.remove(self)

    @property
    def stats(self) -> TalkStats:
        """Get current connection statistics."""
        return self._stats


class TeamTalk[TTransmittedData = Any](list["Talk | TeamTalk"]):
    """Group of connections with aggregate operations."""

    def __init__(
        self, talks: Sequence[Talk[TTransmittedData] | TeamTalk[TTransmittedData]]
    ) -> None:
        super().__init__(talks)
        self.filter_condition: AnyFilterFn | None = None
        self.active = True

    def __repr__(self) -> str:
        return f"TeamTalk({list(self)})"

    def __rshift__(
        self,
        other: MessageNode[Any, Any]
        | ProcessorCallback[Any]
        | Sequence[MessageNode[Any, Any] | ProcessorCallback[Any]],
    ) -> TeamTalk[Any]:
        """Add another node as target to the connection or group.

        Example:
            connection >> other_agent  # Connect to single agent
            connection >> Team([agent2, agent3])  # Connect to a team
        """
        from agentpool import Agent, MessageNode
        from agentpool.talk import TeamTalk

        match other:
            case Callable():
                other = Agent.from_callback(other)
                for talk_ in self.iter_talks():
                    if pool := talk_.source.agent_pool:
                        other.agent_pool = pool
                        pool.register(other.name, other)
                        break
                return self.__rshift__(other)
            case Sequence():
                team_talks = [self.__rshift__(o) for o in other]
                return TeamTalk([self, *team_talks])
            case MessageNode():
                talks = [t.connect_to(other) for t in self.targets]
                return TeamTalk([self, *talks])
            case _:
                raise TypeError(f"Invalid agent type: {type(other)}")

    @property
    def targets(self) -> list[MessageNode[Any, Any]]:
        """Get all targets from all connections."""
        return [t for talk in self for t in talk.targets]

    def iter_talks(self) -> Iterator[Talk]:
        """Get all contained talks."""
        for t in self:
            match t:
                case Talk():
                    yield t
                case TeamTalk():
                    yield from t.iter_talks()

    async def _handle_message(self, message: ChatMessage[Any], prompt: str | None = None) -> None:
        for talk in self:
            await talk._handle_message(message, prompt)

    async def trigger(self, prompt: PromptCompatible | None = None) -> list[ChatMessage[Any]]:
        messages = []
        for talk in self:
            messages.extend(await talk.trigger(prompt))
        return messages

    @classmethod
    def from_nodes(
        cls,
        agents: Sequence[MessageNode[Any, Any]],
        targets: list[MessageNode[Any, Any]] | None = None,
    ) -> Self:
        """Create TeamTalk from a collection of agents."""
        return cls([Talk(agent, targets or []) for agent in agents])

    @asynccontextmanager
    async def paused(self) -> AsyncGenerator[Self]:
        """Temporarily set inactive."""
        previous = self.active
        self.active = False
        try:
            yield self
        finally:
            self.active = previous

    def has_active_talks(self) -> bool:
        """Check if any contained talks are active."""
        return any(talk.active for talk in self)

    def get_active_talks(self) -> list[Talk | TeamTalk]:
        """Get list of currently active talks."""
        return [talk for talk in self if talk.active]

    @property
    def stats(self) -> AggregatedTalkStats:
        """Get aggregated statistics for all connections."""
        return AggregatedTalkStats(stats=[talk.stats for talk in self])

    def when(self, condition: AnyFilterFn) -> Self:
        """Add condition to all connections in group."""
        for talk in self:
            talk.when(condition)
        return self

    def disconnect(self) -> None:
        """Disconnect all connections in group."""
        for talk in self:
            talk.disconnect()
