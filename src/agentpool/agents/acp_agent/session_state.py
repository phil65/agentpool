"""ACP Agent - Session state tracking (ACP v2)."""

import asyncio
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field as dataclass_field
import time
from typing import TYPE_CHECKING

from aclientp.schema.v2 import IdleStateSessionUpdate, UserMessage, is_set

from agentpool.agents.events import SteerInsertedEvent
from agentpool.agents.events.ordering import ToolEventOrder
from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Generator

    from aclientp.schema.v2 import (
        AvailableCommandsUpdate,
        Cost,
        CumulativeUsage,
        PromptResponse,
        SessionConfigOption,
        SessionUpdate,
        TokenUsage,
        UsageUpdate,
    )

    from agentpool.agents.prompt_injection import SteerHandle
    from agentpool.ui.base import InputProvider

logger = get_logger(__name__)

PROTOCOL_VERSION = 2


@dataclass
class PendingSteer:
    """One in-flight ``session/prompt(delivery="steer")`` request for an active turn."""

    steer_id: str
    text: str
    handle: SteerHandle
    fallback_to_queue: bool = False
    sent: asyncio.Event = dataclass_field(default_factory=asyncio.Event)
    """Set once the JSON-RPC frame is written and ``request_id`` is recorded."""
    request_id: int | None = None
    """JSON-RPC request ID for ``$/cancel_request`` withdrawal."""
    task: asyncio.Task[PromptResponse | None] | None = None
    """Task awaiting the peer's response (returns PromptResponse on insert, else None)."""
    message_id: str | None = None
    """Assigned synchronously in ``on_answered`` when the peer responds with ``messageId``."""
    answered_epoch: int | None = None
    """``ACPSessionState.idle_epoch`` when ``on_answered`` saw the response frame."""
    emitted: bool = False
    """True once ``SteerInsertedEvent`` has been emitted for this steer."""
    cancel_sent: bool = False
    """True once ``$/cancel_request`` has been sent for this request."""
    withdrawing: bool = False
    """True when the caller initiated ``SteerHandle.withdraw()``."""


@dataclass(frozen=True, slots=True)
class SteerInsertedMarker:
    """Queue item placing a steer insertion in FIFO order when ``user_message`` was missed."""

    steer: PendingSteer


type SessionQueueItem = SessionUpdate | SteerInsertedMarker


class TimeoutableEvent(asyncio.Event):
    """Event that can be waited on with a timeout."""

    async def wait_with_timeout(self, timeout: float | None = None) -> bool:
        if timeout:
            return await asyncio.wait_for(super().wait(), timeout)
        return await super().wait()


@dataclass
class ACPSessionState:
    """Tracks state of an ACP v2 session.

    Raw ACP v2 SessionUpdate objects are stored as the single source of truth.
    Conversion to native events happens lazily during streaming consumption.
    """

    session_id: str
    """The session ID from the ACP server."""

    pool_session_id: str | None = None
    """The pool session this ACP session belongs to; None for the agent's default one."""

    of_task: bool = False
    """Whether that is a child session (a task's, a worker's, a team member's)."""

    has_bridge: bool = False
    """Whether this ACP session was opened with the tool bridge in its MCP servers."""

    last_used: float = dataclass_field(default_factory=time.monotonic)
    """When a turn last started in it."""

    holds: int = 0
    """Requests outside of turns that need it open (see :meth:`held`)."""

    update_event: TimeoutableEvent = dataclass_field(default_factory=TimeoutableEvent)
    """Set when an update of this session arrives (the turn's stream waits on it)."""

    input_provider: InputProvider | None = None
    """Input provider of the turn running on this session (permission requests)."""

    turn_done: asyncio.Future[IdleStateSessionUpdate] | None = None
    """Resolved when ``state_update`` with ``state == "idle"`` ends the active turn."""

    active_turn_session_id: str | None = None
    """ACP session ID of the active turn (differs from ``session_id`` for ephemeral forks)."""

    foreground_state: str | None = None
    """Latest foreground state reported via ``state_update``."""

    background: bool = False
    """Whether the latest ``state_update`` names background work that still runs."""

    tool_event_order: ToolEventOrder = dataclass_field(default_factory=ToolEventOrder)
    """Holds a bridge tool's progress until the remote agent announced its call (per
    session: a turn ending flushes its own held events only)."""

    updates: deque[SessionQueueItem] = dataclass_field(default_factory=deque)
    """Raw ACP v2 session updates (including ``idle``) and steer markers in FIFO wire order."""

    idle_epoch: int = 0
    """Count of incoming ``state_update: idle`` frames seen on the wire during this turn."""

    pending_steers: list[PendingSteer] = dataclass_field(default_factory=list)
    """Mid-turn steers sent via ``delivery: "steer"`` during the active turn."""

    answered_steers: dict[str, PendingSteer] = dataclass_field(default_factory=dict)
    """Answered steers keyed by the remote's ``messageId``."""

    seen_user_message_ids: set[str] = dataclass_field(default_factory=set)
    """``messageId``s of ``user_message`` updates observed during the active turn."""

    initial_message_id: str | None = None
    """``messageId`` of the turn's initial ``session/prompt`` response."""

    steer_answered_event: asyncio.Event = dataclass_field(default_factory=asyncio.Event)
    """Set whenever a pending steer receives a response or finishes."""

    waiting_user_message_ids: set[str] = dataclass_field(default_factory=set)
    """``UserMessage.message_id``s currently paused in the stream adapter awaiting response."""

    config_options: list[SessionConfigOption] = dataclass_field(default_factory=list)
    """Unified session config options (including category ``"mode"`` and ``"model"``)."""

    available_commands: AvailableCommandsUpdate | None = None
    """Available commands from the agent."""

    title: str | None = None
    """Session title updated via ``session_info_update``."""

    updated_at: str | None = None
    """RFC 3339 timestamp updated via ``session_info_update``."""

    context_used: int | None = None
    """Latest context tokens used reported via ``usage_update``."""

    context_size: int | None = None
    """Latest context window size reported via ``usage_update``."""

    session_cost: Cost | None = None
    """Latest cumulative session cost reported via ``usage_update``."""

    cumulative_usage: CumulativeUsage | None = None
    """The agent's running token total for the session and its subagents, reported via
    ``usage_update`` (each value replaces the last; never added to ``token_usage``)."""

    turn_token_usage: list[TokenUsage] = dataclass_field(default_factory=list)
    """``token_usage`` updates since the turn started: the model calls it made so far."""

    is_loading: bool = False
    """Flag indicating session is being resumed with replay (collecting updates)."""

    replay_complete: bool = False
    """Set to True once ``replay_complete`` is received during ``session/resume``."""

    _load_updates: list[SessionUpdate] = dataclass_field(default_factory=list)
    """Separate list for collecting updates during replay (not consumed by streaming)."""

    @property
    def working(self) -> bool:
        """Whether it is needed open: held, or the remote runs something in it.

        The remote also does on its own, between our turns.
        """
        remote = self.background or self.foreground_state in ("running", "requires_action")
        return self.holds > 0 or remote

    @contextmanager
    def held(self) -> Generator[None]:
        """Keep it open while the block runs (it isn't closed as idle)."""
        self.holds += 1
        try:
            yield
        finally:
            self.holds -= 1

    def clear(self) -> None:
        """Clear stream-related state for a new prompt turn."""
        self.updates.clear()
        self.idle_epoch = 0
        self.turn_token_usage.clear()
        self.clear_turn_steers()
        # Note: Don't clear config_options, available_commands, title, etc. - those persist

    def apply_usage_update(self, update: UsageUpdate) -> None:
        """Apply a ``usage_update``: a patch, an omitted field keeps its value, None clears it."""
        if is_set(update.used):
            self.context_used = update.used
        if is_set(update.size):
            self.context_size = update.size
        if is_set(update.cost):
            self.session_cost = update.cost
        if is_set(update.cumulative_usage):
            self.cumulative_usage = update.cumulative_usage

    def clear_turn_steers(self) -> None:
        """Clear per-turn steer tracking state."""
        self.pending_steers.clear()
        self.answered_steers.clear()
        self.seen_user_message_ids.clear()
        self.initial_message_id = None
        self.waiting_user_message_ids.clear()
        self.steer_answered_event.clear()

    def add_update(self, update: SessionUpdate) -> None:
        """Add a raw ACP update to the queue."""
        if isinstance(update, UserMessage):
            self.seen_user_message_ids.add(update.message_id)
        self.updates.append(update)
        # Also collect for replay if we're loading (never replay idle markers)
        if self.is_loading and not isinstance(update, IdleStateSessionUpdate):
            self._load_updates.append(update)

    def add_idle(self, idle: IdleStateSessionUpdate) -> None:
        """Enqueue an ``idle`` state update in FIFO order without adding it to replay."""
        self.updates.append(idle)
        self.update_event.set()

    def add_steer_marker(self, steer: PendingSteer) -> None:
        """Enqueue a steer-inserted marker in FIFO order."""
        self.updates.append(SteerInsertedMarker(steer=steer))
        self.update_event.set()

    def has_queued_user_message(self, message_id: str) -> bool:
        """Whether a ``UserMessage`` with ``message_id`` is still queued in ``updates``."""
        return any(
            isinstance(item, UserMessage) and item.message_id == message_id for item in self.updates
        )

    def record_steer_answered(self, steer: PendingSteer, message_id: str) -> None:
        """Record that the remote accepted ``steer`` with ``message_id`` (in ``on_answered``)."""
        steer.message_id = message_id
        steer.answered_epoch = self.idle_epoch
        self.answered_steers[message_id] = steer
        self.steer_answered_event.set()
        # If UserMessage(message_id) was already popped (and is not currently paused waiting
        # for this response), place a marker right now before any later notification is read.
        if (
            not steer.emitted
            and message_id in self.seen_user_message_ids
            and message_id not in self.waiting_user_message_ids
            and not self.has_queued_user_message(message_id)
        ):
            self.add_steer_marker(steer)

    def has_unanswered_steers(self) -> bool:
        """Whether any pending steer has not yet received a response or finished."""
        return any(
            s.message_id is None and (s.task is None or not s.task.done())
            for s in self.pending_steers
        )

    async def wait_for_steer_answer(self, message_id: str, *, timeout: float = 0.5) -> None:
        """Briefly pause on an unmatched ``user_message`` so a trailing response can match it.

        Per RFD #1261, an agent may emit ``user_message(messageId)`` and immediately stream
        the next reply chunk before the JSON-RPC response carrying ``messageId`` hits the
        wire one tick later. Pausing here keeps ``SteerInsertedEvent`` strictly ahead of
        the reply chunks without blocking indefinitely if the ``user_message`` came from
        another client on a shared session.
        """
        if message_id == self.initial_message_id or message_id in self.answered_steers:
            return
        if not self.has_unanswered_steers():
            return
        self.waiting_user_message_ids.add(message_id)
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            while message_id not in self.answered_steers and self.has_unanswered_steers():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return
                self.steer_answered_event.clear()
                if message_id in self.answered_steers or not self.has_unanswered_steers():
                    return
                try:
                    await asyncio.wait_for(self.steer_answered_event.wait(), timeout=remaining)
                except TimeoutError:
                    return
        finally:
            self.waiting_user_message_ids.discard(message_id)

    def emit_steer_inserted(self, steer: PendingSteer) -> SteerInsertedEvent | None:
        """Mark ``steer`` inserted and return its ``SteerInsertedEvent`` once."""
        if steer.emitted:
            return None
        steer.emitted = True
        steer.handle.mark_inserted()
        return SteerInsertedEvent(steer_id=steer.handle.steer_id, text=steer.text)

    def consume_steer_for_user_message(self, message_id: str) -> SteerInsertedEvent | None:
        """Match a ``UserMessage`` update to an answered steer and emit its event."""
        if (steer := self.answered_steers.get(message_id)) is None:
            return None
        return self.emit_steer_inserted(steer)

    def flush_answered_steers(self, *, max_epoch: int) -> list[SteerInsertedEvent]:
        """Emit events for steers answered by ``max_epoch`` whose ``user_message`` never came."""
        return [
            ev
            for steer in self.pending_steers
            if not steer.emitted
            and steer.message_id is not None
            and steer.answered_epoch is not None
            and steer.answered_epoch <= max_epoch
            and (ev := self.emit_steer_inserted(steer)) is not None
        ]

    def remove_pending_steer(self, steer: PendingSteer) -> None:
        """Remove ``steer`` from the active turn's pending list if present."""
        if steer in self.pending_steers:
            self.pending_steers.remove(steer)

    def pop_update(self) -> SessionQueueItem | None:
        """Pop and return the next queued item, or None if empty."""
        if self.updates:
            return self.updates.popleft()
        return None

    def has_pending_updates(self) -> bool:
        """Check if there are unconsumed updates."""
        return len(self.updates) > 0

    def start_load(self) -> None:
        """Start collecting updates for session resume replay."""
        self.is_loading = True
        self.replay_complete = False
        self._load_updates.clear()

    def mark_replay_complete(self) -> None:
        """Mark replay as complete so subsequent updates are not included in replay history."""
        self.replay_complete = True
        self.is_loading = False

    def finish_load(self) -> list[SessionUpdate]:
        """Finish loading and return collected updates."""
        self.is_loading = False
        updates = list(self._load_updates)
        self._load_updates.clear()
        return updates
