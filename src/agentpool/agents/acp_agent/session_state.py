"""ACP Agent - Session state tracking (ACP v2)."""

import asyncio
from collections import deque
from dataclasses import dataclass, field as dataclass_field
from typing import TYPE_CHECKING

from agentpool.agents.events.ordering import ToolEventOrder
from agentpool.log import get_logger


if TYPE_CHECKING:
    from aclientp.schema.v2 import (
        AvailableCommandsUpdate,
        Cost,
        IdleStateSessionUpdate,
        SessionConfigOption,
        SessionUpdate,
    )

    from agentpool.ui.base import InputProvider

logger = get_logger(__name__)

PROTOCOL_VERSION = 2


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

    tool_event_order: ToolEventOrder = dataclass_field(default_factory=ToolEventOrder)
    """Holds a bridge tool's progress until the remote agent announced its call (per
    session: a turn ending flushes its own held events only)."""

    updates: deque[SessionUpdate] = dataclass_field(default_factory=deque)
    """Raw ACP v2 session updates - single source of truth for stream data."""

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

    is_loading: bool = False
    """Flag indicating session is being resumed with replay (collecting updates)."""

    replay_complete: bool = False
    """Set to True once ``replay_complete`` is received during ``session/resume``."""

    _load_updates: list[SessionUpdate] = dataclass_field(default_factory=list)
    """Separate list for collecting updates during replay (not consumed by streaming)."""

    def clear(self) -> None:
        """Clear stream-related state for a new prompt turn."""
        self.updates.clear()
        # Note: Don't clear config_options, available_commands, title, etc. - those persist

    def add_update(self, update: SessionUpdate) -> None:
        """Add a raw ACP update to the queue."""
        self.updates.append(update)
        # Also collect for replay if we're loading
        if self.is_loading:
            self._load_updates.append(update)

    def pop_update(self) -> SessionUpdate | None:
        """Pop and return the next update, or None if empty."""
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
