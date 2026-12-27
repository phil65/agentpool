"""What the OpenCode V2 agent keeps per session on the server.

All sessions of the agent share one server and one event stream: events, permission
requests and tool calls name their OpenCode session, and find their turn and their
agentpool session through these.
"""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agentpool.agents.opencode_v2_agent.inbox import V2Inbox
from agentpool.agents.opencode_v2_agent.subagents import V2Subagents


if TYPE_CHECKING:
    from contextvars import Context
    import weakref

    from agentpool.agents.events.reconstructor import MessageReconstructor
    from agentpool.agents.opencode_v2_agent.events import V2EventTracker
    from agentpool.sessions import Session
    from agentpool.sessions.environment import SessionEnvironment
    from agentpool.ui.base import InputProvider


@dataclass
class V2Turn:
    """A running turn of ours on one OpenCode session."""

    session_id: str
    """The OpenCode session it runs on."""
    tracker: V2EventTracker
    input_provider: InputProvider | None
    """Answers the turn's permission requests and forms."""
    context: Context
    """Context variables of the turn (its runtime, its session environment): the event
    stream's task has none of them, so what it starts for the turn runs in a copy."""
    queue: asyncio.Queue[Any] = field(default_factory=asyncio.Queue)
    """Events of the server's stream (of all sessions: the tracker picks the turn's)."""


@dataclass
class IdleTurn:
    """A turn another client of the server drives on a session of ours."""

    tracker: V2EventTracker
    reconstructor: MessageReconstructor
    message_id: str
    session: Session | None
    """The agentpool session (None: the agent's default one)."""


@dataclass
class V2SessionState:
    """An OpenCode session bound to one of the agent's sessions."""

    session_id: str
    """The OpenCode session."""
    owner: weakref.ref[Session] | None = None
    """The agentpool session it belongs to; None for the agent's default session. Weak, and
    void once the session is closed (``OpenCodeV2Agent._live_state``)."""
    directory: str | None = None
    """Where it works (None: not known yet). The server runs MCP servers per directory."""
    active_model: str | None = None
    """The model it runs, as last known (``provider/model``)."""
    applied_model: tuple[str | None, str | None] | None = None
    """Model and variant setting last applied to it (None: not known, e.g. restored)."""
    input_provider: InputProvider | None = None
    """Of our last turn on it: answers the subagents it left running in the background."""
    environment: SessionEnvironment | None = None
    """Session environment of our last turn on it."""
    inbox: V2Inbox = field(default_factory=V2Inbox)
    subagents: V2Subagents = field(default_factory=V2Subagents)
    """OpenCode's own subagents working for it."""
    idle: IdleTurn | None = None
    """The turn another client drives on it, if one runs."""
    reloading: asyncio.Lock = field(default_factory=asyncio.Lock)
    """Held while its history is reloaded: the reload that started last wins."""
