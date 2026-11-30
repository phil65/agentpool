"""Event types of the pool's activity feed, served over MCP Events (SEP-3415).

One Pydantic model per activity kind (``session.<kind>``, custom events ``pool.event``):
its fields are the event payload, its docstring the description, and the keyword
parameters of ``for_subscription`` the subscription arguments.
"""

from datetime import datetime
from fnmatch import fnmatchcase
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, Field

from agentpool.sessions.activity import ActivityKind, CompactionStatus, SessionState, StopReason


class ActivityEvent(BaseModel):
    """Fields every activity event has."""

    session_id: str
    agent: str
    timestamp: datetime

    def for_subscription(
        self,
        agent: Annotated[str | None, Field(description="Only this agent's sessions")] = None,
        session_id: Annotated[str | None, Field(description="Only this session")] = None,
    ) -> Self | None:
        if agent not in (None, self.agent) or session_id not in (None, self.session_id):
            return None
        return self


class SessionStateUpdate(ActivityEvent):
    """A session's foreground state changed: running, requires_action (waiting for the user), or idle (with stop_reason end_turn / cancelled / error, usage, error)."""  # noqa: E501

    state: SessionState
    stop_reason: StopReason | None = None
    usage: dict[str, int] | None = None
    error: str | None = None


class SessionInfoUpdate(ActivityEvent):
    """A session was created or got its title (title, parent_id)."""

    title: str | None = None
    parent_id: str | None = None


class SessionUsageUpdate(ActivityEvent):
    """Context fill after a response: used tokens of size (null when unknown), and the session's cost so far (cost, currency)."""  # noqa: E501

    used: int | None = None
    size: int | None = None
    cost: float | None = None
    currency: Literal["USD"] = "USD"


class SessionNotice(ActivityEvent):
    """Information for the user, not part of the conversation (severity, title, description)."""

    severity: str
    title: str
    description: str | None = None


class SessionCompactionUpdate(ActivityEvent):
    """A context compaction started or ended (compaction_id, status in_progress / completed / failed, trigger, pre_tokens, error)."""  # noqa: E501

    compaction_id: str
    status: CompactionStatus
    trigger: str | None = None
    pre_tokens: int | None = None
    error: str | None = None


class SessionTurnCompleted(ActivityEvent):
    """A turn ended, with any outcome (turn_id, outcome, stop_reason, message_id, preview, usage, cost). Read the whole answer from the resource agentpool://sessions/{session_id}/messages/{message_id}."""  # noqa: E501

    turn_id: str
    """The prompt's message ID."""
    outcome: Literal["completed", "cancelled", "limit_reached", "failed", "refused"]
    stop_reason: StopReason
    message_id: str | None = None
    """The answer's message ID (None: the turn ended without an answer)."""
    preview: str | None = None
    """The start of the answer (up to 200 characters)."""
    error: str | None = None
    usage: dict[str, int] | None = None
    cost: float | None = None
    duration: float
    """Seconds from the prompt to the end."""
    parent_session_id: str | None = None
    parent_turn_id: str | None = None
    """The turn that caused this one (a subagent call, a routing source), if known."""


class PoolEvent(BaseModel):
    """A custom event: an agent published it (publish_event tool) or an event source configured in pool_server.publish_sources fired (agent and session_id empty). topic names it; data is free-form."""  # noqa: E501

    topic: str
    data: dict[str, Any]
    agent: str | None = None
    """The publishing agent (None: an event source)."""
    session_id: str | None = None
    """The publishing agent's session (None: an event source)."""
    timestamp: datetime

    def for_subscription(
        self,
        topic: Annotated[
            str | None,
            Field(description="Only these topics: a name or a glob such as 'review.*'"),
        ] = None,
        agent: Annotated[str | None, Field(description="Only this agent's events")] = None,
        session_id: Annotated[str | None, Field(description="Only this session")] = None,
    ) -> Self | None:
        if not topic_matches(self.topic, topic):
            return None
        if agent not in (None, self.agent) or session_id not in (None, self.session_id):
            return None
        return self


def topic_matches(topic: str, pattern: str | None) -> bool:
    """Whether ``topic`` matches a subscription's ``topic`` (a name or a glob)."""
    return pattern is None or fnmatchcase(topic, pattern)


ACTIVITY_EVENT_MODELS: dict[ActivityKind, tuple[str, type[BaseModel]]] = {
    "state_update": ("session.state_update", SessionStateUpdate),
    "info_update": ("session.info_update", SessionInfoUpdate),
    "usage_update": ("session.usage_update", SessionUsageUpdate),
    "notice": ("session.notice", SessionNotice),
    "compaction_update": ("session.compaction_update", SessionCompactionUpdate),
    "turn_completed": ("session.turn_completed", SessionTurnCompleted),
    "event": ("pool.event", PoolEvent),
}
"""Activity kind -> event type name and payload model."""
