"""The messages on their way to the model of an OpenCode session."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from agentpool.agents.events import UserMessageEvent


@dataclass
class V2Inbox:
    """The prompts of one OpenCode session that wait for their delivery."""

    ours: set[str] = field(default_factory=set)
    """IDs of those we sent."""
    others: dict[str, UserMessageEvent] = field(default_factory=dict)
    """Those of other clients by ID, as the events that announce their delivery."""
