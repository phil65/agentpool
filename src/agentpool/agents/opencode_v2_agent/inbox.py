"""The messages on their way to the model of an OpenCode session."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from agentpool.agents.events import SyntheticMessageEvent, UserMessageEvent


@dataclass
class V2Inbox:
    """The messages of one OpenCode session that wait for their delivery."""

    silent: set[str] = field(default_factory=set)
    """IDs of what is not announced: the prompts we sent, and what is no message."""
    others: dict[str, UserMessageEvent | SyntheticMessageEvent] = field(default_factory=dict)
    """Those of other clients and of the server itself (results of background jobs) by ID,
    as the events that announce their delivery."""
