"""Voice sessions with an agent: the user talks to it, and it works on what they ask.

An agent with ``capabilities.realtime`` holds a voice call beside its turns
(``BaseAgent.start_realtime``). The audio doesn't pass through agentpool: the client makes
a WebRTC offer, the agent's backend answers it, and the two talk directly. What comes
through here is the signaling and what is said, as text. Work the user asks for runs as
turns of the session (``BaseAgent.BackgroundEvent.own_turn``).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@dataclass(frozen=True, kw_only=True)
class RealtimeTranscript:
    """Something the user or the agent says."""

    role: Literal["user", "assistant"]
    text: str
    """The next piece, or all of it once ``final``."""
    final: bool = False
    type: Literal["transcript"] = "transcript"


@dataclass(frozen=True, kw_only=True)
class RealtimeFailure:
    """Something went wrong in the call (it goes on, unless it closes too)."""

    message: str
    type: Literal["error"] = "error"


@dataclass(frozen=True, kw_only=True)
class RealtimeClosed:
    """The call ended: its last event."""

    reason: str | None = None
    type: Literal["closed"] = "closed"


type RealtimeEvent = RealtimeTranscript | RealtimeFailure | RealtimeClosed


class RealtimeCall(Protocol):
    """A voice call in progress."""

    @property
    def answer(self) -> str:
        """The SDP answer to the client's offer."""
        ...

    def events(self) -> AsyncIterator[RealtimeEvent]:
        """What happens in the call, up to its :class:`RealtimeClosed` (for one reader)."""
        ...

    async def stop(self) -> None:
        """Hang up (nothing happens if the call is over). Turns it started go on."""
        ...
