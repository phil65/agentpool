"""Where a turn ended in the backend's own session.

Claude Code and Codex keep the conversation themselves, its parts named with their own IDs.
A turn's answer notes in its metadata where it ended there, so a fork or a rewind can cut
their session where ours is cut. A position names its session too: the copied answers of a
fork keep pointing into the session they were given in, where they still are.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self


if TYPE_CHECKING:
    from agentpool.common_types import SimpleJsonType
    from agentpool.messaging import ChatMessage


SESSION_KEY = "sdk_session_id"
POSITION_KEY = "sdk_position"


@dataclass(frozen=True)
class BackendPosition:
    """The end of a turn in a session of the backend."""

    session_id: str
    """The backend's session (a Claude Code session, a Codex thread)."""

    position: str
    """The turn's end in it: Claude Code's last message (UUID), Codex's turn ID."""

    def metadata(self) -> SimpleJsonType:
        """The position as metadata of the turn's answer."""
        return {SESSION_KEY: self.session_id, POSITION_KEY: self.position}

    @classmethod
    def of(cls, message: ChatMessage[Any]) -> Self | None:
        """Where the turn of the answer ``message`` ended, if it was noted."""
        match message.metadata:
            case {"sdk_session_id": str(session_id), "sdk_position": str(position)}:
                return cls(session_id, position)
            case _:
                return None
