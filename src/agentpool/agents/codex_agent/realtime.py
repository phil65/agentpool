"""Codex's realtime voice as :class:`~agentpool.agents.realtime.RealtimeCall`."""

from typing import TYPE_CHECKING

from codexed.models import (
    ThreadRealtimeClosedMessage,
    ThreadRealtimeErrorMessage,
    ThreadRealtimeTranscriptDeltaMessage,
    ThreadRealtimeTranscriptDoneMessage,
    WebrtcThreadRealtimeStartTransport,
)

from agentpool.agents.realtime import RealtimeClosed, RealtimeFailure, RealtimeTranscript


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Self

    from codexed import Session
    from codexed.client.realtime import RealtimeSession
    from codexed.models import CodexEvent

    from agentpool.agents.realtime import RealtimeEvent


def to_realtime_event(event: CodexEvent) -> RealtimeEvent | None:
    """A Codex realtime event, if it is one to report."""
    match event:
        case ThreadRealtimeTranscriptDeltaMessage(params=data) if data.role in {
            "user",
            "assistant",
        }:
            return RealtimeTranscript(role=data.role, text=data.delta)
        case ThreadRealtimeTranscriptDoneMessage(params=data) if data.role in {
            "user",
            "assistant",
        }:
            return RealtimeTranscript(role=data.role, text=data.text, final=True)
        case ThreadRealtimeErrorMessage(params=data):
            return RealtimeFailure(message=data.message)
        case ThreadRealtimeClosedMessage(params=data):
            return RealtimeClosed(reason=data.reason)
        case _:
            return None


class CodexRealtimeCall:
    """A voice call on a Codex thread.

    Which account pays is up to Codex: with a ChatGPT login it is the plan.
    """

    def __init__(self, session: RealtimeSession) -> None:
        self._session = session
        self._stopping = False

    @classmethod
    async def start(cls, thread: Session, offer: str) -> Self:
        """Start a call on ``thread``, answering the WebRTC ``offer``.

        Raises:
            RealtimeError: Codex didn't take it (e.g. a usage limit, an invalid offer)
        """
        transport = WebrtcThreadRealtimeStartTransport(sdp=offer)
        session = thread.realtime("audio", transport=transport, version="v3")
        await session.__aenter__()
        return cls(session)

    @property
    def answer(self) -> str:
        return self._session.sdp_answer or ""

    async def events(self) -> AsyncIterator[RealtimeEvent]:
        async for event in self._session:
            if (converted := to_realtime_event(event)) is not None:
                yield converted
                if isinstance(converted, RealtimeClosed):
                    return
        # Codex didn't confirm the end, or the app-server is gone
        yield RealtimeClosed(reason="requested" if self._stopping else None)

    async def stop(self) -> None:
        self._stopping = True
        await self._session.__aexit__(None, None, None)
