"""Stream adapter for converting ACP v2 session updates to agentpool events.

The ACP agent communicates via a subprocess or remote transport running ACP v2
(or ACP v1 through ``wrap_v1_compat``). Session updates are pushed into an
ACPSessionState queue, and this adapter polls that queue (gated by an asyncio
event) until the turn's ``turn_done`` future resolves on ``state_update: idle``.
"""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from agentpool.agents.acp_agent.acp_converters import ACPStreamConverter
from agentpool.utils.streams.streamed_response import StreamedResponse
from agentpool.utils.time_utils import get_now


if TYPE_CHECKING:
    import asyncio
    from collections.abc import AsyncIterator
    from datetime import datetime

    from aclientp.schema.v2 import IdleStateSessionUpdate

    from agentpool.agents.acp_agent.session_state import ACPSessionState, TimeoutableEvent
    from agentpool.agents.events import RichAgentStreamEvent


@dataclass(kw_only=True)
class AcpAgentStreamedResponse(StreamedResponse):
    """Streamed ACP v2 response that polls session state until ``turn_done`` resolves."""

    state: ACPSessionState
    update_event: TimeoutableEvent
    turn_done: asyncio.Future[IdleStateSessionUpdate]
    agent_name: str
    session_id: str
    _timestamp: datetime = field(default_factory=get_now)
    _model_name: str | None = None

    async def _get_event_iterator(self) -> AsyncIterator[RichAgentStreamEvent[str]]:
        """Poll raw updates from ACP state, convert to events, until the turn reaches idle."""
        converter = ACPStreamConverter(session_id=self.session_id)
        while not self.turn_done.done():
            try:
                await self.update_event.wait_with_timeout(0.05)
                self.update_event.clear()
            except TimeoutError:
                pass
            while (update := self.state.pop_update()) is not None:
                for native_event in converter.convert(update):
                    yield self._enrich(native_event)
        # Drain any remaining updates after the turn ends
        while (update := self.state.pop_update()) is not None:
            for native_event in converter.convert(update):
                yield self._enrich(native_event)

    def _enrich(self, event: RichAgentStreamEvent[str]) -> RichAgentStreamEvent[str]:
        """Enrich ToolCallCompleteEvents with agent name and tool metadata."""
        from agentpool.agents.events import ToolCallCompleteEvent

        if not isinstance(event, ToolCallCompleteEvent):
            return event
        if not event.agent_name:
            event = replace(event, agent_name=self.agent_name)
        return event

    @property
    def model_name(self) -> str:
        """Get the model name of the response."""
        assert self._model_name
        return self._model_name

    @property
    def timestamp(self) -> datetime:
        """Get the timestamp of the response."""
        return self._timestamp
