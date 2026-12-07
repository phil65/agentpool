"""Stream adapter for converting ACP v2 session updates to agentpool events.

The ACP agent communicates via a subprocess or remote transport running ACP v2
(or ACP v1 through ``wrap_v1_compat``). Session updates — including ``state_update: idle``
— are pushed into an ACPSessionState FIFO queue, and this adapter drains that queue
until the turn's ``turn_done`` future resolves.
"""

import contextlib
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from aclientp.schema.v2 import IdleStateSessionUpdate, UserMessage

from agentpool.agents.acp_agent.acp_converters import ACPStreamConverter
from agentpool.agents.acp_agent.session_state import SteerInsertedMarker
from agentpool.utils.streams.streamed_response import StreamedResponse
from agentpool.utils.time_utils import get_now


if TYPE_CHECKING:
    import asyncio
    from collections.abc import AsyncIterator, Awaitable, Callable
    from datetime import datetime

    from agentpool.agents.acp_agent.session_state import ACPSessionState, TimeoutableEvent
    from agentpool.agents.events import RichAgentStreamEvent

    type OnIdleCallback = Callable[
        [IdleStateSessionUpdate, int],
        Awaitable[tuple[bool, list[RichAgentStreamEvent[str]]]],
    ]
    """Called when ``state_update: idle`` is popped from the FIFO queue.

    Returns ``(should_continue, extra_events)``. When ``should_continue`` is True
    (e.g. a pending steer lost the ``$/cancel_request`` race and started Turn 2 on
    the remote), the adapter emits ``extra_events``, advances its idle epoch, and
    keeps streaming until the next ``idle``.
    """


@dataclass(kw_only=True)
class AcpAgentStreamedResponse(StreamedResponse):
    """Streamed ACP v2 response that drains the session's FIFO update queue."""

    state: ACPSessionState
    update_event: TimeoutableEvent
    turn_done: asyncio.Future[IdleStateSessionUpdate]
    agent_name: str
    session_id: str
    on_idle: OnIdleCallback | None = None
    _timestamp: datetime = field(default_factory=get_now)
    _model_name: str | None = None

    async def _get_event_iterator(self) -> AsyncIterator[RichAgentStreamEvent[str]]:
        """Drain raw updates from ACP state in FIFO wire order until the turn ends."""
        converter = ACPStreamConverter(session_id=self.session_id)
        current_epoch = 0
        while not self.turn_done.done():
            self.update_event.clear()
            while (item := self.state.pop_update()) is not None:
                if isinstance(item, SteerInsertedMarker):
                    if (ev := self.state.emit_steer_inserted(item.steer)) is not None:
                        yield ev
                    continue
                if isinstance(item, IdleStateSessionUpdate):
                    for ev in self.state.flush_answered_steers(max_epoch=current_epoch):
                        yield ev
                    if self.on_idle is None:
                        if not self.turn_done.done():
                            self.turn_done.set_result(item)
                        return
                    should_continue, extra_events = await self.on_idle(item, current_epoch)
                    for ev in extra_events:
                        yield ev
                    if should_continue:
                        current_epoch += 1
                        continue
                    if not self.turn_done.done():
                        self.turn_done.set_result(item)
                    return
                if isinstance(item, UserMessage):
                    if (ev := self.state.consume_steer_for_user_message(item.message_id)) is None:
                        await self.state.wait_for_steer_answer(item.message_id)
                        ev = self.state.consume_steer_for_user_message(item.message_id)
                    if ev is not None:
                        yield ev
                    continue
                for native_event in converter.convert(item):
                    yield self._enrich(native_event)
            if self.turn_done.done():
                break
            if self.state.has_pending_updates():
                continue
            with contextlib.suppress(TimeoutError):
                await self.update_event.wait_with_timeout(0.05)
        # Drain any remaining updates if turn_done was resolved externally (e.g. unit test / cancel)
        while (item := self.state.pop_update()) is not None:
            if isinstance(item, SteerInsertedMarker):
                if (ev := self.state.emit_steer_inserted(item.steer)) is not None:
                    yield ev
                continue
            if isinstance(item, IdleStateSessionUpdate):
                continue
            if isinstance(item, UserMessage):
                if (ev := self.state.consume_steer_for_user_message(item.message_id)) is not None:
                    yield ev
                continue
            for native_event in converter.convert(item):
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
