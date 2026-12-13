"""One run of an AG-UI agent: the event stream answering a request."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx2

from agentpool.agents.agui_agent.errors import ProtocolError
from agentpool.agents.agui_agent.helpers import sse_data
from agentpool.agents.agui_agent.protocol import EventPipeline
from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from ag_ui.core import (
        Event,
        Interrupt,
        RunFinishedEvent,
        RunFinishedOutcome,
        TokenUsage,
        ToolCall,
    )

    from agentpool.agents.agui_agent.thread import Thread


logger = get_logger(__name__)


@dataclass(frozen=True)
class RunFailure:
    """Why a run failed: the agent said so, or its stream broke."""

    message: str
    code: str | None = None


@dataclass
class RemoteRun:
    """Reads a run's events, keeping the thread up to date; then says how it ended."""

    thread: Thread
    failure: RunFailure | None = None
    """Set when the run failed. Nothing it asked for may be acted on then."""
    finished: RunFinishedEvent | None = None
    """The run's end, if it ended properly."""
    usage: list[TokenUsage] = field(default_factory=list)
    _calls: list[str] = field(default_factory=list)
    """Ids of the tool calls the run made."""

    async def events(self, response: httpx2.Response) -> AsyncIterator[Event]:
        """The run's events, verified and applied to the thread.

        Ends without raising when the run fails: what came before stays delivered, and
        ``failure`` says what happened.
        """
        from ag_ui.core import (
            RunErrorEvent,
            RunFinishedEvent,
            RunStartedEvent,
            ToolCallStartEvent,
        )

        pipeline = EventPipeline()
        try:
            async for data in sse_data(response):
                for event in pipeline.feed(data):
                    match event:
                        case RunStartedEvent():  # Earlier runs on the stream were a replay
                            self.failure = self.finished = None
                            self._calls.clear()
                        case RunFinishedEvent(usage=usage):
                            self.finished = event
                            self.usage.extend(usage or [])
                        case RunErrorEvent(message=message, code=code, usage=usage):
                            self.failure = RunFailure(message, code)
                            self.usage.extend(usage or [])
                        case ToolCallStartEvent(tool_call_id=call_id):
                            self._calls.append(call_id)
                        case _:
                            pass
                    self.thread.apply(event)
                    yield event
        except ProtocolError as e:
            logger.warning("The AG-UI agent violated the protocol", error=str(e))
            self.failure = RunFailure(str(e), "protocol_error")
        except httpx2.TransportError as e:
            if self.finished is None:
                detail = str(e) or type(e).__name__
                self.failure = RunFailure(f"The connection broke: {detail}", "connection_lost")
        else:
            if self.finished is None and self.failure is None:
                message = "The stream ended before the run did"
                self.failure = RunFailure(message, "truncated")

    @property
    def outcome(self) -> RunFinishedOutcome | None:
        """How the run ended, as the agent put it (None: successfully)."""
        return self.finished.outcome if self.finished is not None else None

    @property
    def interrupts(self) -> list[Interrupt]:
        """What the run stopped to ask for."""
        from ag_ui.core import RunFinishedInterruptOutcome

        match self.outcome:
            case RunFinishedInterruptOutcome(interrupts=interrupts):
                return interrupts
            case _:
                return []

    @property
    def cancelled(self) -> bool:
        """Whether the agent's side stopped the run before it was done."""
        return self.outcome is not None and self.outcome.type == "cancelled"

    @property
    def named_calls(self) -> list[str]:
        """Ids of the calls the agent says are ours to answer (none: it didn't say)."""
        from ag_ui.core import RunFinishedSuccessOutcome

        match self.outcome:
            case RunFinishedSuccessOutcome(pending_tool_call_ids=[_, *_] as call_ids):
                return call_ids
            case _:
                return []

    def pending_calls(self) -> list[ToolCall]:
        """The run's tool calls that are left to us, in the order they were made.

        The ones the agent names, if it does: else all without a result, as the protocol
        has it (https://docs.ag-ui.com/spec/1.0/events/tool-calls#frontend-tools).
        """
        ours = set(self._calls)
        if named := self.named_calls:
            ours &= set(named)
        return [call for call in self.thread.unanswered_calls() if call.id in ours]
