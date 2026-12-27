"""OpenCode's own subagents: sessions of their own, shown within the one that started them.

OpenCode's ``subagent`` tool starts a child session and returns at once: the child works on
in the background, also after the turn that started it, and may go on by itself later (when
a job of its own finishes). The tool's progress names the child before it starts to work.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai import TextPart, TextPartDelta

from agentpool.agents.events import (
    PartDeltaEvent,
    PartStartEvent,
    RunErrorEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    SyntheticMessageEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
    UserMessageEvent,
)
from agentpool.agents.opencode_v2_agent.inbox import V2Inbox
from agentpool.messaging import ChatMessage
from agentpool.messaging.messages import TokenCost
from opencode_v2_sdk.models import (
    SessionExecutionStarted,
    SessionToolProgress,
    SessionToolSuccess,
)


if TYPE_CHECKING:
    from collections.abc import Iterator

    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.events.events import TaskOutcome
    from agentpool.agents.opencode_v2_agent.events import V2EventTracker


_SUBAGENT_TOOL = "subagent"
_OUTCOMES: dict[str, TaskOutcome] = {
    "completed": "completed",
    "error": "failed",
    "cancelled": "cancelled",
}
"""Task outcomes by the state OpenCode reports a subagent's result with."""


@dataclass(kw_only=True)
class V2Subagent:
    """A child session one of OpenCode's subagents works in."""

    session_id: str
    call_id: str
    """The tool call that started its work (the last one that did)."""
    name: str
    description: str
    prompt: str | None
    """What the call asks it, until that is delivered."""
    tracker: V2EventTracker
    """Of its current run, or the last one (``done``)."""
    parent: V2Subagent | None
    """The subagent that started it (None: the session itself did)."""
    text: list[str] = field(default_factory=list)
    """What its current run wrote."""
    error: str | None = None
    """Why its current run failed."""

    @property
    def depth(self) -> int:
        return 1 if self.parent is None else self.parent.depth + 1

    def wrap(self, event: RichAgentStreamEvent[Any]) -> SubAgentEvent:
        """``event`` as one of this subagent, for the turn it belongs to."""
        return SubAgentEvent(
            source_name=self.name,
            source_type="agent",
            event=event,
            depth=self.depth,
            parent_tool_call_id=self.call_id,
        )

    def started(self) -> RichAgentStreamEvent[Any]:
        """The start of a run, as an event of whoever started it."""
        event = TaskStartedEvent(
            task_id=self.session_id,
            kind="agent",
            description=self.description,
            tool_call_id=self.call_id,
            background=True,
            agent_type=self.name,
            parent_task_id=self.parent.session_id if self.parent is not None else None,
            depth=self.depth,
            session_id=self.session_id,
        )
        return self.parent.wrap(event) if self.parent is not None else event


@dataclass(kw_only=True)
class V2Subagents:
    """The subagents of one OpenCode session, also those its subagents started."""

    children: dict[str, V2Subagent] = field(default_factory=dict)
    """By their session's ID."""
    inboxes: defaultdict[str, V2Inbox] = field(default_factory=lambda: defaultdict(V2Inbox))
    """Of their sessions, which can get messages before we know who works there."""

    def owns(self, event: Any) -> bool:
        """Whether ``event`` is one of a subagent's session."""
        return _session_of(event) in self.children

    def handle(
        self, event: Any, tracker: V2EventTracker | None
    ) -> Iterator[RichAgentStreamEvent[Any]]:
        """Convert an event of the server.

        Args:
            event: The event, of any session
            tracker: Converts those of the session's own turn (None: none runs)
        """
        if (child := self.children.get(_session_of(event) or "")) is not None:
            yield from self._handle_child(child, event)
            return
        if tracker is None:
            return
        yield from self._launch(event, tracker, None)
        for converted in tracker.handle(event):
            yield converted
            match converted:
                case SyntheticMessageEvent(
                    metadata={"source": "subagent", "childID": str(child_id), "state": str(state)}
                ) if (child := self.children.get(child_id)) and not child.tracker.done:
                    # It ended while we were not listening
                    child.tracker.done = True
                    yield from self._end(child, _OUTCOMES.get(state, "failed"))

    def _launch(
        self, event: Any, tracker: V2EventTracker, parent: V2Subagent | None
    ) -> Iterator[RichAgentStreamEvent[Any]]:
        """Start the subagent a call of ``tracker``'s session gives work to."""
        match event:
            case SessionToolProgress(data=data) | SessionToolSuccess(data=data):
                call = tracker.tool_call(data.id)
            case _:
                return
        if data.session_id != tracker.session_id:  # Call IDs are only unique per session
            return
        if call is None or call.name != _SUBAGENT_TOOL:
            return
        match data.metadata:
            case {"sessionID": str(session_id)}:
                pass
            case _:
                return
        prompt = call.tool_input.get("prompt")
        if (known := self.children.get(session_id)) is not None:
            if known.call_id == data.id:
                return
            if not known.tracker.done:  # Joins what it is doing already
                known.call_id = data.id
                yield known.started()
                return
        child = V2Subagent(
            session_id=session_id,
            call_id=data.id,
            name=str(call.tool_input.get("agent") or _SUBAGENT_TOOL),
            description=str(call.tool_input.get("description") or _SUBAGENT_TOOL),
            prompt=prompt if isinstance(prompt, str) and prompt else None,
            tracker=tracker.for_session(session_id, self.inboxes[session_id]),
            parent=parent,
        )
        self.children[session_id] = child
        yield child.started()

    def _handle_child(self, child: V2Subagent, event: Any) -> Iterator[RichAgentStreamEvent[Any]]:
        if child.tracker.done:
            if not isinstance(event, SessionExecutionStarted):
                return
            if child.parent is not None and child.parent.tracker.done:
                return  # Nothing shows a run in a session that is idle itself
            # It goes on by itself, e.g. as a job of its own finished
            child.tracker = child.tracker.for_session(child.session_id, child.tracker.inbox)
            child.text.clear()
            child.error = None
            yield child.started()
        yield from self._launch(event, child.tracker, child)
        for converted in child.tracker.handle(event):
            match converted:
                case UserMessageEvent(text=text) if child.prompt and text.endswith(child.prompt):
                    child.prompt = None  # Shown as the prompt of the call
                    continue
                case (
                    PartStartEvent(part=TextPart(content=text))
                    | PartDeltaEvent(delta=TextPartDelta(content_delta=text))
                ):
                    child.text.append(text)
                case RunErrorEvent(message=message):
                    child.error = message
                case _:
                    pass
            yield child.wrap(converted)
        if child.tracker.done:
            tracker = child.tracker
            failed, interrupted = tracker.failed, tracker.interrupted
            outcome: TaskOutcome = (
                "failed" if failed else "cancelled" if interrupted else "completed"
            )
            yield from self._end(child, outcome)

    def _end(self, child: V2Subagent, outcome: TaskOutcome) -> Iterator[RichAgentStreamEvent[Any]]:
        tracker = child.tracker
        for event in tracker.flush_open_tools():
            yield child.wrap(event)
        text = "".join(child.text)
        if outcome == "completed":
            message = ChatMessage[str](
                content=text,
                role="assistant",
                name=child.name,
                message_id=tracker.message_id,
                session_id=child.session_id,
                usage=tracker.total_usage,
                cost_info=TokenCost(total_cost=tracker.total_cost) if tracker.total_cost else None,
                model_name=tracker.last_model_name,
                finish_reason=tracker.finish_reason,
            )
            yield child.wrap(StreamCompleteEvent(message=message))
        child.text.clear()
        tracker.forget_tools()
        # Not wrapped: who started it may be idle by now
        yield TaskFinishedEvent(
            task_id=child.session_id, status=outcome, summary=child.error or text or None
        )


def _session_of(event: Any) -> str | None:
    """The session an event of the server is about."""
    match event:
        case object(data=object(session_id=str(session_id))):
            return session_id
        case _:
            return None
