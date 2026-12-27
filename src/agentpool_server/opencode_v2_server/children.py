"""Subagent runs as OpenCode child sessions, like OpenCode's own ``subagent`` tool.

Each subagent run (the ``task`` tool, Claude Code's ``Task``, a team member) becomes a child
session of the session it runs in (``parentID``), with its own transcript: the prompt as
its user message, then the run's steps, text and tool calls, streamed live as events of the
child. The delegating tool call links it (``metadata.sessionID``, ``metadata.status``), so
the clients open it from the call (TUI: click the subagent line).

A run's events arrive as ``SubAgentEvent`` (flat: the run's depth and the tool call that
started it in its immediate parent), the run's task as ``TaskStartedEvent`` /
``TaskFinishedEvent``. A child is created when its task starts (or with its first event,
for runs without a task), and its execution ends when the run completes, its task
finishes, the delegating call completes, or the parent's turn ends (interrupted when the
turn is cancelled). A background task's child goes on after the turn and ends with its
``TaskFinishedEvent``; what it does until then is shown as far as the agent streams it
(OpenCode's own subagents do).

A subagent of an agent that runs several sessions (native agents and most external ones)
runs in a pool child session; its child session has that session's ID
(``TaskStartedEvent.session_id``), so continuing the task (``session_id``) continues the
same child session, and its history is the pool session's. So it is with OpenCode's own
subagents, by the ID of their session on the agent's server. Other runs get a new ID.
"""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic_ai.messages import PartEndEvent, PartStartEvent, TextPart

from agentpool.agents.events import (
    RunErrorEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.log import get_logger
from agentpool.turns import TurnCancelled, TurnLimitReached
from agentpool_server.opencode_v2_server.events import new_message_id
from agentpool_server.opencode_v2_server.run_converter import RunEventConverter, structured_error
from opencode_v2_sdk.models import (
    SessionExecutionFailed,
    SessionExecutionFailedData,
    SessionExecutionInterrupted,
    SessionExecutionInterruptedData,
    SessionExecutionStarted,
    SessionExecutionStartedData,
    SessionExecutionSucceeded,
    SessionExecutionSucceededData,
    SessionIdle,
    SessionIdleData,
    SessionInboxDelivered,
    SessionInboxDeliveredData,
    SessionInboxEnqueued,
    SessionInboxEnqueuedData,
    SessionInboxItemUser,
    SessionInboxUserPayload,
    SessionStatusBusy,
    SessionStatusIdle,
    SessionStatusUpdated,
    SessionStatusUpdatedData,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from datetime import datetime

    from agentpool.agents.events import RichAgentStreamEvent, StreamWithCommandsEvent
    from agentpool_server.opencode_v2_server.catalog import Catalog
    from agentpool_server.opencode_v2_server.session import V2Session


logger = get_logger(__name__)

type Outcome = Literal["succeeded", "failed", "interrupted"]

_LINK_STATUS: dict[Outcome, str] = {
    "succeeded": "completed",
    "failed": "error",
    "interrupted": "cancelled",
}
_TASK_OUTCOME: dict[str, Outcome] = {
    "completed": "succeeded",
    "failed": "failed",
    "cancelled": "interrupted",
}


class ChildOpener(Protocol):
    """Opens the child session of a subagent run (``ServerState.open_child_session``)."""

    def __call__(
        self,
        parent: V2Session,
        *,
        session_id: str | None,
        title: str,
        agent: str | None,
        started_at: datetime | None = None,
    ) -> Awaitable[V2Session]: ...


@dataclass
class _Child:
    session: V2Session
    converter: RunEventConverter
    key: str
    """Run key: the delegating tool call's ID, or ``source:depth`` for runs without one."""
    owner: RunEventConverter | None
    """Converter holding the delegating tool call (of the parent session)."""
    tool_call_id: str | None
    depth: int
    """Nesting depth (1 = started in the root session)."""
    task_id: str | None = None
    background: bool = False
    active: bool = True
    joined: list[tuple[RunEventConverter, str]] = field(default_factory=list)
    """Later tool calls that gave it more to do while it ran (and their converters)."""


@dataclass
class SubagentSessions:
    """The child sessions of one session's subagent runs (also nested ones)."""

    root: V2Session
    catalog: Catalog
    open_child: ChildOpener | None
    """Without it, subagent activity is dropped (no child sessions)."""
    on_finished: Callable[[V2Session], Awaitable[None]] | None = None
    """Called when a child's execution ended (persists its summary)."""
    children: dict[str, _Child] = field(default_factory=dict)
    """Children by session ID."""
    _by_key: dict[tuple[str, str], str] = field(default_factory=dict)
    """Child session ID of the latest run of each (parent session, key).

    Tool call IDs are only unique per agent (a subagent may reuse its parent's)."""
    _opening: asyncio.Lock = field(default_factory=asyncio.Lock)
    """Held while a child is looked up or opened: its events can come through the turn's
    stream and as background events at once."""
    _tool_calls: dict[tuple[str, int], str] = field(default_factory=dict)
    """Child session of tool calls made inside children, by (tool call ID, child depth)."""

    def active_ids(self) -> list[str]:
        """Child sessions whose run is still working."""
        return [cid for cid, child in self.children.items() if child.active]

    def session_for_call(self, tool_call_id: str | None) -> str | None:
        """The child session a tool call started, if any."""
        return self._by_key.get((self.root.id, tool_call_id)) if tool_call_id else None

    async def observe(
        self, event: StreamWithCommandsEvent[Any], converter: RunEventConverter | None
    ) -> bool:
        """Route an event of the root session's turn (``converter``: its converter).

        Returns:
            True if the event was a subagent's own (it belongs to the child, not the turn).
        """
        match event:
            case SubAgentEvent() if self.open_child is None:
                return True
            case _ if self.open_child is None:
                return False
            case SubAgentEvent():
                await self._on_subagent_event(event, converter)
                return True
            case _:
                await self._on_task_event(event, converter)
                return False

    async def end_turn(self, *, cancelled: bool = False, error: str | None = None) -> None:
        """The root's turn ended: its foreground children end with it."""
        outcome: Outcome = "interrupted" if cancelled else "failed" if error else "succeeded"
        for child in list(self.children.values()):
            if child.active and not child.background:
                await self._end(child, outcome, error)

    async def _on_task_event(
        self,
        event: StreamWithCommandsEvent[Any] | RichAgentStreamEvent[Any],
        converter: RunEventConverter | None,
    ) -> None:
        """Task and tool call events: start, adopt and end children."""
        match event:
            case TaskStartedEvent(kind="agent", tool_call_id=str(call_id)):
                depth = self._depth(converter) + 1
                child = await self._child(
                    call_id, converter, call_id=call_id, depth=depth, start=event
                )
                child.task_id, child.background = event.task_id, event.background
            case TaskFinishedEvent(task_id=task_id, status=status, summary=summary):
                for child in [c for c in self.children.values() if c.task_id == task_id]:
                    if child.active and child.background and summary and status == "completed":
                        _answer(child.converter, summary)  # Its run was not streamed
                    outcome = _TASK_OUTCOME.get(status, "failed")
                    await self._end(child, outcome, summary if outcome == "failed" else None)
            case ToolCallCompleteEvent(tool_call_id=call_id, error=error):
                # The delegating call returned: a foreground run is over (some runs, such as
                # Claude Code's, report no end of their own)
                child_id = self._by_key.get((self._session(converter).id, call_id))
                child = self.children.get(child_id) if child_id else None
                if child is not None and child.active and not child.background:
                    await self._end(child, "failed" if error else "succeeded", error)
            case _:
                pass

    async def _on_subagent_event(
        self, event: SubAgentEvent, converter: RunEventConverter | None
    ) -> None:
        call_id = event.parent_tool_call_id
        key = call_id or f"{event.source_name}:{event.depth}"
        owner = self._owner(call_id, event.depth, converter)
        child = await self._child(
            key, owner, call_id=call_id, depth=event.depth, source=event.source_name
        )
        inner = event.event
        await self._on_task_event(inner, child.converter)  # Its own subagents' tasks
        match inner:
            case ToolCallStartEvent(tool_call_id=inner_call):
                self._tool_calls[inner_call, child.depth] = child.session.id
            case _:
                pass
        child.converter.handle(inner)
        match inner:
            case StreamCompleteEvent(turn=turn):
                match turn.outcome if turn is not None else None:
                    case TurnCancelled():
                        await self._end(child, "interrupted")
                    case TurnLimitReached(message=message):
                        await self._end(child, "failed", message)
                    case _:
                        await self._end(child, "succeeded")
            case RunErrorEvent(message=message):
                await self._end(child, "failed", message)
            case _:
                pass

    def _owner(
        self, call_id: str | None, depth: int, converter: RunEventConverter | None
    ) -> RunEventConverter | None:
        """Converter of the session that started a run of ``depth`` (a child's, or the root's)."""
        child_id = self._tool_calls.get((call_id, depth - 1)) if call_id and depth > 1 else None
        if child_id is not None and (child := self.children.get(child_id)) is not None:
            return child.converter
        return converter

    def _depth(self, converter: RunEventConverter | None) -> int:
        """Nesting depth of a converter's session (0 for the root)."""
        if converter is not None and (child := self.children.get(converter.session_id)):
            return child.depth
        return 0

    async def _child(
        self,
        key: str,
        owner: RunEventConverter | None,
        *,
        call_id: str | None,
        depth: int,
        start: TaskStartedEvent | None = None,
        source: str | None = None,
    ) -> _Child:
        """The active child of ``key``, opened (and its execution started) if there is none."""
        async with self._opening:
            return await self._find_or_open(
                key, owner, call_id=call_id, depth=depth, start=start, source=source
            )

    async def _find_or_open(
        self,
        key: str,
        owner: RunEventConverter | None,
        *,
        call_id: str | None,
        depth: int,
        start: TaskStartedEvent | None,
        source: str | None,
    ) -> _Child:
        parent = self._session(owner)
        if (child_id := self._by_key.get((parent.id, key))) is not None:
            child = self.children[child_id]
            if child.active:
                return child
        again = child_id is not None  # Goes on without a new prompt
        running = self.children.get(start.session_id) if start and start.session_id else None
        if running is not None and running.active and call_id is not None:
            self._by_key[parent.id, key] = running.session.id
            if owner is not None:
                running.joined.append((owner, call_id))
                owner.link_child(call_id, running.session.id, "running")
            return running
        args = owner.tool_args(call_id) if owner is not None and call_id else {}
        agent = (start.agent_type if start else None) or source
        title = (
            (start.description if start else None)
            or _text(args.get("description"))
            or agent
            or "Subagent"
        )
        assert self.open_child is not None
        session = await self.open_child(
            parent,
            session_id=start.session_id if start else None,
            title=title,
            agent=agent,
            started_at=start.started_at if start else None,
        )
        node = self.catalog.get_node(session.info.agent or "")
        model = session.info.model
        if model is None and node is not None:
            model = await self.catalog.current_model_ref(node)
        assert model is not None
        child = _Child(
            session=session,
            converter=RunEventConverter(
                session_id=session.id,
                agent_id=session.info.agent or agent or "",
                model_ref=model,
                emit=session.emit_sink,
            ),
            key=key,
            owner=owner,
            tool_call_id=call_id,
            depth=depth,
        )
        self.children[session.id] = child
        self._by_key[parent.id, key] = session.id
        _begin(session, _text(args.get("prompt")) if not again else None)
        if owner is not None and call_id is not None:
            owner.link_child(call_id, session.id, "running")
        return child

    def _session(self, converter: RunEventConverter | None) -> V2Session:
        """The session a converter belongs to (the root, or a child)."""
        if converter is not None and (child := self.children.get(converter.session_id)):
            return child.session
        return self.root

    async def _end(self, child: _Child, outcome: Outcome, error: str | None = None) -> None:
        if not child.active:
            return
        child.active = False
        session, converter = child.session, child.converter
        for nested in list(self.children.values()):  # Its own runs end with it
            if nested.active and not nested.background and nested.owner is converter:
                await self._end(nested, "interrupted" if outcome == "interrupted" else outcome)
        if outcome == "succeeded" and converter.errors:
            outcome, error = "failed", "; ".join(converter.errors)
        match outcome:
            case "interrupted":
                converter.interrupt()
                session.emit(
                    SessionExecutionInterrupted,
                    SessionExecutionInterruptedData(session_id=session.id, reason="user"),
                )
            case "failed":
                message = error or "The subagent run failed"
                converter.fail(message)
                session.emit(
                    SessionExecutionFailed,
                    SessionExecutionFailedData(
                        session_id=session.id, error=structured_error(message)
                    ),
                )
            case "succeeded":
                converter.finish()
                session.emit(
                    SessionExecutionSucceeded,
                    SessionExecutionSucceededData(session_id=session.id),
                )
        _status(session, busy=False)
        if child.owner is not None and child.tool_call_id is not None:
            child.owner.link_child(child.tool_call_id, session.id, _LINK_STATUS[outcome])
        for owner, call_id in child.joined:
            owner.link_child(call_id, session.id, _LINK_STATUS[outcome])
        if self.on_finished is not None:
            try:
                await self.on_finished(session)
            except Exception:
                logger.exception("Saving a child session failed", session_id=session.id)


def _begin(session: V2Session, prompt: str | None) -> None:
    """Start the child's execution, with the subagent's prompt as its user message."""
    inbox_id = new_message_id() if prompt else None
    if inbox_id is not None and prompt is not None:
        item = SessionInboxItemUser(payload=SessionInboxUserPayload(text=prompt), delivery="queue")
        session.emit(
            SessionInboxEnqueued,
            SessionInboxEnqueuedData(session_id=session.id, inbox_id=inbox_id, item=item),
        )
    session.emit(SessionExecutionStarted, SessionExecutionStartedData(session_id=session.id))
    _status(session, busy=True)
    if inbox_id is not None:
        session.emit(
            SessionInboxDelivered,
            SessionInboxDeliveredData(session_id=session.id, inbox_id=inbox_id),
        )


def _status(session: V2Session, *, busy: bool) -> None:
    status = SessionStatusBusy() if busy else SessionStatusIdle()
    session.emit(
        SessionStatusUpdated, SessionStatusUpdatedData(session_id=session.id, status=status)
    )
    if not busy:
        session.emit(SessionIdle, SessionIdleData(session_id=session.id))


def _answer(converter: RunEventConverter, text: str) -> None:
    """Show a background run's result as the child's answer."""
    converter.handle(PartStartEvent(index=0, part=TextPart(content=text)))
    converter.handle(PartEndEvent(index=0, part=TextPart(content=text)))


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None
