"""The consumer side of the AG-UI protocol: from the wire to events that can be trusted.

Every event of a run goes through the same stages, in the order the specification gives
(https://docs.ag-ui.com/spec/1.0/basic/processing):

1. retired 0.x shapes are translated (``THINKING_*``, ``binary`` content parts);
2. material this version doesn't know (a newer producer's) is dropped with a warning, while
   a malformed known value fails the run;
3. chunks are expanded into start/content/end events (``chunk_transformer``);
4. the sequence is verified: what continues was opened, what was opened is closed.

A violation is a :class:`ProtocolError`: the producer is at fault and its stream can't be
trusted. A ``RUN_ERROR`` is not one: the producer reports its own failure.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError
from pydantic_core import from_json

from agentpool.agents.agui_agent.chunk_transformer import ChunkTransformer
from agentpool.agents.agui_agent.errors import ProtocolError
from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ag_ui.core import Event

    type Location = tuple[int | str, ...]


logger = get_logger(__name__)

_THINKING_TYPES = {
    "THINKING_START": "REASONING_START",
    "THINKING_END": "REASONING_END",
    "THINKING_TEXT_MESSAGE_START": "REASONING_MESSAGE_START",
    "THINKING_TEXT_MESSAGE_CONTENT": "REASONING_MESSAGE_CONTENT",
    "THINKING_TEXT_MESSAGE_END": "REASONING_MESSAGE_END",
}
"""The thinking events of 0.x and what replaced them in 1.0."""


class EventDecoder:
    """Decodes events, translating retired shapes and dropping unknown material."""

    def __init__(self) -> None:
        from ag_ui.core import Event, EventType

        self._adapter = TypeAdapter[Event](Event)
        self._types = {event_type.value for event_type in EventType}
        self._span_id: str | None = None
        self._thought_id: str | None = None

    def decode(self, data: str) -> Event | None:
        """The event in ``data`` (JSON), or None if this version doesn't know it.

        Raises:
            ProtocolError: No event, or a known event with a malformed value
        """
        try:
            raw = from_json(data)
        except ValueError as e:
            msg = f"Not JSON: {data[:100]!r}"
            raise ProtocolError(msg) from e
        if not isinstance(raw, dict) or not isinstance(raw.get("type"), str):
            msg = f"Not an event: {data[:100]!r}"
            raise ProtocolError(msg)
        raw = self._translate_thinking(raw)
        event_type = raw["type"]
        if event_type not in self._types:
            logger.warning("Dropped an AG-UI event of an unknown type", event_type=event_type)
            return None
        return self._validate(raw)

    def _validate(self, raw: dict[str, Any]) -> Event | None:
        while True:
            try:
                return self._adapter.validate_python(raw)
            except ValidationError as e:
                errors = e.errors(include_url=False)
                unknown = next((loc for error in errors if (loc := _unknown_member(error))), None)
                if unknown is None:
                    detail = "; ".join(f"{_path(err['loc'])}: {err['msg']}" for err in errors[:3])
                    msg = f"Malformed {raw['type']}: {detail}"
                    raise ProtocolError(msg) from e
                if not _strip(raw, unknown):
                    logger.warning(
                        "Dropped an AG-UI event with an unknown value",
                        event_type=raw["type"],
                        path=_path(unknown),
                    )
                    return None

    def _translate_thinking(self, raw: dict[str, Any]) -> dict[str, Any]:
        """A 0.x thinking event as its reasoning event (those had no message ids)."""
        if (replacement := _THINKING_TYPES.get(raw["type"])) is None:
            return raw
        event = {key: value for key, value in raw.items() if key != "title"}
        match replacement:
            case "REASONING_START":
                self._span_id = str(uuid4())
            case "REASONING_MESSAGE_START":
                self._thought_id = str(uuid4())
                event["role"] = "reasoning"
            case _:
                pass
        is_span = replacement in ("REASONING_START", "REASONING_END")
        message_id = self._span_id if is_span else self._thought_id
        return {**event, "type": replacement, "messageId": message_id or str(uuid4())}


def _unknown_member(error: Any) -> Location | None:
    """Where ``error`` found a union member of a kind this version doesn't know, if it did."""
    loc: Location = error["loc"]
    match error["type"]:
        case "union_tag_invalid" if isinstance(error["ctx"].get("tag"), str):
            return loc
        case "literal_error" if loc[-1:] == ("subtype",) and isinstance(error["input"], str):
            return loc
        case _:
            return None


def _strip(raw: dict[str, Any], loc: Location) -> bool:
    """Remove the unknown value at ``loc`` from ``raw`` (False: the event goes as a whole).

    An element of a list and an optional field go alone; a required field (a media part's
    source, what an encrypted value belongs to) takes what contains it along.
    """
    containers: list[tuple[Any, int | str]] = []
    current: Any = raw
    for token in loc:
        # Locations also name the union members chosen on the way: those are no keys
        is_key = isinstance(current, dict) and token in current
        if is_key or (isinstance(current, list) and isinstance(token, int)):
            containers.append((current, token))
            current = current[token]
    while containers and containers[-1][1] in ("source", "subtype"):
        containers.pop()
    if not containers:
        return False
    container, key = containers[-1]
    is_binary = isinstance(current, dict) and current.get("type") == "binary"
    if is_binary and (part := _modern_part(current)) is not None:
        container[key] = part
        return True
    logger.warning(
        "Stripped a value of an unknown kind from an AG-UI event",
        event_type=raw["type"],
        path=_path(loc),
    )
    del container[key]
    return True


def _modern_part(part: dict[str, Any]) -> dict[str, Any] | None:
    """A 0.x ``binary`` content part as the media part its media type names."""
    mime_type = part.get("mimeType")
    if not isinstance(mime_type, str):
        return None
    source: dict[str, Any]
    match part:
        case {"url": str(url)} if url:
            source = {"type": "url", "value": url, "mimeType": mime_type}
        case {"data": str(data)} if data:
            source = {"type": "data", "value": data, "mimeType": mime_type}
        case {"id": str(file_id)} if file_id:
            source = {"type": "file", "value": file_id, "mimeType": mime_type}
        case _:
            return None
    kind = mime_type.partition("/")[0]
    media = kind if kind in ("image", "audio", "video") else "document"
    return {"type": media, "source": source}


def _path(loc: Location) -> str:
    return ".".join(str(token) for token in loc)


type _Kind = Literal["text message", "tool call", "reasoning message", "reasoning span", "step"]


@dataclass
class _Owner:
    """Who an open item belongs to: a subagent's run, or the agent itself (None)."""

    subagent_run_id: str | None


@dataclass
class EventVerifier:
    """Verifies the order of a stream's events.

    Raises a :class:`ProtocolError` for an event out of place: a producer has to open what
    it continues, close what it opened before the run finishes, and say whose it is
    consistently.
    """

    status: Literal["before", "active", "finished", "errored"] = "before"
    """Where the stream stands: no run yet, a run in progress, or the last one's end."""
    _open: dict[tuple[_Kind, str], _Owner] = field(default_factory=dict)
    _owners: dict[str, _Owner] = field(default_factory=dict)
    """Whose the messages of this run are, by id (tool calls belong to their message)."""
    _subagents: set[str] = field(default_factory=set)
    _ended_subagents: set[str] = field(default_factory=set)

    def verify(self, event: Event) -> None:  # noqa: PLR0915
        """Check that ``event`` may come now.

        Raises:
            ProtocolError: It may not
        """
        from ag_ui.core import (
            ReasoningEndEvent,
            ReasoningMessageContentEvent,
            ReasoningMessageEndEvent,
            ReasoningMessageStartEvent,
            ReasoningStartEvent,
            RunErrorEvent,
            RunFinishedEvent,
            RunStartedEvent,
            StepFinishedEvent,
            StepStartedEvent,
            SubagentErrorEvent,
            SubagentFinishedEvent,
            SubagentStartedEvent,
            TextMessageContentEvent,
            TextMessageEndEvent,
            TextMessageStartEvent,
            ToolCallArgsEvent,
            ToolCallEndEvent,
            ToolCallStartEvent,
        )

        self._check_place(event)
        match event:
            case RunStartedEvent():
                self.status = "active"
                self._open.clear()
                self._owners.clear()
                self._subagents.clear()
                self._ended_subagents.clear()
            case RunErrorEvent():
                self.status = "errored"
            case RunFinishedEvent():
                if self._open:
                    items = ", ".join(f"{kind} {name!r}" for kind, name in self._open)
                    msg = f"RUN_FINISHED with items still open: {items}"
                    raise ProtocolError(msg)
                if self._subagents:
                    names = ", ".join(sorted(self._subagents))
                    msg = f"RUN_FINISHED with subagents still active: {names}"
                    raise ProtocolError(msg)
                self.status = "finished"
            case TextMessageStartEvent(message_id=item, subagent_run_id=owner):
                self._start("text message", item, owner)
                self._claim(item, owner)
            case TextMessageContentEvent(message_id=item, subagent_run_id=owner):
                self._continue("text message", item, owner)
            case TextMessageEndEvent(message_id=item, subagent_run_id=owner):
                self._end("text message", item, owner)
            case ToolCallStartEvent(
                tool_call_id=item, parent_message_id=parent, subagent_run_id=owner
            ):
                message = self._owners.get(parent) if parent is not None else None
                if message is not None and owner is not None and message.subagent_run_id != owner:
                    msg = f"Tool call {item!r} is not its message's ({parent!r}) owner's"
                    raise ProtocolError(msg)
                self._start("tool call", item, message.subagent_run_id if message else owner)
            case ToolCallArgsEvent(tool_call_id=item, subagent_run_id=owner):
                self._continue("tool call", item, owner)
            case ToolCallEndEvent(tool_call_id=item, subagent_run_id=owner):
                self._end("tool call", item, owner)
            case ReasoningStartEvent(message_id=item, subagent_run_id=owner):
                self._start("reasoning span", item, owner)
            case ReasoningEndEvent(message_id=item, subagent_run_id=owner):
                self._end("reasoning span", item, owner)
            case ReasoningMessageStartEvent(message_id=item, subagent_run_id=owner):
                self._start("reasoning message", item, owner)
                self._claim(item, owner)
            case ReasoningMessageContentEvent(message_id=item, subagent_run_id=owner):
                self._continue("reasoning message", item, owner)
            case ReasoningMessageEndEvent(message_id=item, subagent_run_id=owner):
                self._end("reasoning message", item, owner)
            case StepStartedEvent(step_name=name, subagent_run_id=owner):
                self._start("step", f"{owner or ''}/{name}", owner)
            case StepFinishedEvent(step_name=name, subagent_run_id=owner):
                self._end("step", f"{owner or ''}/{name}", owner)
            case SubagentStartedEvent(subagent_run_id=run, parent_subagent_run_id=parent_run):
                if run in self._subagents or run in self._ended_subagents:
                    msg = f"Subagent {run!r} started twice in a run"
                    raise ProtocolError(msg)
                known = self._subagents | self._ended_subagents
                if parent_run is not None and parent_run not in known:
                    msg = f"Subagent {run!r} names a parent that didn't start: {parent_run!r}"
                    raise ProtocolError(msg)
                self._subagents.add(run)
            case (
                SubagentFinishedEvent(subagent_run_id=run) | SubagentErrorEvent(subagent_run_id=run)
            ):
                if run not in self._subagents:
                    msg = f"Subagent {run!r} ended but isn't active"
                    raise ProtocolError(msg)
                self._subagents.discard(run)
                self._ended_subagents.add(run)
            case _:
                pass

    def _check_place(self, event: Event) -> None:
        """Runs begin with ``RUN_STARTED``, and nothing but a new one follows their end."""
        from ag_ui.core import RunErrorEvent, RunStartedEvent

        match self.status, event:
            case "before", RunStartedEvent() | RunErrorEvent():
                pass
            case "before", _:
                msg = f"The first event must be RUN_STARTED, not {event.type.value}"
                raise ProtocolError(msg)
            case "active", RunStartedEvent():
                msg = "RUN_STARTED while a run is active"
                raise ProtocolError(msg)
            case "finished", RunStartedEvent() | RunErrorEvent():  # A late failure
                pass
            case "finished", _:
                msg = f"{event.type.value} after the run has finished (RUN_FINISHED)"
                raise ProtocolError(msg)
            case "errored", RunStartedEvent():
                pass
            case "errored", _:
                msg = f"{event.type.value} after the run has failed (RUN_ERROR)"
                raise ProtocolError(msg)
            case _:
                pass

    def _claim(self, message_id: str, owner: str | None) -> None:
        self._owners.setdefault(message_id, _Owner(owner))

    def _start(self, kind: _Kind, item: str, owner: str | None) -> None:
        if (kind, item) in self._open:
            msg = f"{kind.capitalize()} {item!r} is already open"
            raise ProtocolError(msg)
        self._open[kind, item] = _Owner(owner)

    def _continue(self, kind: _Kind, item: str, owner: str | None) -> None:
        if (opened := self._open.get((kind, item))) is None:
            msg = f"{kind.capitalize()} {item!r} was not started"
            raise ProtocolError(msg)
        if owner is not None and owner != opened.subagent_run_id:
            msg = f"{kind.capitalize()} {item!r} continues with another subagentRunId: {owner!r}"
            raise ProtocolError(msg)

    def _end(self, kind: _Kind, item: str, owner: str | None) -> None:
        self._continue(kind, item, owner)
        del self._open[kind, item]


class EventPipeline:
    """The stages an event stream goes through (see the module's docstring)."""

    def __init__(self) -> None:
        self._decoder = EventDecoder()
        self._chunks = ChunkTransformer()
        self.verifier = EventVerifier()

    def feed(self, data: str) -> Sequence[Event]:
        """The events ``data`` (an event as JSON) stands for.

        Raises:
            ProtocolError: The producer violated the protocol
        """
        if (event := self._decoder.decode(data)) is None:
            return []
        self._check_version(event)
        events = self._chunks.transform(event)
        for expanded in events:
            self.verifier.verify(expanded)
        return events

    def _check_version(self, event: Event) -> None:
        from ag_ui.core import PROTOCOL_VERSION, RunStartedEvent

        if not isinstance(event, RunStartedEvent) or (theirs := event.protocol_version) is None:
            return
        if _version(theirs) is None or _version(theirs) > _version(PROTOCOL_VERSION):  # type: ignore[operator]  # ty:ignore[unsupported-operator]
            logger.warning(
                "The AG-UI agent speaks a version this client doesn't know",
                theirs=theirs,
                ours=PROTOCOL_VERSION,
            )


def _version(version: str) -> tuple[int, int] | None:
    """A protocol version (``MAJOR.MINOR``), to compare; None if it isn't one."""
    major, _, minor = version.partition(".")
    if not all(part.isascii() and part.isdigit() for part in (major, minor)):
        return None
    return int(major), int(minor)
