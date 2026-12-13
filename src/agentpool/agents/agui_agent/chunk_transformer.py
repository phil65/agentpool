"""Expands AG-UI chunk events into start/content/end events.

``TEXT_MESSAGE_CHUNK``, ``TOOL_CALL_CHUNK`` and ``REASONING_MESSAGE_CHUNK`` are a compact
spelling: the first chunk of an item opens it, later ones may leave its id out, and no event
closes it (https://docs.ag-ui.com/spec/1.0/basic/patterns/streaming#the-chunked-form).

A chunk without an id continues "the same item as before", so there is one open item per
lane: the agent's own, and one for each subagent (parallel subagents stream at once).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from agentpool.agents.agui_agent.errors import ProtocolError


if TYPE_CHECKING:
    from ag_ui.core import (
        Event,
        ReasoningMessageChunkEvent,
        TextMessageChunkEvent,
        ToolCallChunkEvent,
    )

    type ChunkEvent = TextMessageChunkEvent | ToolCallChunkEvent | ReasoningMessageChunkEvent

type ItemKind = Literal["text", "tool", "reasoning"]


@dataclass(frozen=True)
class _OpenItem:
    """The item a lane assembles from chunks, with the fields its first chunk set."""

    kind: ItemKind
    item_id: str
    fields: dict[str, str | None]
    """What the opener established, by field name: later chunks may only repeat it."""


class ChunkTransformer:
    """Expands a stream's chunks into start/content/end events."""

    def __init__(self) -> None:
        self._lanes: dict[str | None, _OpenItem] = {}
        """The open item of each lane, by the subagent it belongs to (None: the agent)."""

    def transform(self, event: Event) -> list[Event]:
        """``event``, expanded if it is a chunk, after the ends of the items it closes.

        Raises:
            ProtocolError: A chunk that can't be expanded (no id to open an item with, or
                contradicting the item it continues)
        """
        from ag_ui.core import (
            ActivityDeltaEvent,
            ActivitySnapshotEvent,
            MessagesSnapshotEvent,
            RawEvent,
            ReasoningEncryptedValueEvent,
            ReasoningMessageChunkEvent,
            RunErrorEvent,
            RunFinishedEvent,
            RunStartedEvent,
            SubagentStartedEvent,
            TextMessageChunkEvent,
            ToolCallChunkEvent,
        )

        match event:
            case TextMessageChunkEvent(message_id=item_id, role=role, name=name):
                return self._expand(event, "text", item_id, {"role": role, "name": name})
            case ReasoningMessageChunkEvent(message_id=item_id):
                return self._expand(event, "reasoning", item_id, {})
            case ToolCallChunkEvent(
                tool_call_id=item_id, tool_call_name=name, parent_message_id=parent
            ):
                fields = {"tool_call_name": name, "parent_message_id": parent}
                return self._expand(event, "tool", item_id, fields)
            case (
                RawEvent()
                | ActivitySnapshotEvent()
                | ActivityDeltaEvent()
                | ReasoningEncryptedValueEvent()
                | SubagentStartedEvent()
            ):
                return [event]  # These stand aside: an open item goes on after them
            case RunStartedEvent() | RunFinishedEvent() | RunErrorEvent() | MessagesSnapshotEvent():
                closed = [end for lane in list(self._lanes) for end in self._close(lane)]
                return [*closed, event]
            case _:
                return [*self._close(event.subagent_run_id), event]

    def _expand(
        self,
        chunk: ChunkEvent,
        kind: ItemKind,
        item_id: str | None,
        fields: dict[str, str | None],
    ) -> list[Event]:
        lane = self._lane(chunk, kind, item_id)
        current = self._lanes.get(lane)
        result: list[Event] = []
        if current is None or current.kind != kind or (item_id and item_id != current.item_id):
            result += self._close(lane)
            current = _open(kind, item_id, fields)
            self._lanes[lane] = current
            result.append(_start_event(current, lane, chunk))
        else:
            for name, value in fields.items():
                if value is not None and value != current.fields[name]:
                    msg = (
                        f"A chunk of {current.item_id!r} contradicts its first one: "
                        f"{name} {value!r} instead of {current.fields[name]!r}"
                    )
                    raise ProtocolError(msg)
        if chunk.delta or (chunk.metadata is not None and not result):
            result.append(_content_event(current, lane, chunk))
        return result

    def _lane(self, chunk: ChunkEvent, kind: ItemKind, item_id: str | None) -> str | None:
        """The lane of a chunk: its subagent's, else that of the item it continues."""
        if chunk.subagent_run_id is not None:
            return chunk.subagent_run_id
        of_kind = [lane for lane, item in self._lanes.items() if item.kind == kind]
        if item_id is not None:
            return next((lane for lane in of_kind if self._lanes[lane].item_id == item_id), None)
        if None in of_kind or not of_kind:
            return None
        if len(of_kind) > 1:
            msg = f"{chunk.type.value} without an id or subagentRunId continues several items"
            raise ProtocolError(msg)
        return of_kind[0]

    def _close(self, lane: str | None) -> list[Event]:
        """The end of the lane's open item, if it has one."""
        from ag_ui.core import ReasoningMessageEndEvent, TextMessageEndEvent, ToolCallEndEvent

        match self._lanes.pop(lane, None):
            case None:
                return []
            case _OpenItem(kind="text", item_id=item_id):
                return [TextMessageEndEvent(message_id=item_id, subagent_run_id=lane)]
            case _OpenItem(kind="tool", item_id=item_id):
                return [ToolCallEndEvent(tool_call_id=item_id, subagent_run_id=lane)]
            case _OpenItem(item_id=item_id):
                return [ReasoningMessageEndEvent(message_id=item_id, subagent_run_id=lane)]


def _open(kind: ItemKind, item_id: str | None, fields: dict[str, str | None]) -> _OpenItem:
    if not item_id:
        field = "toolCallId" if kind == "tool" else "messageId"
        msg = f"The first chunk of an item has no {field}"
        raise ProtocolError(msg)
    if kind == "tool" and not fields["tool_call_name"]:
        msg = f"The first chunk of tool call {item_id!r} has no toolCallName"
        raise ProtocolError(msg)
    if kind == "text":
        fields = {**fields, "role": fields["role"] or "assistant"}
    return _OpenItem(kind, item_id, fields)


def _start_event(item: _OpenItem, lane: str | None, chunk: ChunkEvent) -> Event:
    from ag_ui.core import (
        ReasoningMessageStartEvent,
        TextMessageChunkEvent,
        TextMessageStartEvent,
        ToolCallChunkEvent,
        ToolCallStartEvent,
    )

    match chunk:
        case TextMessageChunkEvent():
            return TextMessageStartEvent(
                message_id=item.item_id,
                role=chunk.role or "assistant",
                name=chunk.name,
                subagent_run_id=lane,
                metadata=chunk.metadata,
            )
        case ToolCallChunkEvent():
            assert chunk.tool_call_name is not None  # Checked when the item was opened
            return ToolCallStartEvent(
                tool_call_id=item.item_id,
                tool_call_name=chunk.tool_call_name,
                parent_message_id=chunk.parent_message_id,
                subagent_run_id=lane,
                metadata=chunk.metadata,
            )
        case _:
            return ReasoningMessageStartEvent(
                message_id=item.item_id,
                role="reasoning",
                subagent_run_id=lane,
                metadata=chunk.metadata,
            )


def _content_event(item: _OpenItem, lane: str | None, chunk: ChunkEvent) -> Event:
    from ag_ui.core import (
        ReasoningMessageContentEvent,
        TextMessageContentEvent,
        ToolCallArgsEvent,
    )

    delta = chunk.delta or ""
    match item.kind:
        case "text":
            return TextMessageContentEvent(
                message_id=item.item_id,
                delta=delta,
                subagent_run_id=lane,
                metadata=chunk.metadata,
                raw_event=chunk.raw_event,
            )
        case "tool":
            return ToolCallArgsEvent(
                tool_call_id=item.item_id,
                delta=delta,
                subagent_run_id=lane,
                metadata=chunk.metadata,
                raw_event=chunk.raw_event,
            )
        case "reasoning":
            return ReasoningMessageContentEvent(
                message_id=item.item_id,
                delta=delta,
                subagent_run_id=lane,
                metadata=chunk.metadata,
                raw_event=chunk.raw_event,
            )
