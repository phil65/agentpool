"""Shared by the storage providers."""

from typing import TYPE_CHECKING, Any

from pydantic_ai import ModelRequest, ToolCallPart, ToolReturnPart


if TYPE_CHECKING:
    from agentpool.messaging import ChatMessage


def newest_messages[T: ChatMessage[Any]](messages: list[T], limit: int | None) -> list[T]:
    """The last ``limit`` of ``messages`` (all without a limit), given oldest first.

    For storages with a message per step: the start of the result is left out where it has
    the result of a tool call that was cut off (model APIs refuse such a conversation).
    """
    if not limit or len(messages) <= limit:
        return messages
    kept = messages[-limit:]
    start = 0
    while start < len(kept):
        called: set[str] = set()
        cut_off: int | None = None
        for index in range(start, len(kept)):
            for message in kept[index].messages:
                if isinstance(message, ModelRequest):
                    returned = {
                        p.tool_call_id for p in message.parts if isinstance(p, ToolReturnPart)
                    }
                    if not returned <= called:
                        cut_off = index
                else:
                    called |= {p.tool_call_id for p in message.parts if isinstance(p, ToolCallPart)}
        if cut_off is None:
            break
        start = cut_off + 1
    return kept[start:]
