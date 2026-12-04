"""``POST /v1/responses/compact``: a conversation, compacted into a window to continue from."""

from typing import TYPE_CHECKING

from pydantic_ai import ModelRequest, ModelResponse, TextPart, UserPromptPart

from agentpool.messaging.compaction import (
    CompactionPipeline,
    FilterThinking,
    Summarize,
    TruncateToolOutputs,
)
from agentpool.utils.identifiers import generate_session_id
from agentpool_server.openai_api_server.conversations import ContextMessage, context_messages


if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai import ModelMessage


KEEP_RECENT = 4
"""Messages a compaction keeps as they are; the ones before are summarized."""


def compaction_pipeline(model: str) -> CompactionPipeline:
    """What compacting does: drop thinking, shorten tool outputs, summarize older messages."""
    return CompactionPipeline(
        steps=[
            FilterThinking(),
            TruncateToolOutputs(max_length=1000),
            Summarize(model=model, threshold=KEEP_RECENT, keep_recent=KEEP_RECENT),
        ]
    )


def _context(message: ModelMessage) -> ContextMessage | None:
    match message:
        case ModelRequest(parts=parts):
            texts = [
                part.content
                for part in parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            ]
            return ContextMessage(role="user", text="\n".join(texts)) if texts else None
        case ModelResponse(parts=parts):
            texts = [part.content for part in parts if isinstance(part, TextPart)]
            return ContextMessage(role="assistant", text="\n".join(texts)) if texts else None


async def compact_context(context: Sequence[ContextMessage], model: str) -> list[ContextMessage]:
    """``context``, compacted with ``model`` summarizing what is older than the last few."""
    messages = context_messages(context, generate_session_id())
    model_messages = [m for message in messages for m in message.to_pydantic_ai()]
    compacted = await compaction_pipeline(model).apply(model_messages)
    return [c for message in compacted if (c := _context(message)) is not None]
