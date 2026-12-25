"""What was said in a conversation, as text: the prompts and the answers."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic_ai import (
    BinaryContent,
    CachePoint,
    FileUrl,
    ModelRequest,
    TextContent,
    UploadedFile,
    UserPromptPart,
)


if TYPE_CHECKING:
    from collections.abc import Iterable

    from agentpool.common_types import MessageRole
    from agentpool.messaging import ChatMessage


@dataclass(frozen=True)
class Spoken:
    """A prompt or an answer."""

    role: MessageRole
    text: str
    message: ChatMessage[Any]
    """The message it is from: for a stored prompt, the answer it is stored with."""
    request: ModelRequest | None = None
    """The request a stored prompt is from."""


def content_text(content: Any) -> str:  # noqa: PLR0911
    """The content of a message or prompt as text, with a placeholder for media."""
    match content:
        case str():
            return content
        case list() | tuple():
            return "\n".join(text for item in content if (text := content_text(item)))
        case TextContent(content=text):
            return text
        case BinaryContent(media_type=media_type):
            return f"[{media_type}]"
        case FileUrl(url=url) if url.startswith("data:"):
            return f"[{url.removeprefix('data:').partition(';')[0].partition(',')[0]}]"
        case FileUrl(url=url):
            return url
        case UploadedFile(file_id=file_id):
            return f"[{file_id}]"
        case CachePoint():
            return ""
        case _:
            return str(content)


def spoken(messages: Iterable[ChatMessage[Any]]) -> list[Spoken]:
    """The prompts and answers of ``messages``, in their order.

    A turn is stored as one message, the answer: its prompt is in the ``messages`` of that.
    """
    said: list[Spoken] = []
    previous: str | None = None  # The ID of a prompt with a message of its own
    for message in messages:
        apart = previous is not None and previous == message.parent_id
        if message.role == "assistant" and message.messages and not apart:
            first = message.messages[0]
            if isinstance(first, ModelRequest):
                prompts = [p.content for p in first.parts if isinstance(p, UserPromptPart)]
                if prompts:
                    said.append(Spoken("user", content_text(prompts), message, first))
        said.append(Spoken(message.role, content_text(message.content), message))
        previous = message.message_id if message.role == "user" else None
    return said


def with_prompts(messages: Iterable[ChatMessage[Any]]) -> list[ChatMessage[Any]]:
    """``messages`` with a message of its own for each stored prompt (see ``spoken``)."""
    from agentpool.messaging import ChatMessage

    return [
        ChatMessage(
            content=said.text,
            role="user",
            session_id=said.message.session_id,
            message_id=said.message.parent_id or f"{said.message.message_id}-prompt",
            timestamp=said.request.timestamp or said.message.timestamp,
            messages=[said.request],
        )
        if said.request is not None
        else said.message
        for said in spoken(messages)
    ]


def mentions(message: ChatMessage[Any], text: str) -> bool:
    """Whether ``text`` is in a message or in the prompt stored with it, in any case."""
    text = text.casefold()
    return any(text in said.text.casefold() for said in spoken([message]))
