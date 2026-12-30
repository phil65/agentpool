"""A client's message as the prompt of an agent."""

import base64
import binascii
import mimetypes
from typing import TYPE_CHECKING

from pydantic_ai import BinaryContent

from agentpool_server.ahp_server.models import (
    MessageEmbeddedResourceAttachment,
    MessageResourceAttachment,
    SimpleMessageAttachment,
)
from agentpool_server.ahp_server.wire import InvalidParamsError


if TYPE_CHECKING:
    from pydantic_ai import UserContent

    from agentpool_server.ahp_server.content import Resources
    from agentpool_server.ahp_server.models import Message, TextSelection


MAX_TEXT = 200_000
"""Characters of an attached text file that go into the prompt."""


def unsupported_attachment(message: Message) -> str | None:
    """Why a message can't be taken: an attachment the server has no use for (None: it can)."""
    for attachment in message.attachments or []:
        match attachment:
            case (
                SimpleMessageAttachment()
                | MessageEmbeddedResourceAttachment()
                | MessageResourceAttachment()
            ):
                pass
            case _:
                return f"Attachments of type {attachment.type!r} are not supported"
    return None


def _selected(text: str, selection: TextSelection | None) -> str:
    """The selected part of a text (positions are zero-based lines and characters)."""
    if selection is None:
        return text
    start, end = selection.range.start, selection.range.end
    lines = text.splitlines(keepends=True)[int(start.line) : int(end.line) + 1]
    if not lines:
        return ""
    if len(lines) == int(end.line) - int(start.line) + 1:  # Else the text ends before it
        lines[-1] = lines[-1][: int(end.character)]
    lines[0] = lines[0][int(start.character) :]
    return "".join(lines)


def _content(
    label: str, data: bytes, mime: str | None, selection: TextSelection | None
) -> UserContent:
    """An attached file: text as text with its name, anything else as it is."""
    try:
        text = data.decode()
    except UnicodeDecodeError:
        text = None
    is_media = (mime or "").startswith(("image/", "audio/", "video/")) and mime != "image/svg+xml"
    if text is None or is_media:
        return BinaryContent(data=data, media_type=mime or "application/octet-stream")
    text = _selected(text, selection)
    if len(text) > MAX_TEXT:
        text = f"{text[:MAX_TEXT]}\n[cut off after {MAX_TEXT} characters]"
    return f"<attachment name={label!r}>\n{text}\n</attachment>"


async def to_prompts(message: Message, resources: Resources) -> list[UserContent]:
    """The text of a message, then what is attached to it.

    Raises:
        AhpError: An attached file can't be read
    """
    prompts: list[UserContent] = [message.text]
    for attachment in message.attachments or []:
        match attachment:
            case SimpleMessageAttachment(model_representation=str(text)):
                prompts.append(text)
            case MessageEmbeddedResourceAttachment() as embedded:
                try:
                    data = base64.b64decode(embedded.data, validate=True)
                except binascii.Error as e:
                    raise InvalidParamsError(f"{embedded.label}: invalid base64") from e
                mime = embedded.content_type
                prompts.append(_content(embedded.label, data, mime, embedded.selection))
            case MessageResourceAttachment(uri=uri, display_kind="directory", label=label):
                prompts.append(f"Attached directory: {label} <{uri}>")
            case MessageResourceAttachment(uri=uri) if not uri.startswith("file:"):
                prompts.append(f"Attached resource: {attachment.label} <{uri}>")
            case MessageResourceAttachment(uri=uri, label=label, selection=selection):
                path, data = await resources.read_file(uri)
                mime = attachment.content_type or mimetypes.guess_type(path.name)[0]
                prompts.append(_content(str(path), data, mime, selection))
            case _:
                pass
    return prompts
