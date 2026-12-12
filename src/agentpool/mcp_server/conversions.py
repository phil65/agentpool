"""Conversions between internal and MCP types."""

import base64
from typing import TYPE_CHECKING, Any, assert_never

from pydantic_ai import (
    BinaryContent,
    BinaryImage,
    FileUrl,
    SystemPromptPart,
    TextContent as PaiTextContent,
    TextPart,
    ToolReturn,
    UserPromptPart,
)
import pydantic_core

from agentpool.log import get_logger
from agentpool.utils.pydantic_ai_helpers import url_from_mime_type


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from fastmcp import Client
    from fastmcp.client.client import CallToolResult
    from mcp.types import (
        ContentBlock,
        PromptMessage,
    )
    from pydantic_ai import ModelRequestPart, ModelResponsePart, UserContent

logger = get_logger(__name__)


def to_mcp_messages(
    part: ModelRequestPart | ModelResponsePart,
) -> Iterator[PromptMessage]:
    """Convert internal PromptMessage to MCP PromptMessage."""
    from mcp.types import AudioContent, ImageContent, PromptMessage, TextContent

    match part:
        case UserPromptPart(content=str() as c):
            content = TextContent(type="text", text=c)
            yield PromptMessage(role="user", content=content)
        case UserPromptPart(content=content_items):
            for item in content_items:
                match item:
                    case BinaryContent(data=data, media_type=media_type) if item.is_audio:
                        encoded = base64.b64encode(data).decode()
                        audio = AudioContent(type="audio", data=encoded, mime_type=media_type)
                        yield PromptMessage(role="user", content=audio)
                    case BinaryContent(data=data, media_type=media_type) if item.is_image:
                        encoded = base64.b64encode(data).decode()
                        image = ImageContent(type="image", data=encoded, mime_type=media_type)
                        yield PromptMessage(role="user", content=image)
                    case FileUrl(url=url):
                        content = TextContent(type="text", text=url)
                        yield PromptMessage(role="user", content=content)

        case SystemPromptPart(content=msg):
            yield PromptMessage(role="user", content=TextContent(type="text", text=msg))
        case TextPart(content=msg):
            text_content = TextContent(type="text", text=msg)
            yield PromptMessage(role="assistant", content=text_content)


async def from_mcp_content(
    mcp_content: Sequence[ContentBlock],
    client: Client[Any] | None = None,
) -> list[str | BinaryContent]:
    """Convert MCP content blocks to PydanticAI content types.

    If a FastMCP client is given, this function will try to resolve the ResourceLinks.

    """
    from mcp.types import (
        AudioContent,
        BlobResourceContents,
        EmbeddedResource,
        ImageContent,
        ResourceLink,
        TextContent,
        TextResourceContents,
    )

    contents: list[Any] = []

    for block in mcp_content:
        match block:
            case TextContent(text=text):
                contents.append(text)
            case TextResourceContents(text=text):
                contents.append(text)
            case ImageContent(data=data, mime_type=mime_type):
                decoded_data = base64.b64decode(data)
                img = BinaryImage(data=decoded_data, media_type=mime_type)
                contents.append(img)
            case AudioContent(data=data, mime_type=mime_type):
                decoded_data = base64.b64decode(data)
                content = BinaryContent(data=decoded_data, media_type=mime_type)
                contents.append(content)
            case BlobResourceContents(blob=blob):
                decoded_data = base64.b64decode(blob)
                mime = "application/octet-stream"
                content = BinaryContent(data=decoded_data, media_type=mime)
                contents.append(content)
            case ResourceLink(uri=uri, mime_type=mime_type) if client:
                try:
                    res = await client.read_resource(uri)
                    emb_resources = [EmbeddedResource(type="resource", resource=r) for r in res]
                    nested = await from_mcp_content(emb_resources, client)
                    contents.extend(nested)
                except Exception:  # noqa: BLE001
                    # Fallback to URL if reading fails
                    logger.warning("Failed to read resource", uri=uri)
            case ResourceLink(uri=uri, mime_type=mime_type):
                # Convert to appropriate URL type based on MIME type
                contents.append(url_from_mime_type(str(uri), mime_type))
            # mypy doesnt understand exhaustivness check for "nested typing", so we nest match-case
            case EmbeddedResource(resource=resource):
                match resource:
                    case TextResourceContents(text=text):
                        contents.append(text)
                    case BlobResourceContents(blob=blob, mime_type=mime_type):
                        mime = mime_type or "application/octet-stream"
                        contents.append(BinaryContent(data=base64.b64decode(blob), media_type=mime))
                    case _ as unreachable:
                        assert_never(unreachable)
            case _ as unreachable:
                assert_never(unreachable)
    return contents


def mcp_result_to_tool_return(
    result: CallToolResult,
    content: Sequence[UserContent],
) -> Any:
    """What the model (and code mode) gets from a successful MCP tool call.

    The value is the structured content if there is any (as plain JSON data), else the
    text (one block: the string, several: a list of strings). Text that only repeats the
    structured content as JSON (what the MCP spec asks servers to send for older clients)
    is left out. Everything else (images, audio, files, other text) goes to the model as
    extra content: ``ToolReturn(return_value=value, content=rest)``. A result with nothing
    but such content is that content itself (pydantic-ai sends it in the tool result).

    Args:
        result: The FastMCP call result
        content: Its content blocks as pydantic-ai content (``from_mcp_content``)
    """
    texts = [c for c in content if isinstance(c, str)]
    rest: list[UserContent] = [c for c in content if not isinstance(c, str)]
    value: Any
    if result.structured_content is not None:
        value = _structured_value(result)
        dumped = {_canonical_json(value), _canonical_json(result.structured_content)}
        rest = [t for t in texts if t != value and _canonical_json_text(t) not in dumped] + rest
    elif texts:
        value = texts[0] if len(texts) == 1 else texts
    elif rest:
        return rest[0] if len(rest) == 1 else rest
    else:
        return "Tool executed successfully"
    return ToolReturn(return_value=value, content=rest) if rest else value


def _structured_value(result: CallToolResult) -> Any:
    """The structured content as plain JSON data, with FastMCP's ``result`` wrapper removed.

    FastMCP's client already unwrapped it into ``data`` (an instance of a class generated
    from the output schema for objects): dump that back to plain data.
    """
    if result.data is not None:
        return pydantic_core.to_jsonable_python(result.data)
    structured = result.structured_content
    fastmcp_meta = (result.meta or {}).get("fastmcp")
    if isinstance(fastmcp_meta, dict) and fastmcp_meta.get("wrap_result") and structured:
        return structured.get("result")
    return structured


def _canonical_json(value: Any) -> str:
    return pydantic_core.to_json(value, fallback=str).decode()


def _canonical_json_text(text: str) -> str | None:
    try:
        return _canonical_json(pydantic_core.from_json(text))
    except ValueError:
        return None


def is_rich_content(value: Any) -> bool:
    """Whether ``value`` is (or contains) pydantic-ai content an MCP client needs as blocks."""
    match value:
        case BinaryContent() | FileUrl() | PaiTextContent():
            return True
        case list() | tuple():
            return any(is_rich_content(v) for v in value)
        case _:
            return False


def to_mcp_content(value: Any) -> list[ContentBlock]:  # noqa: PLR0911
    """Convert a tool's (pydantic-ai) result content into MCP content blocks.

    Text stays text, images and audio become image and audio blocks, other binary data an
    embedded resource, URLs resource links. Any other value is sent as its JSON.
    """
    from mcp.types import (
        AudioContent,
        BlobResourceContents,
        EmbeddedResource,
        ImageContent,
        ResourceLink,
        TextContent,
    )

    match value:
        case None:
            return []
        case str():
            return [TextContent(type="text", text=value)]
        case PaiTextContent(content=text):
            return [TextContent(type="text", text=text)]
        case list() | tuple():
            return [block for item in value for block in to_mcp_content(item)]
        case BinaryContent(data=data, media_type=mime):
            encoded = base64.b64encode(data).decode()
            if value.is_image:
                return [ImageContent(type="image", data=encoded, mime_type=mime)]
            if value.is_audio:
                return [AudioContent(type="audio", data=encoded, mime_type=mime)]
            uri = f"attachment://{value.identifier}"
            blob = BlobResourceContents(uri=uri, blob=encoded, mime_type=mime)
            return [EmbeddedResource(type="resource", resource=blob)]
        case FileUrl(url=url):
            name = url.rstrip("/").rsplit("/", 1)[-1] or url
            try:
                link_mime: str | None = value.media_type
            except ValueError:  # Not known from the URL
                link_mime = None
            return [ResourceLink(type="resource_link", uri=url, name=name, mime_type=link_mime)]
        case ToolReturn(return_value=return_value, content=content):
            return [*to_mcp_content(return_value), *to_mcp_content(content)]
        case _:
            return [TextContent(type="text", text=_canonical_json(value))]


def content_block_as_text(content: ContentBlock) -> str:
    from mcp.types import (
        AudioContent,
        BlobResourceContents,
        EmbeddedResource,
        ImageContent,
        ResourceLink,
        TextContent,
        TextResourceContents,
    )

    match content:
        case TextContent(text=text):
            return text
        case EmbeddedResource(resource=resource):
            match resource:
                case TextResourceContents() as text_contents:
                    return text_contents.text
                case BlobResourceContents() as blob_contents:
                    return f"[Resource: {blob_contents.uri}]"
                case _ as unreachable:
                    assert_never(unreachable)
        case ResourceLink(uri=uri, description=desc):
            return f"[Resource Link: {uri}] - {desc}" if desc else f"[Resource Link: {uri}]"
        case ImageContent(mime_type=mime_type):
            return f"[Image: {mime_type}]"
        case AudioContent(mime_type=mime_type):
            return f"[Audio: {mime_type}]"
        case _ as unreachable:
            assert_never(unreachable)
