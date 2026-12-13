"""Conversion of our messages, prompts and tools to AG-UI's (events: ``translator``)."""

import base64
from itertools import count
from typing import TYPE_CHECKING, assert_never

from pydantic_ai import (
    CachePoint,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai.messages import (
    AudioUrl,
    BinaryContent,
    DocumentUrl,
    ImageUrl,
    TextContent,
    VideoUrl,
)

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from ag_ui.core import ContentPart, Message, Tool as AGUITool
    from pydantic_ai import ModelMessage, UserContent

    from agentpool.tools.base import Tool


logger = get_logger(__name__)


def tool_result_text(content: str | Sequence[ContentPart]) -> str:
    """The text of an AG-UI tool result (its media is left out, with a warning)."""
    from ag_ui.core import TextPart as AGUITextPart

    if isinstance(content, str):
        return content
    texts = [part.text for part in content if isinstance(part, AGUITextPart)]
    if len(texts) < len(content):
        kinds = sorted({part.type for part in content if not isinstance(part, AGUITextPart)})
        logger.warning("The media of an AG-UI tool result is not shown", kinds=kinds)
    return "\n".join(texts)


def to_agui_input_content(  # noqa: PLR0915
    parts: Sequence[UserContent],
) -> list[ContentPart]:
    """Convert pydantic-ai UserContent parts to AG-UI content parts."""
    from ag_ui.core import (
        AudioPart,
        DataSource,
        DocumentPart,
        FileSource,
        ImagePart,
        TextPart as AGUITextPart,
        UrlSource,
        VideoPart,
    )

    result: list[ContentPart] = []
    for part in parts:
        match part:
            case str() as text:
                result.append(AGUITextPart(text=text))

            case TextContent(content=text):
                result.append(AGUITextPart(text=text))

            case ImageUrl(url=url):
                mime = part.media_type or "image/png"
                source = UrlSource(value=str(url), mime_type=mime)
                result.append(ImagePart(source=source))

            case AudioUrl(url=url):
                mime = part.media_type or "audio/mpeg"
                source = UrlSource(value=str(url), mime_type=mime)
                result.append(AudioPart(source=source))

            case VideoUrl(url=url):
                mime = part.media_type or "video/mp4"
                source = UrlSource(value=str(url), mime_type=mime)
                result.append(VideoPart(source=source))

            case DocumentUrl(url=url):
                mime = part.media_type or "application/pdf"
                source = UrlSource(value=str(url), mime_type=mime)
                result.append(DocumentPart(source=source))

            case BinaryContent(data=data, media_type=media_type):
                encoded = base64.b64encode(data).decode()
                mime = media_type or "application/octet-stream"
                data_source = DataSource(value=encoded, mime_type=mime)
                if part.is_image:
                    result.append(ImagePart(source=data_source))
                elif part.is_audio:
                    result.append(AudioPart(source=data_source))
                elif part.is_video:
                    result.append(VideoPart(source=data_source))
                else:
                    result.append(DocumentPart(source=data_source))
            case UploadedFile(file_id=file_id, provider_name=provider, media_type=mime):
                handle = FileSource(value=file_id, provider=provider, mime_type=mime)
                match mime.partition("/")[0]:
                    case "image":
                        result.append(ImagePart(source=handle))
                    case "audio":
                        result.append(AudioPart(source=handle))
                    case "video":
                        result.append(VideoPart(source=handle))
                    case _:
                        result.append(DocumentPart(source=handle))
            case CachePoint():
                pass
            case _ as unreachable:
                assert_never(unreachable)
    return result


def to_agui_tool(tool: Tool) -> AGUITool:
    """Convert native Tool to AG-UI Tool format."""
    from ag_ui.core import Tool as AGUITool

    func_schema = tool.schema["function"]
    return AGUITool(
        name=func_schema["name"],
        description=func_schema["description"],
        parameters=func_schema["parameters"],
    )


def model_messages_to_agui(messages: Sequence[ModelMessage], id_prefix: str) -> Iterator[Message]:
    """``messages`` as AG-UI messages, for a conversation that has none of its own yet.

    Args:
        messages: The model messages of one chat message
        id_prefix: What their ids start with: the same messages get the same ids every time
            (agents recognize the messages they have seen by id)
    """
    from ag_ui.core import (
        AssistantMessage,
        FunctionCall,
        ReasoningMessage,
        SystemMessage,
        ToolCall,
        ToolMessage,
        UserMessage,
    )

    ids = (f"{id_prefix}-{index}" for index in count())
    for msg in messages:
        match msg:
            case ModelRequest(parts=request_parts):
                for req_part in request_parts:
                    match req_part:
                        case UserPromptPart(content=str() as content):
                            yield UserMessage(id=next(ids), content=content)
                        case UserPromptPart(content=content):
                            yield UserMessage(id=next(ids), content=to_agui_content(content))
                        case SystemPromptPart(content=content):
                            yield SystemMessage(id=next(ids), content=content)
                        case ToolReturnPart(tool_call_id=tool_call_id) as result:
                            yield ToolMessage(
                                id=next(ids),
                                tool_call_id=tool_call_id,
                                content=result.model_response_str(),
                            )
                        case _:
                            pass
            case ModelResponse(parts=response_parts):
                text: list[str] = []
                tool_calls: list[ToolCall] = []
                for resp_part in response_parts:
                    match resp_part:
                        case TextPart(content=content):
                            text.append(content)
                        case ThinkingPart(content=content) if content:
                            yield ReasoningMessage(id=next(ids), content=content)
                        case ToolCallPart(tool_call_id=call_id, tool_name=name):
                            arguments = resp_part.args_as_json_str()
                            call = FunctionCall(name=name, arguments=arguments)
                            tool_calls.append(ToolCall(id=call_id, function=call))
                        case _:
                            pass
                if text or tool_calls:
                    yield AssistantMessage(
                        id=next(ids), content="".join(text) or None, tool_calls=tool_calls or None
                    )


def to_agui_content(parts: Sequence[UserContent]) -> str | list[ContentPart]:
    """``parts`` as a message's content: a single text as it is, else content parts."""
    from ag_ui.core import TextPart as AGUITextPart

    match to_agui_input_content(parts):
        case [AGUITextPart(text=text)]:
            return text
        case content:
            return content
