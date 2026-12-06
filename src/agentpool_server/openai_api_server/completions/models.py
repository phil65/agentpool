"""Chat Completions requests: what OpenAI clients send, and the turn's input from it.

The request model takes what OpenAI's API takes: fields it doesn't use (sampling settings,
``user``, ``seed``, ...) are accepted and ignored, as the agent decides how it runs. Fields
that would change the answer are checked by the server (``n``, ``response_format``,
``tools``).
"""

from typing import TYPE_CHECKING, Annotated, Any, Literal, assert_never

from openai.types import Model
from pydantic import BaseModel, ConfigDict, Field

from agentpool_server.openai_api_server.conversations import ContextMessage, RequestInput
from agentpool_server.openai_api_server.media import file_content, image_content


if TYPE_CHECKING:
    from pydantic_ai import UserContent


class OpenAIModelInfo(Model):
    """Exended OpenAI model info format."""

    description: str | None = None
    permissions: list[str] = Field(default_factory=list)


class _Part(BaseModel):
    model_config = ConfigDict(extra="ignore")


class TextPart(_Part):
    """A text part."""

    type: Literal["text"]
    text: str


class ImageURL(_Part):
    """An image's URL (a web or ``data:`` URL)."""

    url: str
    detail: Literal["auto", "low", "high"] | None = None


class ImagePart(_Part):
    """An image part."""

    type: Literal["image_url"]
    image_url: ImageURL


class InputAudio(_Part):
    """Audio data."""

    data: str
    format: str


class AudioPart(_Part):
    """An audio part (not supported)."""

    type: Literal["input_audio"]
    input_audio: InputAudio


class FileData(_Part):
    """A file, inline (``file_data``) or uploaded (``file_id``, not supported)."""

    file_data: str | None = None
    file_id: str | None = None
    filename: str | None = None


class FilePart(_Part):
    """A file part."""

    type: Literal["file"]
    file: FileData


class RefusalPart(_Part):
    """A refusal of an earlier assistant message."""

    type: Literal["refusal"]
    refusal: str


type ContentPart = Annotated[
    TextPart | ImagePart | AudioPart | FilePart | RefusalPart, Field(discriminator="type")
]


class FunctionCall(_Part):
    """A function call of an earlier assistant message."""

    name: str
    arguments: str


class ToolCall(_Part):
    """A tool call of an earlier assistant message."""

    id: str
    type: str = "function"
    function: FunctionCall


class OpenAIMessage(_Part):
    """A message of the conversation (any role)."""

    role: Literal["system", "developer", "user", "assistant", "tool", "function"]
    content: str | list[ContentPart] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    function_call: FunctionCall | None = None
    tool_calls: list[ToolCall] | None = None


class StreamOptions(_Part):
    """Options of a streamed completion."""

    include_usage: bool | None = None


class ChatCompletionRequest(BaseModel):
    """A chat completion request (unknown and unused fields are ignored, see module doc)."""

    model_config = ConfigDict(extra="ignore")

    model: str
    messages: list[OpenAIMessage] = Field(min_length=1)
    stream: bool | None = False
    stream_options: StreamOptions | None = None
    n: int | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None

    @property
    def include_usage(self) -> bool:
        """Whether a stream ends with a usage chunk (``stream_options.include_usage``)."""
        return bool(self.stream_options and self.stream_options.include_usage)


def _tool_calls_text(message: OpenAIMessage) -> str:
    calls = [call.function for call in message.tool_calls or []]
    if message.function_call is not None:
        calls.append(message.function_call)
    return "\n".join(f"[called {call.name}({call.arguments})]" for call in calls)


def _text(content: str | list[ContentPart] | None) -> str:
    """The text of a message (its images and files are left out: earlier messages)."""
    match content:
        case None:
            return ""
        case str(text):
            return text
        case list(parts):
            texts: list[str] = []
            for part in parts:
                match part:
                    case TextPart(text=text) | RefusalPart(refusal=text):
                        texts.append(text)
                    case ImagePart() | AudioPart() | FilePart():
                        pass
                    case _ as unreachable:
                        assert_never(unreachable)
            return "\n".join(texts)


def _prompt_part(part: ContentPart) -> UserContent:
    """A part of the final user message, as prompt content.

    Raises:
        ValueError: A part the agent can't take (audio, files by id)
    """
    match part:
        case TextPart(text=text) | RefusalPart(refusal=text):
            return text
        case ImagePart(image_url=ImageURL(url=url, detail=detail)):
            return image_content(url, detail)
        case FilePart(file=FileData(file_data=str(data), filename=filename)):
            return file_content(data, filename)
        case FilePart():
            msg = "A file needs its file_data (uploaded files, file_id, are not supported)"
            raise ValueError(msg)
        case AudioPart():
            msg = "Audio input is not supported"
            raise ValueError(msg)
        case _ as unreachable:
            assert_never(unreachable)


def _prompt(message: OpenAIMessage) -> list[UserContent]:
    match message.content:
        case list(parts):
            return [_prompt_part(part) for part in parts] or [""]
        case str(text):
            return [text]
        case None:
            return [""]


def parse_messages(request: ChatCompletionRequest) -> RequestInput:
    """Split the conversation the client sends into prompt, earlier messages, instructions.

    Chat Completions is stateless: the client's messages are the whole conversation. Tool
    calls and results in it become text (the agent's own tools run on the server).

    Raises:
        ValueError: The conversation doesn't end with a user message, or has content the
            agent can't take.
    """
    *earlier, last = request.messages
    if last.role != "user":
        msg = "'messages' must end with a user message"
        raise ValueError(msg)
    instructions: list[str] = []
    context: list[ContextMessage] = []
    for message in earlier:
        text = _text(message.content)
        match message.role:
            case "system" | "developer":
                if text:
                    instructions.append(text)
            case "user":
                context.append(ContextMessage(role="user", text=text))
            case "assistant":
                calls = _tool_calls_text(message)
                joined = "\n".join(t for t in (text, calls) if t)
                context.append(ContextMessage(role="assistant", text=joined))
            case "tool" | "function":
                source = message.name or message.tool_call_id
                label = f"[result of {source}]" if source else "[tool result]"
                context.append(ContextMessage(role="user", text=f"{label}\n{text}"))
    return RequestInput(
        prompt=_prompt(last),
        context=context,
        instructions="\n\n".join(instructions) or None,
    )
