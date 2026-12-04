"""Models for OpenAI responses endpoint."""

import base64
from typing import TYPE_CHECKING, Any, Literal, assert_never

from openai.types.responses import EasyInputMessageParam
from pydantic import Field
from pydantic_ai import BinaryContent, DocumentUrl, ImageUrl, UploadedFile
from schemez import Schema

from agentpool_server.openai_api_server.conversations import ContextMessage, RequestInput


if TYPE_CHECKING:
    from collections.abc import Iterable

    from openai.types.responses.response_input_content_param import ResponseInputContentParam
    from pydantic_ai import UserContent


ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]
ServiceTier = Literal["auto", "default", "flex"]
Truncation = Literal["auto", "disabled"]
GenerateSummary = Literal["auto", "concise", "detailed"]


class Reasoning(Schema):
    """Reasoning/thinking configuration."""

    effort: ReasoningEffort = "medium"
    generate_summary: GenerateSummary | None = None
    summary: GenerateSummary | None = None


class ResponseRequest(Schema):
    """Request for /v1/responses endpoint."""

    model: str | None = None
    """One of the served agent's choices (GET /v1/models); omitted: its configured model."""
    input: str | list[EasyInputMessageParam] | None = None
    instructions: str | None = None
    previous_response_id: str | None = None
    stream: bool = False
    temperature: float = 1.0
    tools: list[dict[str, Any]] = Field(default_factory=list)
    tool_choice: str = "auto"
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    parallel_tool_calls: bool = True
    reasoning: Reasoning | None = None
    store: bool = True
    truncation: Truncation | None = None
    service_tier: ServiceTier | None = None
    user: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


def _convert_content_part(part: ResponseInputContentParam) -> UserContent | None:
    """Convert a single OpenAI input content part to pydantic-ai UserContent."""
    match part:
        case {"type": "input_text", "text": str(text)}:
            return text
        case {"type": "input_image", "image_url": str(url), **rest}:
            detail = rest.get("detail")
            metadata = {"detail": detail} if detail else None
            return ImageUrl(url=url, vendor_metadata=metadata)
        case {"type": "input_image" | "input_file", "file_id": str(file_id)}:
            return UploadedFile(file_id=file_id, provider_name="openai")
        case {"type": "input_file", "file_url": str(url)}:
            return DocumentUrl(url=url)
        case {"type": "input_file", "file_data": str(data_str), "filename": str(filename)}:
            data = base64.b64decode(data_str)
            media_type = (
                "application/pdf" if filename.endswith(".pdf") else "application/octet-stream"
            )
            return BinaryContent(data=data, media_type=media_type)
        case _:
            return None


def _message_text(content: str | Iterable[ResponseInputContentParam]) -> str:
    if isinstance(content, str):
        return content
    texts = [part["text"] for part in content if part["type"] == "input_text"]
    return "\n".join(texts)


def parse_input(request: ResponseRequest) -> RequestInput:
    """Split the request's input into prompt, earlier messages and instructions.

    Raises:
        ValueError: The input is empty, or doesn't end with a user message.
    """
    instructions = [request.instructions] if request.instructions else []
    match request.input:
        case str():
            return RequestInput(prompt=[request.input], instructions=request.instructions)
        case None:
            if request.previous_response_id is None:
                msg = "Either 'input' or 'previous_response_id' is required"
                raise ValueError(msg)
            return RequestInput(prompt=[""], instructions=request.instructions)
        case []:
            msg = "'input' must not be an empty list"
            raise ValueError(msg)
        case list():
            messages: list[EasyInputMessageParam] = []
            for message in request.input:
                if message["role"] in ("system", "developer"):
                    instructions.append(_message_text(message["content"]))
                else:
                    messages.append(message)
            if not messages or messages[-1]["role"] != "user":
                msg = "'input' must end with a user message"
                raise ValueError(msg)
            *earlier, last = messages
            content = last["content"]
            if isinstance(content, str):
                prompt: list[UserContent] = [content]
            else:
                prompt = [c for p in content if (c := _convert_content_part(p))] or [""]
            context = [
                ContextMessage(
                    role="user" if m["role"] == "user" else "assistant",
                    text=_message_text(m["content"]),
                )
                for m in earlier
            ]
            joined = "\n\n".join(i for i in instructions if i) or None
            return RequestInput(prompt=prompt, context=context, instructions=joined)
        case _ as unreachable:
            assert_never(unreachable)
