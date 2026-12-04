"""A Responses request's input: the turn's prompt, the messages before it, its instructions."""

import base64
import binascii
import json
from typing import TYPE_CHECKING, assert_never

from pydantic_ai import BinaryContent, DocumentUrl, ImageUrl

from agentpool_server.openai_api_server.conversations import ContextMessage, RequestInput
from agentpool_server.openai_api_server.open_responses.models import (
    AssistantMessageItemParam,
    CompactionSummaryItemParam,
    CreateResponseBody,
    DeveloperMessageItemParam,
    FunctionCallItemParam,
    FunctionCallOutputItemParam,
    InputFileContentParam,
    InputImageContentParamAutoParam,
    InputTextContentParam,
    ItemReferenceParam,
    OutputTextContentParam,
    ReasoningItemParam,
    RefusalContentParam,
    SystemMessageItemParam,
    UserMessageItemParam,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai import UserContent

    from agentpool_server.openai_api_server.open_responses.models import (
        CompactResponseMethodPublicBody,
    )

    type InputItem = (
        ItemReferenceParam
        | ReasoningItemParam
        | CompactionSummaryItemParam
        | UserMessageItemParam
        | SystemMessageItemParam
        | DeveloperMessageItemParam
        | AssistantMessageItemParam
        | FunctionCallItemParam
        | FunctionCallOutputItemParam
    )

COMPACTION_FORMAT = "agentpool.context.v1"
"""Format tag of the conversation a compaction item carries (``encrypted_content``)."""


class InputError(ValueError):
    """The request's input can't be used; ``param`` names the field."""

    def __init__(self, message: str, param: str = "input") -> None:
        self.param = param
        super().__init__(message)


def encode_compaction(context: Sequence[ContextMessage]) -> str:
    """``encrypted_content`` of a compaction item holding ``context`` (opaque to clients)."""
    payload = {
        "format": COMPACTION_FORMAT,
        "messages": [{"role": m.role, "text": m.text} for m in context],
    }
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()


def decode_compaction(content: str) -> list[ContextMessage]:
    """The conversation in a compaction item made by :func:`encode_compaction`.

    Raises:
        InputError: The item was not made by this server
    """
    try:
        payload = json.loads(base64.urlsafe_b64decode(content.encode()))
    except (binascii.Error, ValueError) as e:
        raise InputError("A compaction item was not made by this server") from e
    match payload:
        case {"format": str(fmt), "messages": list(messages)} if fmt == COMPACTION_FORMAT:
            context: list[ContextMessage] = []
            for message in messages:
                match message:
                    case {"role": "user" | "assistant" as role, "text": str(text)}:
                        context.append(ContextMessage(role=role, text=text))
                    case _:
                        raise InputError("A compaction item holds an invalid message")
            return context
        case _:
            raise InputError("A compaction item was not made by this server")


def _user_part(
    part: InputTextContentParam | InputImageContentParamAutoParam | InputFileContentParam,
) -> UserContent | None:
    match part:
        case InputTextContentParam(text=text):
            return text
        case InputImageContentParamAutoParam(image_url=str(url), detail=detail):
            metadata = {"detail": detail} if detail else None
            return ImageUrl(url=url, vendor_metadata=metadata)
        case InputImageContentParamAutoParam():
            raise InputError("An input_image needs an image_url")
        case InputFileContentParam(file_url=str(url)):
            return DocumentUrl(url=url)
        case InputFileContentParam(file_data=str(data), filename=filename):
            try:
                content = base64.b64decode(data, validate=True)
            except binascii.Error as e:
                raise InputError("An input_file's file_data is not base64") from e
            pdf = (filename or "").endswith(".pdf")
            return BinaryContent(content, media_type="application/pdf" if pdf else "text/plain")
        case InputFileContentParam():
            raise InputError("An input_file needs a file_url or file_data")
        case _ as unreachable:
            assert_never(unreachable)


def _user_prompt(message: UserMessageItemParam) -> list[UserContent]:
    if isinstance(message.content, str):
        return [message.content]
    return [c for part in message.content if (c := _user_part(part)) is not None] or [""]


def _text(message: UserMessageItemParam | AssistantMessageItemParam) -> str:
    match message.content:
        case str(text):
            return text
        case list(parts):
            texts: list[str] = []
            for part in parts:
                match part:
                    case InputTextContentParam(text=text) | OutputTextContentParam(text=text):
                        texts.append(text)
                    case RefusalContentParam(refusal=refusal):
                        texts.append(refusal)
                    case _:  # Images and files of earlier messages: their text only
                        pass
            return "\n".join(texts)


def _instruction(message: SystemMessageItemParam | DeveloperMessageItemParam) -> str:
    if isinstance(message.content, str):
        return message.content
    return "\n".join(part.text for part in message.content)


def _output_text(item: FunctionCallOutputItemParam) -> str:
    if isinstance(item.output, str):
        return item.output
    return "\n".join(part.text for part in item.output if isinstance(part, InputTextContentParam))


def _split(
    items: Sequence[InputItem], tool_outputs: dict[str, str]
) -> tuple[list[ContextMessage], list[str], UserMessageItemParam | None]:
    """Context messages, instructions, and the final user message (if the input ends so).

    Function calls and their results are context too (as text, a client replaying its
    conversation); the results also go into ``tool_outputs``, for a turn waiting on them.
    """
    context: list[ContextMessage] = []
    instructions: list[str] = []
    messages: list[UserMessageItemParam | AssistantMessageItemParam] = []
    for index, item in enumerate(items):
        match item:
            case SystemMessageItemParam() | DeveloperMessageItemParam():
                instructions.append(_instruction(item))
            case UserMessageItemParam() | AssistantMessageItemParam():
                messages.append(item)
            case CompactionSummaryItemParam(encrypted_content=content):
                context.extend(_flush(messages))
                context.extend(decode_compaction(content))
            case ReasoningItemParam():
                pass  # Earlier reasoning: the server keeps what its sessions need
            case ItemReferenceParam():
                msg = "item_reference is not supported: send the item, or previous_response_id"
                raise InputError(msg, param=f"input[{index}]")
            case FunctionCallItemParam(call_id=call_id, name=name, arguments=arguments):
                context.extend(_flush(messages))
                text = f"[called {name}({arguments}), call {call_id}]"
                context.append(ContextMessage(role="assistant", text=text))
            case FunctionCallOutputItemParam(call_id=call_id):
                context.extend(_flush(messages))
                output = _output_text(item)
                tool_outputs[call_id] = output
                context.append(ContextMessage(role="user", text=f"[result of {call_id}]\n{output}"))
            case _ as unreachable:
                assert_never(unreachable)
    last: UserMessageItemParam | None = None
    if messages and isinstance(final := messages[-1], UserMessageItemParam):
        messages.pop()
        last = final
    context.extend(_flush(messages))
    return context, instructions, last


def _flush(
    messages: list[UserMessageItemParam | AssistantMessageItemParam],
) -> list[ContextMessage]:
    context = [
        ContextMessage(
            role="user" if isinstance(m, UserMessageItemParam) else "assistant", text=_text(m)
        )
        for m in messages
    ]
    messages.clear()
    return context


def _joined(instructions: list[str]) -> str | None:
    return "\n\n".join(i for i in instructions if i) or None


def parse_input(request: CreateResponseBody) -> RequestInput:
    """Split the request's input into prompt, earlier messages and instructions.

    Raises:
        InputError: The input is empty, unsupported, or doesn't end with a user message.
    """
    instructions = [request.instructions] if request.instructions else []
    match request.input:
        case str(text):
            return RequestInput(prompt=[text], instructions=request.instructions)
        case None:
            if request.previous_response_id is None:
                raise InputError("Either 'input' or 'previous_response_id' is required")
            return RequestInput(prompt=[""], instructions=request.instructions)
        case []:
            raise InputError("'input' must not be an empty list")
        case list(items):
            tool_outputs: dict[str, str] = {}
            context, more, last = _split(items, tool_outputs)
            if last is None and not tool_outputs:
                raise InputError("'input' must end with a user message")
            return RequestInput(
                prompt=_user_prompt(last) if last is not None else [],
                context=context,
                instructions=_joined([*instructions, *more]),
                tool_outputs=tool_outputs,
            )
        case _ as unreachable:
            assert_never(unreachable)


def parse_compaction_input(
    request: CompactResponseMethodPublicBody,
) -> tuple[list[ContextMessage], str | None]:
    """The conversation a compact request brings (it may end with any message).

    Raises:
        InputError: The input is unsupported
    """
    instructions = [request.instructions] if request.instructions else []
    match request.input:
        case str(text):
            return [ContextMessage(role="user", text=text)], _joined(instructions)
        case None:
            return [], _joined(instructions)
        case list(items):
            context, more, last = _split(items, {})
            if last is not None:
                context.append(ContextMessage(role="user", text=_text(last)))
            return context, _joined([*instructions, *more])
        case _ as unreachable:
            assert_never(unreachable)
