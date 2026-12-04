"""OpenAI-compatible API models for AgentPool chat completions."""

from typing import Any, Literal

from openai.types import Model
from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_function_tool_call import Function
from pydantic import Field
from schemez import Schema

from agentpool_server.openai_api_server.conversations import ContextMessage, RequestInput


class OpenAIModelInfo(Model):
    """Exended OpenAI model info format."""

    description: str | None = None
    permissions: list[str] = Field(default_factory=list)


class OpenAIMessage(Schema):
    """OpenAI chat message format (for request input).

    Covers all roles in a single model for easy request parsing.
    """

    role: Literal["system", "user", "assistant", "tool", "function"]
    content: str | None = None
    name: str | None = None
    function_call: Function | None = None
    tool_calls: list[ChatCompletionMessageToolCall] | None = None


class ChatCompletionRequest(Schema):
    """OpenAI chat completion request."""

    model: str
    messages: list[OpenAIMessage] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | None = Field(default="auto")


def _tool_calls_text(message: OpenAIMessage) -> str:
    calls = [*(message.tool_calls or [])]
    names = [f"{call.function.name}({call.function.arguments})" for call in calls]
    if message.function_call is not None:
        names.append(f"{message.function_call.name}({message.function_call.arguments})")
    return "\n".join(f"[called {name}]" for name in names)


def parse_messages(request: ChatCompletionRequest) -> RequestInput:
    """Split the conversation the client sends into prompt, earlier messages, instructions.

    Chat Completions is stateless: the client's messages are the whole conversation. Tool
    calls and results in it become text (the agent's own tools run on the server).

    Raises:
        ValueError: The conversation doesn't end with a user message.
    """
    instructions: list[str] = []
    context: list[ContextMessage] = []
    for message in request.messages:
        text = message.content or ""
        match message.role:
            case "system":
                if text:
                    instructions.append(text)
            case "user":
                context.append(ContextMessage(role="user", text=text))
            case "assistant":
                calls = _tool_calls_text(message)
                joined = "\n".join(t for t in (text, calls) if t)
                context.append(ContextMessage(role="assistant", text=joined))
            case "tool" | "function":
                label = f"[result of {message.name}]" if message.name else "[tool result]"
                context.append(ContextMessage(role="user", text=f"{label}\n{text}"))
    if not context or request.messages[-1].role != "user":
        msg = "'messages' must end with a user message"
        raise ValueError(msg)
    *earlier, last = context
    return RequestInput(
        prompt=[last.text],
        context=earlier,
        instructions="\n\n".join(instructions) or None,
    )
