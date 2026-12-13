"""What a turn gets from an AG-UI request: prompts, history, instructions."""

import json
from typing import TYPE_CHECKING, Any

from ag_ui.core import AssistantMessage, UserMessage
from pydantic_ai import (
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.messages import repair_messages, sanitize_messages
from pydantic_ai.ui.ag_ui import AGUIAdapter

from agentpool.agents.agui_agent.agui_converters import tool_result_text
from agentpool.log import get_logger
from agentpool.messaging import ChatMessage
from agentpool_server.agui_server.threads import instructions_of
from agentpool_server.served_turns.conversations import ContextMessage


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ag_ui.core import Message, RunAgentInput, ToolMessage
    from pydantic_ai import ModelMessage, UserContent


logger = get_logger(__name__)


def _load(messages: Sequence[Message]) -> list[ModelMessage]:
    """The client's ``messages`` for a model, without what only we may say or ask for.

    Besides system prompts that is files by reference: of URLs, only web ones are taken (a
    provider fetches others, like ``s3://``, with our credentials), and none makes us
    download it. Files at a model provider say nothing about who may read them.
    """
    model_messages = AGUIAdapter.load_messages(list(messages))
    for message in model_messages:
        message.metadata = None  # The AG-UI ids: only AGUIAdapter has a use for them
    return sanitize_messages(model_messages)


def user_content(messages: Sequence[UserMessage], *, media: bool = True) -> list[UserContent]:
    """What ``messages`` say, as prompts.

    Args:
        messages: The user's messages
        media: Whether the agent takes media. What it can't take is skipped, not an error.
    """
    content: list[UserContent] = []
    skipped: set[str] = set()
    for message in _load(messages):
        for part in message.parts:
            if not isinstance(part, UserPromptPart):
                continue
            items = [part.content] if isinstance(part.content, str) else part.content
            for item in items:
                if media or isinstance(item, str):
                    content.append(item)
                else:
                    skipped.add(type(item).__name__)
    if skipped:
        logger.warning("Skipped content the agent can't take", kinds=sorted(skipped))
    return content


def client_result(message: ToolMessage) -> str | list[UserContent]:
    """The result of a call the application ran, as our tool's result."""
    if message.error is not None:
        text = tool_result_text(message.content)
        return text if message.error in text else f"Error: {message.error}\n{text}".rstrip()
    if isinstance(message.content, str):
        return message.content
    return user_content([UserMessage(id=message.id, content=message.content)])


def instructions(run_input: RunAgentInput, known_state: Any = None) -> str | None:
    """The application's instructions for a turn, with its context and state.

    The context is there for the model to see; the state too, if there is one: nothing else
    tells the agent what the user has in front of them.

    Args:
        run_input: The request
        known_state: A state the agent was told already, or made itself
    """
    parts = instructions_of(run_input.messages)
    if run_input.context:
        entries = [f"{entry.description}:\n{entry.value}" for entry in run_input.context]
        parts.append("Context from the application:\n\n" + "\n\n".join(entries))
    if run_input.state and run_input.state != known_state:
        state = json.dumps(run_input.state, ensure_ascii=False, default=str)
        parts.append(f"State of the application (JSON):\n{state}")
    return "\n\n".join(parts) or None


def context_messages(messages: Sequence[Message]) -> list[ContextMessage]:
    """``messages`` as the text of a conversation, for agents keeping their own history."""
    context: list[ContextMessage] = []
    for message in messages:
        match message:
            case UserMessage(content=content):
                context.append(ContextMessage("user", tool_result_text(content)))
            case AssistantMessage(content=str(content)) if content:
                context.append(ContextMessage("assistant", content))
            case _:
                pass
    return [message for message in context if message.text]


def history(messages: Sequence[Message]) -> list[ChatMessage[Any]]:
    """``messages`` as a session's history.

    Calls without a result are closed out: no model goes on from those.
    """
    model_messages = repair_messages(_load(messages))
    chat: list[ChatMessage[Any]] = []
    answer: list[ModelMessage] = []

    def close_answer() -> None:
        if answer:
            chat.append(_answer(answer, chat[-1].message_id if chat else None))
            answer.clear()

    for message in model_messages:
        prompts = [p for p in message.parts if isinstance(p, UserPromptPart)]
        if not isinstance(message, ModelRequest) or not prompts:
            answer.append(message)
            continue
        if results := [p for p in message.parts if not isinstance(p, UserPromptPart)]:
            answer.append(ModelRequest(parts=results))
        close_answer()
        content: list[UserContent] = []
        for prompt in prompts:
            content += [prompt.content] if isinstance(prompt.content, str) else prompt.content
        parent = chat[-1].message_id if chat else None
        match content:
            case [str(text)]:
                chat.append(ChatMessage.user_prompt(text, parent_id=parent))
            case _:
                chat.append(ChatMessage.user_prompt(content, parent_id=parent))
    close_answer()
    return chat


def _answer(messages: list[ModelMessage], parent_id: str | None) -> ChatMessage[str]:
    responses = [message for message in messages if isinstance(message, ModelResponse)]
    text = [p.content for r in responses for p in r.parts if isinstance(p, TextPart)]
    return ChatMessage(
        content="".join(text), role="assistant", messages=list(messages), parent_id=parent_id
    )
