"""Composable message compaction pipeline for managing conversation history.

This module provides a pipeline-based approach to compacting and transforming
pydantic-ai message history. Each step in the pipeline operates on the message
sequence and can filter, truncate, summarize, or transform messages.

Example:
    ```python
    from agentpool.messaging.compaction import (
        CompactionPipeline,
        FilterThinking,
        TruncateToolOutputs,
        KeepLastMessages,
    )

    # Programmatic usage
    pipeline = CompactionPipeline(steps=[
        FilterThinking(),
        TruncateToolOutputs(max_length=1000),
        KeepLastMessages(count=10),
    ])
    compacted = await pipeline.apply(messages)

    # Or via config (for YAML)
    config = CompactionConfig(steps=[
        FilterThinkingConfig(),
        TruncateToolOutputsConfig(max_length=1000),
        KeepLastMessagesConfig(count=10),
    ])
    pipeline = config.build()
    ```

YAML configuration example:
    ```yaml
    compaction:
      steps:
        - type: filter_thinking
        - type: truncate_tool_outputs
          max_length: 1000
        - type: keep_last
          count: 10
        - type: summarize
          model: openai:gpt-4o-mini
          threshold: 20
    ```
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Self, cast
from uuid import uuid4

from pydantic_ai import (
    Agent,
    BaseToolCallPart,
    BaseToolReturnPart,
    BinaryContent,
    FilePart,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.messages import LoadCapabilityReturnPart, ToolSearchReturnPart
from pydantic_ai.usage import RunUsage

from agentpool.log import get_logger
from agentpool_config.model_names import ModelId  # noqa: TC001


if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic_ai import ModelRequestPart, ModelResponsePart

    from agentpool.common_types import MessageRole
    from agentpool.messaging.message_history import MessageHistory
    from agentpool.messaging.messages import ChatMessage

logger = get_logger(__name__)

# Type aliases
ModelMessage = ModelRequest | ModelResponse
MessageSequence = Sequence[ModelMessage]


class CompactionStep(ABC):
    """Base class for message compaction steps.

    Each step transforms a sequence of messages into a (potentially) smaller
    or modified sequence. Steps can be composed into a pipeline.
    """

    @abstractmethod
    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        """Apply this compaction step to the message sequence.

        Args:
            messages: The input message sequence to transform.

        Returns:
            The transformed message sequence.
        """
        ...

    def __or__(self, other: CompactionStep) -> CompactionPipeline:
        """Compose two steps into a pipeline using the | operator."""
        return CompactionPipeline(steps=[self, other])


@dataclass
class CompactionPipeline(CompactionStep):
    """A pipeline of compaction steps applied in sequence.

    Steps are applied left-to-right, with each step receiving the output
    of the previous step.
    """

    steps: list[CompactionStep] = field(default_factory=list)

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        """Apply all steps in sequence."""
        result = list(messages)
        for step in self.steps:
            result = await step.apply(result)
        return result

    def __or__(self, other: CompactionStep) -> CompactionPipeline:
        """Add another step to the pipeline."""
        if isinstance(other, CompactionPipeline):
            return CompactionPipeline(steps=[*self.steps, *other.steps])
        return CompactionPipeline(steps=[*self.steps, other])

    def __ior__(self, other: CompactionStep) -> Self:
        """Add a step in place."""
        if isinstance(other, CompactionPipeline):
            self.steps.extend(other.steps)
        else:
            self.steps.append(other)
        return self


# =============================================================================
# Filter Steps - Remove or filter parts of messages
# =============================================================================


@dataclass
class FilterThinking(CompactionStep):
    """Remove all thinking parts from model responses.

    Thinking parts can consume significant context space without providing
    value in subsequent interactions.
    """

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        result: list[ModelMessage] = []
        for msg in messages:
            match msg:
                case ModelResponse(parts=parts) if any(isinstance(p, ThinkingPart) for p in parts):
                    filtered_parts = [p for p in parts if not isinstance(p, ThinkingPart)]
                    if filtered_parts:  # Only include if there are remaining parts
                        result.append(replace(msg, parts=filtered_parts))
                case _:
                    result.append(msg)
        return result


def _with_content(part: ToolReturnPart[Any], content: str) -> ToolReturnPart[Any]:
    """Return a copy of a tool return part with replaced content."""
    return replace(part, content=content)


def _last[T](items: Sequence[T], count: int) -> list[T]:
    """The last ``count`` items (none for 0: ``items[-0:]`` would be all of them)."""
    return list(items[max(0, len(items) - count) :]) if count > 0 else []


def _is_retry_part(part: ModelRequestPart) -> bool:
    """Whether a request part is a retry (retry feedback or a retried tool return)."""
    match part:
        case RetryFeedbackPart() | ToolReturnPart(outcome="retried"):
            return True
        case _:
            return False


@dataclass
class FilterRetryPrompts(CompactionStep):
    """Remove retry parts from requests.

    Covers both retry feedback parts and tool returns with a ``"retried"`` outcome.
    Retry prompts are typically not needed after the conversation has moved on.
    """

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        result: list[ModelMessage] = []
        for msg in messages:
            match msg:
                case ModelRequest(parts=parts) if any(_is_retry_part(p) for p in parts):
                    filtered_parts = [p for p in parts if not _is_retry_part(p)]
                    if filtered_parts:
                        result.append(replace(msg, parts=filtered_parts))
                case _:
                    result.append(msg)
        return result


@dataclass
class FilterBinaryContent(CompactionStep):
    """Remove binary content (images, audio, etc.) from messages.

    Useful when you want to keep only text content for context efficiency.
    """

    keep_references: bool = False
    """If True, replace binary with a placeholder text describing what was there."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        result: list[ModelMessage] = []
        for msg in messages:
            match msg:
                case ModelRequest(parts=parts):
                    filtered_parts: list[ModelRequestPart | ModelResponsePart] = []
                    for part in parts:
                        if isinstance(part, UserPromptPart) and isinstance(part.content, list):
                            new_content: list[Any] = []
                            for item in part.content:
                                if isinstance(item, BinaryContent):
                                    if self.keep_references:
                                        new_content.append(f"[Binary: {item.media_type}]")
                                else:
                                    new_content.append(item)
                            if new_content:
                                filtered_parts.append(replace(part, content=new_content))
                        elif isinstance(part, ToolReturnPart):
                            filtered_parts.append(self._filter_tool_return(part))
                        else:
                            filtered_parts.append(part)
                    if filtered_parts:
                        result.append(replace(msg, parts=cast(Sequence[Any], filtered_parts)))
                case _:
                    result.append(msg)
        return result

    def _filter_tool_return(self, part: ToolReturnPart[Any]) -> ToolReturnPart[Any]:
        """A tool result without its binary items.

        The part stays, since its call needs a result: one with nothing but binary content
        gets the placeholder text, also without ``keep_references``.
        """
        items = part.content if isinstance(part.content, list | tuple) else [part.content]
        kept = [item for item in items if not isinstance(item, BinaryContent)]
        if len(kept) == len(items):
            return part
        if self.keep_references or not kept:
            kept = [
                f"[Binary: {item.media_type}]" if isinstance(item, BinaryContent) else item
                for item in items
            ]
        # A single item as the content itself: the model saw its text, not a list
        return replace(part, content=kept[0] if len(kept) == 1 else kept)


@dataclass
class FilterToolCalls(CompactionStep):
    """Filter tool calls by name.

    Can be used to remove specific tool calls that are not relevant
    for future context (e.g., debugging tools, one-time lookups).
    """

    exclude_tools: list[str] = field(default_factory=list)
    """Tool names to exclude from the history."""

    include_only: list[str] | None = None
    """If set, only keep these tools (overrides exclude_tools)."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:

        def should_keep(tool_name: str) -> bool:
            if self.include_only is not None:
                return tool_name in self.include_only
            return tool_name not in self.exclude_tools

        result: list[ModelMessage] = []
        excluded_call_ids: set[str] = set()

        for msg in messages:
            match msg:
                case ModelResponse(parts=parts):
                    filtered_parts: list[ModelRequestPart | ModelResponsePart] = []
                    for part in parts:
                        if isinstance(part, ToolCallPart):
                            if should_keep(part.tool_name):
                                filtered_parts.append(part)
                            else:
                                excluded_call_ids.add(part.tool_call_id)
                        else:
                            filtered_parts.append(part)
                    if filtered_parts:
                        result.append(replace(msg, parts=cast(Sequence[Any], filtered_parts)))

                case ModelRequest(parts=parts):
                    # Also filter corresponding tool returns
                    filtered_parts = [
                        p
                        for p in parts
                        if not (
                            isinstance(p, ToolReturnPart) and p.tool_call_id in excluded_call_ids
                        )
                    ]
                    if filtered_parts:
                        result.append(replace(msg, parts=cast(Sequence[Any], filtered_parts)))

                case _:
                    result.append(msg)

        return result


@dataclass
class FilterEmptyMessages(CompactionStep):
    """Remove messages that have no meaningful content.

    Cleans up the history by removing empty or near-empty messages.
    """

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        result: list[ModelMessage] = []
        for msg in messages:
            match msg:
                case ModelRequest(parts=parts) | ModelResponse(parts=parts):
                    if any(_part_has_content(p) for p in parts):
                        result.append(msg)
                case _:
                    result.append(msg)
        return result


def _part_has_content(part: ModelRequestPart | ModelResponsePart) -> bool:
    """Check if a message part has meaningful content."""
    # Use has_content if available (TextPart, ThinkingPart, etc.)
    # For UserPromptPart, check content directly
    match part:
        case ThinkingPart() | TextPart() | FilePart() | BaseToolReturnPart() | BaseToolCallPart():
            return part.has_content()
        case UserPromptPart(content=str() as content):
            return bool(content.strip())
        case UserPromptPart(content=list() as content):
            return bool(content)
    return True


# =============================================================================
# Truncation Steps - Shorten content while preserving structure
# =============================================================================


@dataclass
class TruncateToolOutputs(CompactionStep):
    """Truncate large tool outputs to a maximum length.

    Tool outputs can sometimes be very large (e.g., file contents, API responses).
    This step truncates them while preserving the beginning of the content.
    """

    max_length: int = 2000
    """Maximum length for tool output content."""

    suffix: str = "\n... [truncated]"
    """Suffix to append when content is truncated."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        result: list[ModelMessage] = []
        for msg in messages:
            match msg:
                case ModelRequest(parts=parts):
                    new_parts: list[ModelRequestPart | ModelResponsePart] = []
                    for part in parts:
                        if isinstance(part, ToolReturnPart) and not isinstance(
                            part, ToolSearchReturnPart | LoadCapabilityReturnPart
                        ):
                            content = part.content
                            if isinstance(content, str) and len(content) > self.max_length:
                                truncated = content[: max(0, self.max_length - len(self.suffix))]
                                new_parts.append(_with_content(part, truncated + self.suffix))
                            else:
                                new_parts.append(part)
                        else:
                            new_parts.append(part)
                    result.append(replace(msg, parts=cast(Sequence[Any], new_parts)))
                case _:
                    result.append(msg)
        return result


@dataclass
class TruncateTextParts(CompactionStep):
    """Truncate long text parts in responses.

    Useful for limiting very long model responses in the context.
    """

    max_length: int = 5000
    """Maximum length for text content."""

    suffix: str = "\n... [truncated]"
    """Suffix to append when content is truncated."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        result: list[ModelMessage] = []
        for msg in messages:
            match msg:
                case ModelResponse(parts=parts):
                    new_parts: list[ModelRequestPart | ModelResponsePart] = []
                    for part in parts:
                        if isinstance(part, TextPart) and len(part.content) > self.max_length:
                            keep = max(0, self.max_length - len(self.suffix))
                            truncated = part.content[:keep]
                            new_parts.append(replace(part, content=truncated + self.suffix))
                        else:
                            new_parts.append(part)
                    result.append(replace(msg, parts=cast(Sequence[Any], new_parts)))
                case _:
                    result.append(msg)
        return result


# =============================================================================
# Selection Steps - Keep subsets of messages
# =============================================================================


@dataclass
class KeepLastMessages(CompactionStep):
    """Keep only the last N messages.

    A simple sliding window approach to context management.
    Messages are counted as request/response pairs when `count_pairs` is True.
    """

    count: int = 10
    """Number of messages (or pairs) to keep."""

    count_pairs: bool = True
    """If True, count request/response pairs instead of individual messages."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        if not messages:
            return []

        if not self.count_pairs:
            return _last(messages, self.count)

        # Count pairs (each request+response = 1 pair)
        pairs: list[list[ModelMessage]] = []
        current_pair: list[ModelMessage] = []

        for msg in messages:
            current_pair.append(msg)
            if isinstance(msg, ModelResponse):
                pairs.append(current_pair)
                current_pair = []

        # Don't forget incomplete pair at the end
        if current_pair:
            pairs.append(current_pair)

        # Keep last N pairs
        kept_pairs = _last(pairs, self.count)
        return [msg for pair in kept_pairs for msg in pair]


@dataclass
class KeepFirstMessages(CompactionStep):
    """Keep only the first N messages.

    Useful for keeping initial context/instructions while discarding
    middle conversation.
    """

    count: int = 2
    """Number of messages to keep from the beginning."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        return list(messages[: self.count])


@dataclass
class KeepFirstAndLast(CompactionStep):
    """Keep first N and last M messages, discarding the middle.

    Useful for preserving initial context while maintaining recent history.
    """

    first_count: int = 2
    """Number of messages to keep from the beginning."""

    last_count: int = 5
    """Number of messages to keep from the end."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        msg_list = list(messages)
        if len(msg_list) <= self.first_count + self.last_count:
            return msg_list

        first = msg_list[: self.first_count]
        last = _last(msg_list, self.last_count)
        return first + last


# =============================================================================
# Advanced Steps - Token-aware and LLM-based
# =============================================================================


@dataclass
class TokenBudget(CompactionStep):
    """Keep messages that fit within a token budget.

    Works backwards from most recent, adding messages until the budget
    is exhausted. The last message stays, also if it is over the budget alone.
    """

    max_tokens: int = 4000
    """Maximum number of tokens to allow."""

    model: str = "gpt-4o"
    """Model to use for token counting."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        from agentpool.utils.count_tokens import count_tokens

        total_tokens = 0

        # Process from most recent to oldest
        for kept, msg in enumerate(reversed(messages)):
            # Estimate tokens for this message
            total_tokens += count_tokens(_sent_text(msg), self.model)
            if total_tokens > self.max_tokens:
                return _last(messages, max(kept, 1))

        return list(messages)


@dataclass
class Summarize(CompactionStep):
    """Summarize older messages using an LLM.

    When the message count exceeds the threshold, older messages are
    summarized into a single message while recent ones are kept intact.
    """

    model: ModelId | str = "openai:gpt-4o-mini"
    """Model to use for summarization."""

    threshold: int = 15
    """Minimum message count before summarization kicks in."""

    keep_recent: int = 5
    """Number of recent messages to keep unsummarized."""

    summary_prompt: str = (
        "Summarize the following conversation history concisely, "
        "preserving key information, decisions, and context that may be "
        "relevant for continuing the conversation:\n\n{conversation}"
    )
    """Prompt template for summarization. Use {conversation} placeholder."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        if len(messages) <= self.threshold:
            return list(messages)

        # Split into messages to summarize and messages to keep
        to_keep = _last(messages, self.keep_recent)
        to_summarize = list(messages[: len(messages) - len(to_keep)])
        # Format conversation for summarization
        conversation_text = _format_session(to_summarize)
        # agentpool's model ids (test models, fallbacks, ...), not only pydantic-ai's
        from agentpool.llm import infer_model

        agent = Agent(model=infer_model(self.model))
        # Generate summary
        prompt = self.summary_prompt.format(conversation=conversation_text)
        result = await agent.run(prompt)
        # Create summary message
        prompt_part = UserPromptPart(content=f"[Conversation Summary]\n{result.output}")
        summary_request = ModelRequest(parts=[prompt_part])
        return [summary_request, *to_keep]


# =============================================================================
# Conditional Steps - Apply steps based on conditions
# =============================================================================


@dataclass
class ConditionalStep(CompactionStep):
    """Apply a step only when a condition is met."""

    step: CompactionStep
    """The step to conditionally apply."""

    condition: Callable[[MessageSequence], bool]
    """Function that returns True if the step should be applied."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        if self.condition(messages):
            return await self.step.apply(messages)
        return list(messages)


@dataclass
class WhenMessageCountExceeds(CompactionStep):
    """Apply a step only when message count exceeds a threshold."""

    step: CompactionStep
    """The step to conditionally apply."""

    threshold: int = 20
    """Message count threshold."""

    async def apply(self, messages: MessageSequence) -> list[ModelMessage]:
        if len(messages) > self.threshold:
            return await self.step.apply(messages)
        return list(messages)


# =============================================================================
# Preset Pipelines - Common configurations
# =============================================================================


def minimal_context() -> CompactionPipeline:
    """Create a pipeline that aggressively minimizes context.

    Removes thinking, truncates outputs, and keeps only recent messages.
    """
    return CompactionPipeline(
        steps=[
            FilterThinking(),
            FilterRetryPrompts(),
            TruncateToolOutputs(max_length=500),
            KeepLastMessages(count=5),
        ]
    )


def balanced_context() -> CompactionPipeline:
    """Create a balanced pipeline for general use.

    Removes thinking, moderately truncates, keeps reasonable history.
    """
    return CompactionPipeline(
        steps=[
            FilterThinking(),
            TruncateToolOutputs(max_length=2000),
            TruncateTextParts(max_length=5000),
            KeepLastMessages(count=15),
        ]
    )


def summarizing_context(model: ModelId | str = "openai:gpt-4o-mini") -> CompactionPipeline:
    """Create a pipeline that summarizes older messages.

    Best for long conversations where context needs to be preserved.
    """
    return CompactionPipeline(
        steps=[
            FilterThinking(),
            TruncateToolOutputs(max_length=1000),
            Summarize(model=model, threshold=20, keep_recent=8),
        ]
    )


# =============================================================================
# Helper Functions
# =============================================================================


async def compact_conversation(
    pipeline: CompactionPipeline,
    conversation: MessageHistory,
) -> tuple[int, int]:
    """Apply a compaction pipeline to a conversation's message history.

    Extracts model messages from ChatMessages, applies the pipeline,
    and rebuilds the conversation history with compacted messages: one per answer that
    keeps a model response, with its text, ID, time, model and usage. Its prompt becomes
    part of it, as in storage. The usage and cost of messages that are gone go to the next
    one that is left, so the session's totals stay.

    Args:
        pipeline: The compaction pipeline to apply
        conversation: The MessageHistory to compact

    Returns:
        Tuple of (original_count, compacted_count) of model messages
    """
    chat_messages = conversation.get_history()
    if not chat_messages:
        return 0, 0
    session_id = chat_messages[-1].session_id

    # Extract ModelRequest/ModelResponse from ChatMessage.messages
    model_messages: list[ModelMessage] = []
    sources: list[int] = []  # Index of the ChatMessage each of them is from
    for index, chat_msg in enumerate(chat_messages):
        model_messages.extend(chat_msg.messages)
        sources.extend([index] * len(chat_msg.messages))

    if not model_messages:
        return 0, 0

    original_count = len(model_messages)
    # Apply the compaction pipeline
    compacted = await pipeline.apply(model_messages)
    if not compacted:  # The caller replaces the stored conversation by the result
        logger.warning("Compaction would leave nothing, keeping the last message")
        compacted = model_messages[-1:]
    new_chat_messages = _rebuild(chat_messages, model_messages, sources, compacted)
    for m in new_chat_messages:
        if m.session_id not in {None, session_id}:
            # Another session's message (recovered into this one) stays stored there
            m.message_id = str(uuid4())
        m.session_id = session_id

    # Update the conversation history
    conversation.set_history(new_chat_messages)

    return original_count, len(compacted)


def _rebuild(
    chat_messages: Sequence[ChatMessage[Any]],
    model_messages: Sequence[ModelMessage],
    sources: Sequence[int],
    compacted: Sequence[ModelMessage],
) -> list[ChatMessage[Any]]:
    """The chat messages for the ``compacted`` model messages.

    Args:
        chat_messages: The conversation before
        model_messages: Its model messages
        sources: Index of the chat message each of them is from
        compacted: What the pipeline made of the model messages
    """
    from agentpool.messaging.messages import TokenCost

    # The agent's name: storage providers with an `agents` filter skip messages without it
    names = (m.name for m in reversed(chat_messages) if m.role == "assistant" and m.name)
    name = next(names, None)
    new_chat_messages: list[ChatMessage[Any]] = []
    # Where each of them was in the history, and whether it is the message from there
    kept: list[tuple[int, bool]] = []
    current_msgs: list[ModelMessage] = []
    position = 0  # In the original model messages: steps keep the order
    source = 0
    for msg in compacted:
        current_msgs.append(msg)
        found = _find_original(msg, model_messages, position)
        if found is not None:
            position, source = found + 1, sources[found]
        if not isinstance(msg, ModelResponse):
            continue
        original = chat_messages[source]
        is_original = found is not None and original.role == "assistant"
        if is_original and kept and kept[-1] == (source, True):
            # A further model response of the same answer
            new_chat_messages[-1].messages.extend(current_msgs)
        else:
            m = _compacted(original if is_original else None, current_msgs, "assistant", name)
            m.timestamp = original.timestamp  # Storage sorts by it
            new_chat_messages.append(m)
            kept.append((source, is_original))
        current_msgs = []

    # Handle any remaining messages (incomplete pair)
    if current_msgs:
        m = _compacted(None, current_msgs, "user", name)
        m.timestamp = chat_messages[source].timestamp
        new_chat_messages.append(m)
        kept.append((len(chat_messages), False))

    # Messages that are gone hand their usage on, so what the session used stays known
    for index, gone in enumerate(chat_messages):
        if not kept or (index, True) in kept or not (gone.usage.has_values() or gone.cost_info):
            continue
        heir = new_chat_messages[
            next((i for i, (place, _) in enumerate(kept) if place >= index), len(kept) - 1)
        ]
        usage = RunUsage()
        usage.incr(heir.usage)
        usage.incr(gone.usage)
        heir.usage = usage
        heir.cost_info = TokenCost.total([heir.cost_info, gone.cost_info])
        heir.model_name = heir.model_name or gone.model_name
    return new_chat_messages


def _compacted(
    original: ChatMessage[Any] | None,
    messages: list[ModelMessage],
    role: MessageRole,
    name: str | None,
) -> ChatMessage[Any]:
    """The message of a compacted conversation for ``messages``: ``original``, or a new one."""
    from agentpool.messaging.messages import ChatMessage

    if original is not None:
        return replace(original, messages=messages, name=original.name or name)
    text = "\n".join(filter(None, map(_extract_text_content, messages[-1:])))
    return ChatMessage(content=text or "[compacted]", role=role, name=name, messages=messages)


def _find_original(msg: ModelMessage, originals: Sequence[ModelMessage], start: int) -> int | None:
    """Index of the message ``msg`` is, or is a changed copy of, from ``start`` on."""
    for index in range(start, len(originals)):
        if originals[index] is msg:
            return index
    match msg:
        case ModelResponse(timestamp=timestamp, provider_response_id=response_id):
            for index in range(start, len(originals)):
                match originals[index]:
                    case ModelResponse() as response if (
                        response.timestamp == timestamp
                        and response.provider_response_id == response_id
                    ):
                        return index
        case ModelRequest(parts=parts):
            ids = {id(part) for part in parts}
            for index in range(start, len(originals)):
                match originals[index]:
                    case ModelRequest() as request if any(id(p) in ids for p in request.parts):
                        return index
    return None


def _sent_text(msg: ModelMessage) -> str:
    """The text of a message and of the tool calls in it, for token counting."""
    calls = [
        f"{part.tool_name} {part.args_as_json_str()}"
        for part in msg.parts
        if isinstance(part, BaseToolCallPart)
    ]
    return "\n".join([_extract_text_content(msg), *calls])


def _extract_text_content(msg: ModelMessage) -> str:
    """Extract text content from a message."""
    parts_text: list[str] = []

    match msg:
        case ModelRequest(parts=parts) | ModelResponse(parts=parts):
            for part in parts:
                match part:
                    case (
                        TextPart(content=content)
                        | ThinkingPart(content=content)
                        | UserPromptPart(content=str() as content)
                        | ToolReturnPart(content=content)
                    ):
                        parts_text.append(str(content))
                    case UserPromptPart(content=list() as content):
                        for item in content:
                            if isinstance(item, str):
                                parts_text.append(item)  # noqa: PERF401

    return "\n".join(parts_text)


def _format_session(messages: Sequence[ModelMessage]) -> str:
    """Format messages as a readable conversation for summarization."""
    lines: list[str] = []

    for msg in messages:
        match msg:
            case ModelRequest(parts=parts):
                for request_part in parts:
                    match request_part:
                        case UserPromptPart(content=content):
                            text = content if isinstance(content, str) else str(content)
                            lines.append(f"User: {text}")
                        case ToolReturnPart(tool_name=name, content=content):
                            lines.append(f"Tool Result ({name}): {content}")
            case ModelResponse(parts=parts):
                for response_part in parts:
                    match response_part:
                        case TextPart(content=content):
                            lines.append(f"Assistant: {content}")

    return "\n\n".join(lines)
