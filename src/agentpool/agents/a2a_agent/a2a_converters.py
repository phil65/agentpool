"""Converters between A2A protocol types and AgentPool types."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from agentpool.agents.events import (
    RunErrorEvent,
    StreamCompleteEvent,
    TextContentItem,
    ToolCallContentItem,
    ToolCallProgressEvent,
)
from agentpool.messaging import ChatMessage


if TYPE_CHECKING:
    from a2a.types import (
        Artifact,
        Message,
        Part,
        Task,
        TaskArtifactUpdateEvent,
        TaskStatusUpdateEvent,
    )

    from agentpool.agents.events import RichAgentStreamEvent


def extract_text_content(parts: list[Part]) -> str:
    """Extract text content from A2A parts.

    Args:
        parts: List of A2A Part objects

    Returns:
        Combined text content from all TextParts
    """
    from a2a.types import TextPart

    texts: list[str] = []
    for part in parts:
        if isinstance(part.root, TextPart):
            texts.append(part.root.text)
    return "\n".join(texts)


def extract_structured_content[T: BaseModel](parts: list[Part], output_type: type[T]) -> T:
    """Extract and deserialize structured content from A2A parts.

    Args:
        parts: List of A2A Part objects
        output_type: Pydantic model type to deserialize to

    Returns:
        Deserialized content as output_type

    Raises:
        ValueError: If no DataPart found and text cannot be parsed
    """
    from a2a.types import DataPart

    # First try to find a DataPart
    for part in parts:
        if isinstance(part.root, DataPart):
            return output_type.model_validate(part.root.data)

    # Fallback: try to parse text as JSON
    text = extract_text_content(parts)
    return output_type.model_validate_json(text)


def convert_parts_to_content_items(parts: list[Part]) -> list[ToolCallContentItem]:
    """Convert A2A Parts to AgentPool content items.

    Args:
        parts: List of A2A Part objects

    Returns:
        List of ToolCallContentItem for rich display
    """
    from a2a.types import DataPart, FilePart, TextPart

    items: list[ToolCallContentItem] = []
    for part in parts:
        match part.root:
            case TextPart(text=text):
                items.append(TextContentItem(text=text))
            case FilePart() as file_part:
                # Represent file as text with metadata
                name = file_part.name or "unnamed"
                mime = file_part.mime_type or "application/octet-stream"
                items.append(TextContentItem(text=f"[File: {name} ({mime})]"))
            case DataPart(data=data):
                # Serialize structured data for display
                items.append(TextContentItem(text=json.dumps(data, indent=2)))
    return items


def convert_artifact_to_content_items(artifact: Artifact) -> list[ToolCallContentItem]:
    """Convert A2A Artifact to AgentPool content items.

    Args:
        artifact: A2A Artifact object

    Returns:
        List of ToolCallContentItem for rich display
    """
    items: list[ToolCallContentItem] = []

    # Add artifact header if named
    if artifact.name:
        header = f"[Artifact: {artifact.name}]"
        if artifact.description:
            header += f" - {artifact.description}"
        items.append(TextContentItem(text=header))

    # Convert parts
    items.extend(convert_parts_to_content_items(artifact.parts))
    return items


def convert_a2a_message[TResult](
    message: Message,
    output_type: type[TResult],
    context_id: str,
) -> ChatMessage[TResult]:
    """Convert A2A Message to AgentPool ChatMessage.

    Args:
        message: A2A Message object
        output_type: Expected output type (str or BaseModel subclass)
        context_id: Conversation context ID

    Returns:
        AgentPool ChatMessage with appropriate content type
    """
    # Extract content based on output_type
    if output_type is str:
        content = extract_text_content(message.parts)
    else:
        content = extract_structured_content(message.parts, output_type)  # type: ignore[type-var]

    return ChatMessage(
        content=content,
        role="assistant",
        message_id=message.message_id,
        conversation_id=context_id,
    )


def _extract_status_message(status: Any) -> str | None:
    """Extract text message from TaskStatus.

    TaskStatus.message is a Message object, not a string.
    We extract text from the message parts if available.
    """
    if status.message is None:
        return None
    # status.message is a Message object with parts
    return extract_text_content(status.message.parts)


def convert_task_status_to_event(
    update: TaskStatusUpdateEvent,
    agent_name: str,
    run_id: str,
) -> RichAgentStreamEvent[Any] | None:
    """Convert A2A TaskStatusUpdateEvent to AgentPool event.

    Args:
        update: A2A status update event
        agent_name: Name of the agent
        run_id: Current run ID

    Returns:
        AgentPool event or None if state should be handled differently
    """
    from a2a.types import TaskState

    state = update.status.state
    status_message = _extract_status_message(update.status)

    match state:
        case TaskState.working:
            return ToolCallProgressEvent(
                tool_call_id=run_id,
                status="in_progress",
                title=status_message or "Working...",
                message=status_message,
            )
        case TaskState.failed:
            return RunErrorEvent(
                message=status_message or "Task failed",
                run_id=run_id,
                agent_name=agent_name,
            )
        case TaskState.completed:
            # Completion is handled via final Message, not status update
            return None
        case TaskState.input_required | TaskState.auth_required:
            # These are handled specially in the agent, not converted to events
            return None
        case TaskState.submitted:
            return ToolCallProgressEvent(
                tool_call_id=run_id,
                status="pending",
                title="Task submitted",
            )
        case TaskState.canceled:
            return RunErrorEvent(
                message="Task was canceled",
                run_id=run_id,
                agent_name=agent_name,
            )
        case TaskState.rejected:
            return RunErrorEvent(
                message=status_message or "Task was rejected",
                run_id=run_id,
                agent_name=agent_name,
            )
        case _:
            # Unknown state - emit as progress
            return ToolCallProgressEvent(
                tool_call_id=run_id,
                status="in_progress",
                title=f"State: {state}",
                message=status_message,
            )


def convert_artifact_update_to_event(
    update: TaskArtifactUpdateEvent,
    run_id: str,
) -> ToolCallProgressEvent:
    """Convert A2A TaskArtifactUpdateEvent to AgentPool event.

    Args:
        update: A2A artifact update event
        run_id: Current run ID

    Returns:
        ToolCallProgressEvent with artifact content
    """
    items = convert_artifact_to_content_items(update.artifact)
    title = f"Artifact: {update.artifact.name}" if update.artifact.name else "Artifact update"

    return ToolCallProgressEvent(
        tool_call_id=run_id,
        status="in_progress",
        title=title,
        items=items,
        replace_content=not update.append,  # Replace if not appending
    )


def convert_a2a_event[TResult](
    event: Task | Message | TaskStatusUpdateEvent | TaskArtifactUpdateEvent,
    agent_name: str,
    run_id: str,
    context_id: str,
    output_type: type[TResult] = str,  # type: ignore[assignment]
) -> RichAgentStreamEvent[TResult] | None:
    """Convert any A2A event to AgentPool event.

    Args:
        event: A2A event (Task, Message, or update event)
        agent_name: Name of the agent
        run_id: Current run ID
        context_id: Conversation context ID
        output_type: Expected output type for messages

    Returns:
        AgentPool event or None if event should be skipped
    """
    from a2a.types import Message, Task, TaskArtifactUpdateEvent, TaskStatusUpdateEvent

    match event:
        case Task():
            # Initial task creation - emit RunStartedEvent
            # Note: This is typically handled separately at the start of run_stream
            return None

        case Message() as msg:
            # Final response message
            chat_message = convert_a2a_message(msg, output_type, context_id)
            return StreamCompleteEvent(message=chat_message)

        case TaskStatusUpdateEvent() as update:
            return convert_task_status_to_event(update, agent_name, run_id)

        case TaskArtifactUpdateEvent() as update:
            return convert_artifact_update_to_event(update, run_id)

        case _:
            return None
