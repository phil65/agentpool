"""Message and context conversion utilities for A2A integration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from llmling_agent.messaging.messages import ChatMessage


if TYPE_CHECKING:
    from a2a.types import Message
    from beeai_sdk.server.context import RunContext

    from llmling_agent.agent.context import AgentContext


def from_a2a_message(message: Message) -> str:
    """Convert A2A Message to a single prompt string.

    Args:
        message: A2A Message to convert

    Returns:
        Combined prompt string
    """
    parts = []

    for part in message.parts:
        # Handle different part types in A2A
        if hasattr(part, "root"):
            if part.root.kind == "text":
                parts.append(part.root.text)
            elif part.root.kind == "file":
                # File parts - could include content or reference
                if hasattr(part.root, "name"):
                    parts.append(f"[File: {part.root.name}]")
            elif hasattr(part.root, "content"):
                # Fallback for any content
                parts.append(str(part.root.content))
        elif hasattr(part, "content"):
            # Legacy format support
            parts.append(str(part.content))

    return "\n".join(parts) if parts else ""


def to_agent_message(chat_msg: ChatMessage[Any]) -> str:
    """Convert ChatMessage to A2A AgentMessage string.

    In A2A, we typically yield AgentMessage(text=content) or just the text.
    This converter formats the content appropriately.

    Args:
        chat_msg: llmling-agent ChatMessage to convert

    Returns:
        Formatted text for AgentMessage
    """
    content = str(chat_msg.content) if chat_msg.content is not None else ""

    # Include role information if it's not a standard user/assistant message
    if chat_msg.role and chat_msg.role not in ("user", "assistant"):
        return f"[{chat_msg.role}]: {content}"

    return content


def to_a2a_context(
    agent_context: AgentContext[Any], run_context: RunContext
) -> dict[str, Any]:
    """Extract relevant context information for A2A compatibility.

    Args:
        agent_context: llmling-agent context
        run_context: A2A RunContext

    Returns:
        Dictionary of context information
    """
    return {
        "context_id": getattr(
            run_context, "context_id", getattr(run_context, "session_id", "default")
        ),
        "agent_name": agent_context.node_name,
        "capabilities": agent_context.capabilities,
        "model_settings": agent_context.model_settings,
        "run_context": run_context,
    }


def from_chat_message_to_framework_message(chat_msg: ChatMessage[Any]) -> Any:
    """Convert ChatMessage to BeeAI framework message format.

    Args:
        chat_msg: llmling-agent ChatMessage

    Returns:
        BeeAI framework message
    """
    # A2A uses simpler message structure
    return {
        "text": str(chat_msg.content) if chat_msg.content is not None else "",
        "role": chat_msg.role,
        "name": chat_msg.name,
    }


def to_chat_message_from_framework_message(
    framework_msg: Any, agent_name: str = "agent"
) -> ChatMessage[str]:
    """Convert BeeAI framework message to ChatMessage.

    Args:
        framework_msg: BeeAI framework message
        agent_name: Name of the agent for metadata

    Returns:
        llmling-agent ChatMessage
    """
    # Handle A2A message format
    if isinstance(framework_msg, dict):
        role = framework_msg.get("role", "user")
        content = framework_msg.get("text", framework_msg.get("content", ""))
    else:
        role = "user"
        content = str(framework_msg)

    return ChatMessage[str](
        content=content,
        role=role,  # type: ignore
        name=agent_name,
    )


def extract_file_content(message: Message) -> list[dict[str, Any]]:
    """Extract file content from A2A message parts.

    Args:
        message: A2A Message with potential file parts

    Returns:
        List of file information dictionaries
    """
    files = []

    for part in message.parts:
        if hasattr(part, "root") and part.root.kind == "file":
            file_info = {
                "name": getattr(part.root, "name", "unknown"),
                "content_type": getattr(part.root, "content_type", "unknown"),
                "size": getattr(part.root, "size", None),
            }

            # Add content if available
            if hasattr(part.root, "content"):
                file_info["content"] = part.root.content
            elif hasattr(part.root, "url"):
                file_info["url"] = part.root.url

            files.append(file_info)

    return files


def format_agent_detail_tools(tools: list[Any]) -> list[dict[str, str]]:
    """Format llmling-agent tools for A2A AgentDetail.

    Args:
        tools: List of llmling tools

    Returns:
        List of AgentDetailTool dictionaries
    """
    formatted_tools = []

    for tool in tools:
        tool_info = {
            "name": getattr(tool, "name", str(tool)),
            "description": getattr(tool, "description", f"Tool: {tool}"),
        }
        formatted_tools.append(tool_info)

    return formatted_tools
