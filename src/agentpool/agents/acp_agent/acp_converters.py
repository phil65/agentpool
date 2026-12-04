"""ACP to native event converters.

This module provides conversion from ACP session updates to native agentpool
streaming events, enabling ACPAgent to yield the same event types as native agents.

This is the reverse of the conversion done in acp_server/session.py handle_event().

Also provides ACPMessageAccumulator for converting ACP notification streams
into ChatMessage objects (the reverse of replaying).
"""

import base64
from collections.abc import Sequence
from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Any, Literal, assert_never, overload
from uuid import uuid4

from aclientp.schema import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    AudioContentBlock,
    BlobResourceContents,
    BooleanSessionConfigOption,
    CompactionUpdate,
    ContentToolCallContent,
    EmbeddedResourceContentBlock,
    FileEditToolCallContent,
    ImageContentBlock,
    Notice,
    PromptSuggestionsUpdate,
    ResourceContentBlock,
    SessionConfigSelectOption,
    TerminalToolCallContent,
    TextContentBlock,
    TextResourceContents,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    UserMessageChunk,
)
from pydantic_ai import (
    AudioUrl,
    BinaryContent,
    BinaryImage,
    CachePoint,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CompactionPart,
    DocumentUrl,
    FilePart,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelRequest,
    ModelResponse,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryFeedbackPart,
    RetryPromptPart,  # ty: ignore[deprecated]
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
)

from agentpool.acp_utils import generate_tool_title, infer_tool_kind, to_acp_content_blocks
from agentpool.agents.events import (
    CompactionEvent,
    DiffContentItem,
    LocationContentItem,
    NoticeEvent,
    PartDeltaEvent,
    PlanUpdateEvent,
    PromptSuggestionEvent,
    TerminalContentItem,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)
from agentpool.agents.staged_content import is_injected
from agentpool.utils.pydantic_ai_helpers import safe_args_as_dict


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from aclientp.schema import (
        AuthStatusResponse,
        ContentBlock,
        HttpMcpServer,
        McpServer,
        SessionConfigOption,
        SessionModeState,
        SessionUpdate,
        SseMcpServer,
        StdioMcpServer,
        StopReason,
        ToolCallContent,
    )
    from pydantic_ai import FinishReason, ModelMessage, ModelResponsePart, UserContent

    from agentpool.agents.auth import AuthStatus
    from agentpool.agents.events import RichAgentStreamEvent, ToolCallContentItem
    from agentpool.agents.modes import ModeCategory, ModeInfo
    from agentpool.messaging.messages import ChatMessage
    from agentpool_config.mcp_server import (
        MCPServerConfig,
        SSEMCPServerConfig,
        StdioMCPServerConfig,
        StreamableHTTPMCPServerConfig,
    )

STOP_REASON_MAP: dict[StopReason, FinishReason] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "max_turn_requests": "length",
    "refusal": "content_filter",
    "cancelled": "error",
}


def model_messages_to_session_updates(
    messages: Sequence[ModelMessage],
) -> Iterator[SessionUpdate]:
    """Convert pydantic-ai ModelMessages to ACP SessionUpdate objects.

    This is a pure conversion function with no I/O. It yields one or more
    SessionUpdate instances for each message part.

    Args:
        messages: Sequence of pydantic-ai model messages to convert.

    Yields:
        SessionUpdate instances ready to be sent via a client.
    """
    tool_call_inputs: dict[str, dict[str, Any]] = {}
    ids = _TurnMessageIds()
    for message in messages:
        if _starts_turn(message):  # As a live turn does: its own message ids
            ids = _TurnMessageIds()
        for update in _message_updates(message, tool_call_inputs):
            yield ids.assign(update)


@dataclass
class _TurnMessageIds:
    """The message ids of one replayed turn: one for its user, agent and thought text.

    Clients coalesce chunks by message id, so turns sharing one would merge.
    """

    user: str = field(default_factory=lambda: str(uuid4()))
    agent: str = field(default_factory=lambda: str(uuid4()))
    thought: str = field(default_factory=lambda: str(uuid4()))

    def assign(self, update: SessionUpdate) -> SessionUpdate:
        """``update`` with its turn's message id, if it is a message chunk without one."""
        match update:
            case UserMessageChunk(message_id=None):
                return update.model_copy(update={"message_id": self.user})
            case AgentMessageChunk(message_id=None):
                return update.model_copy(update={"message_id": self.agent})
            case AgentThoughtChunk(message_id=None):
                return update.model_copy(update={"message_id": self.thought})
            case _:
                return update


def _returns_tools(message: ModelMessage) -> bool:
    return any(isinstance(part, ToolReturnPart | NativeToolReturnPart) for part in message.parts)


def _starts_turn(message: ModelMessage) -> bool:
    """Whether ``message`` is a user's prompt (not tool results the turn goes on with)."""
    if not isinstance(message, ModelRequest) or _returns_tools(message):
        return False
    return any(isinstance(part, UserPromptPart) for part in message.parts)


def _message_updates(
    message: ModelMessage, tool_call_inputs: dict[str, dict[str, Any]]
) -> Iterator[SessionUpdate]:
    """The session updates of one message's parts."""
    # A user prompt next to tool returns is the tools' content (pydantic-ai's
    # ``ToolReturn.content``), with the messages the user sent mid-turn in it
    returns_tools = _returns_tools(message)
    for part in message.parts:
        match part:
            case UserPromptPart(content=content) if returns_tools:
                items = [content] if isinstance(content, str) else content
                for text in _steered_messages(items):
                    yield UserMessageChunk.text(text=text)

            case UserPromptPart(content=str(content)) if is_injected(content):
                pass
            case TextPart(content=content):
                yield AgentMessageChunk.text(text=content)

            case ThinkingPart(content=content):
                yield AgentThoughtChunk.text(text=content)

            case (
                ToolCallPart(tool_call_id=tool_call_id, tool_name=tool_name)
                | NativeToolCallPart(tool_call_id=tool_call_id, tool_name=tool_name)
            ):
                tool_input = safe_args_as_dict(part)
                tool_call_inputs[tool_call_id] = tool_input
                title = generate_tool_title(tool_name, tool_input)
                yield ToolCallStart(
                    tool_call_id=tool_call_id,
                    status="pending",
                    title=title,
                    kind=infer_tool_kind(tool_name),
                    raw_input=tool_input,
                )

            case FilePart(content=content) if content.is_image:
                yield AgentMessageChunk.image(
                    data=content.data,
                    mime_type=content.media_type,
                )
            case FilePart(content=content) if content.is_audio:
                yield AgentMessageChunk.audio(
                    data=content.data,
                    mime_type=content.media_type,
                )
            case FilePart():
                pass

            case UserPromptPart(content=str(content)):
                yield UserMessageChunk.text(text=content)

            case UserPromptPart(content=content):
                # Without the context agentpool added (rules, staged content)
                user_items = [c for c in content if not is_injected(c)]
                yield from _user_content_to_updates(user_items)

            case (
                ToolReturnPart(content=content, tool_name=tool_name, tool_call_id=tool_call_id)
                | NativeToolReturnPart(
                    content=content, tool_name=tool_name, tool_call_id=tool_call_id
                )
            ):
                converted = to_acp_content_blocks(content)
                tool_input = tool_call_inputs.get(tool_call_id, {})
                acp_content = [ContentToolCallContent(content=block) for block in converted]
                locations = [
                    ToolCallLocation(path=value)
                    for key, value in tool_input.items()
                    if key in {"path", "file_path", "filepath"} and isinstance(value, str)
                ]
                title = generate_tool_title(tool_name, tool_input)
                yield ToolCallProgress(
                    tool_call_id=tool_call_id,
                    title=title,
                    status="completed",
                    locations=locations or None,
                    content=acp_content or None,
                    raw_output=converted,
                )
                tool_call_inputs.pop(tool_call_id, None)

            case (
                SystemPromptPart()
                | RetryFeedbackPart()
                | CompactionPart()
                | SpeechPart()
                | ToolAvailabilityDeltaPart()
                | CapabilityLoadDeltaPart()
                | ModelSettingsDeltaPart()
                | InstructionDeltaPart()
                | InstructionBaselinePart()
                | CapabilityPart()  # What a capability tells the model
                # deprecated; only kept in the union for typing
                | RetryPromptPart()  # ty: ignore[deprecated]
            ):
                pass
            case _ as unreachable:
                assert_never(unreachable)


_STEERED = re.compile(r"<injected-context>\n(.*?)\n</injected-context>", re.DOTALL)
"""A message the user sent during a turn, as tool content (``PromptInjectionManager``)."""


def _steered_messages(items: Sequence[UserContent]) -> Iterator[str]:
    """The user's mid-turn messages in tool-return content (the rest is the tools')."""
    for item in items:
        match item:
            case str(text) | TextContent(content=text):
                yield from _STEERED.findall(text)
            case _:
                pass


def _user_content_to_updates(content: Sequence[UserContent]) -> Iterator[SessionUpdate]:
    """Convert multi-modal user content to ACP session updates."""
    converted_content = to_acp_content_blocks(content)
    for block in converted_content:
        match block:
            case TextContentBlock(text=text):
                yield UserMessageChunk.text(text=text)
            case ImageContentBlock(annotations=annots) as img_block:
                yield UserMessageChunk.image(
                    data=img_block.data,
                    mime_type=img_block.mime_type,
                    uri=img_block.uri,
                    audience=annots.audience if annots else None,
                    last_modified=annots.last_modified if annots else None,
                    priority=annots.priority if annots else None,
                )
            case AudioContentBlock(annotations=annots) as audio_block:
                yield UserMessageChunk.audio(
                    data=audio_block.data,
                    mime_type=audio_block.mime_type,
                    audience=annots.audience if annots else None,
                    last_modified=annots.last_modified if annots else None,
                    priority=annots.priority if annots else None,
                )
            case ResourceContentBlock(annotations=annots) as resource_block:
                yield UserMessageChunk.resource(
                    uri=resource_block.uri,
                    name=resource_block.name,
                    description=resource_block.description,
                    mime_type=resource_block.mime_type,
                    size=resource_block.size,
                    title=resource_block.title,
                    audience=annots.audience if annots else None,
                    last_modified=annots.last_modified if annots else None,
                    priority=annots.priority if annots else None,
                )
            case EmbeddedResourceContentBlock(resource=resource):
                match resource:
                    case TextResourceContents(text=text, uri=uri, mime_type=mime_type):
                        yield UserMessageChunk.embedded_text_resource(
                            text=text, uri=uri or "", mime_type=mime_type
                        )
                    case BlobResourceContents(blob=blob, uri=uri, mime_type=mime_type):
                        yield UserMessageChunk.embedded_blob_resource(
                            data=blob, uri=uri or "", mime_type=mime_type
                        )
                    case _ as unreachable:
                        assert_never(unreachable)
            case _ as unreachable:
                assert_never(unreachable)


def _to_native_category(
    category: str | None,
) -> Literal["mode", "model", "thought_level", "other"]:
    match category:
        case "mode" | "model" | "thought_level":
            return category
        case _:
            return "other"


def _boolean_category(option: BooleanSessionConfigOption) -> ModeCategory:
    """A boolean option as a category with the values ``"true"`` and ``"false"``."""
    from agentpool.agents.modes import ModeCategory, ModeInfo

    modes = [
        ModeInfo(value=str(flag).lower(), name=name, category_id=option.id)
        for flag, name in ((True, "On"), (False, "Off"))
    ]
    return ModeCategory(
        id=option.id,
        name=option.name,
        available_modes=modes,
        current_mode_id=str(option.current_value).lower(),
        category=_to_native_category(option.category),
    )


def to_native_modes(
    config_options: list[SessionConfigOption],
    available_modes: SessionModeState | None,
) -> list[ModeCategory]:
    from agentpool.agents.modes import ModeCategory, ModeInfo

    categories: list[ModeCategory] = []

    if config_options:
        for config_opt in config_options:
            if isinstance(config_opt, BooleanSessionConfigOption):
                categories.append(_boolean_category(config_opt))
                continue
            # Extract options from the config (ungrouped or grouped)
            mode_infos: list[ModeInfo] = []
            for i in config_opt.options:
                opts = [i] if isinstance(i, SessionConfigSelectOption) else i.options
                mode_infos.extend(
                    ModeInfo(
                        value=sub_opt.value,
                        name=sub_opt.name,
                        description=sub_opt.description or "",
                        category_id=config_opt.id,
                    )
                    for sub_opt in opts
                )

            categories.append(
                ModeCategory(
                    id=config_opt.id,
                    name=config_opt.name,
                    available_modes=mode_infos,
                    current_mode_id=str(config_opt.current_value),
                    category=_to_native_category(config_opt.category),
                )
            )
        return categories

    # Legacy: Convert ACP SessionModeState to ModeCategory
    if available_modes:
        modes = [
            ModeInfo(
                value=m.id,
                name=m.name,
                description=m.description or "",
                category_id="mode",
            )
            for m in available_modes.available_modes
        ]
        categories.append(
            ModeCategory(
                id="mode",
                name="Mode",
                available_modes=modes,
                current_mode_id=available_modes.current_mode_id,
                category="mode",
            )
        )

    return categories


def to_finish_reason(stop_reason: StopReason) -> FinishReason:
    return STOP_REASON_MAP.get(stop_reason, "stop")


def convert_acp_locations(
    locations: Sequence[ToolCallLocation] | None,
) -> list[LocationContentItem]:
    """Convert ACP ToolCallLocation list to native LocationContentItem list."""
    return [LocationContentItem(path=loc.path, line=loc.line or 0) for loc in locations or []]


def convert_acp_content(content: Sequence[ToolCallContent] | None) -> list[ToolCallContentItem]:
    """Convert ACP ToolCallContent list to native ToolCallContentItem list."""
    if not content:
        return []

    result: list[ToolCallContentItem] = []
    for item in content:
        match item:
            case TerminalToolCallContent(terminal_id=terminal_id):
                result.append(TerminalContentItem(terminal_id=terminal_id))
            case FileEditToolCallContent(path=path, old_text=old_text, new_text=new_text):
                result.append(DiffContentItem(path=path, old_text=old_text, new_text=new_text))
            case ContentToolCallContent(content=TextContentBlock(text=text)):
                from agentpool.agents.events import TextContentItem

                result.append(TextContentItem(text=text))
    return result


def convert_to_acp_content(prompts: Sequence[UserContent]) -> list[ContentBlock]:
    """Convert pydantic-ai UserContent to ACP ContentBlock format.

    Handles text, images, audio, video, and document content types.

    Args:
        prompts: pydantic-ai UserContent items

    Returns:
        List of ACP ContentBlock items
    """
    content_blocks: list[ContentBlock] = []

    for item in prompts:
        match item:
            case str(text) | TextContent(content=text):
                content_blocks.append(TextContentBlock(text=text))

            case BinaryImage(data=data, media_type=media_type):
                encoded = base64.b64encode(data).decode("utf-8")
                content_blocks.append(ImageContentBlock(data=encoded, mime_type=media_type))

            case BinaryContent(data=data, media_type=typ):
                encoded = base64.b64encode(data).decode()
                # Handle different media types
                if item.is_image:
                    content_blocks.append(ImageContentBlock(data=encoded, mime_type=typ))
                elif item.is_audio:
                    content_blocks.append(AudioContentBlock(data=encoded, mime_type=typ))
                elif item.is_document:
                    uri = f"data:application/pdf;base64,{encoded[:50]}..."
                    blob_resource = BlobResourceContents(blob=encoded, mime_type=typ, uri=uri)
                    content_blocks.append(EmbeddedResourceContentBlock(resource=blob_resource))
                else:
                    # Generic binary as embedded resource
                    uri = f"data:{typ or 'application/octet-stream'};base64,..."
                    blob_resource = BlobResourceContents(blob=encoded, mime_type=typ, uri=uri)
                    content_blocks.append(EmbeddedResourceContentBlock(resource=blob_resource))

            case (
                AudioUrl(url=url, media_type=typ)
                | DocumentUrl(url=url, media_type=typ)
                | VideoUrl(url=url, media_type=typ)
                | ImageUrl(url=url, media_type=typ)
                # FileUrl(url=url, media_type=typ)
            ):
                name = type(item).__name__.removesuffix("Url")
                content_blocks.append(ResourceContentBlock(uri=url, name=name, mime_type=typ))

            case CachePoint() | UploadedFile():
                pass

            case _ as unreachable:
                assert_never(unreachable)

    return content_blocks


def acp_to_native_auth_status(response: AuthStatusResponse) -> AuthStatus:
    from agentpool.agents.auth import AuthAccount, AuthStatus

    accounts = [
        AuthAccount(
            label=a.label,
            description=a.description,
            active=a.active,
            name=a.name,
            email=a.email,
            organization=a.organization,
        )
        for a in response.accounts
    ]
    match response.state:
        case "authenticated" | "unauthenticated" | "not_required" | "unknown" as state:
            return AuthStatus(state=state, accounts=accounts)
        case _:
            return AuthStatus(state="unknown", accounts=accounts)


def _suggestion_to_text(blocks: Sequence[ContentBlock]) -> str:
    parts: list[str] = []
    for block in blocks:
        match block:
            case TextContentBlock(text=text):
                parts.append(text)
            case ResourceContentBlock(uri=uri, name=name, title=title):
                # TODO: pydantic_ai_helpers.format_uri_as_link uses the `[@name](uri)` mention
                # style; consider aligning.
                parts.append(f"[{title or name}]({uri})")
    return "".join(parts)


def acp_to_native_event(  # noqa: PLR0911
    update: SessionUpdate, session_id: str
) -> RichAgentStreamEvent[Any] | None:
    """Convert ACP session update to native streaming event.

    Args:
        update: ACP SessionUpdate from session/update notification
        session_id: Session ID to attach to session-scoped events

    Returns:
        Corresponding native event, or None if no mapping exists
    """
    match update:
        # Text message chunks -> PartDeltaEvent with TextPartDelta
        case AgentMessageChunk(content=TextContentBlock(text=text)):
            return PartDeltaEvent.text(index=0, content=text)

        # Thought chunks -> PartDeltaEvent with ThinkingPartDelta
        case AgentThoughtChunk(content=TextContentBlock(text=text)):
            return PartDeltaEvent.thinking(index=0, content=text)

        # User message echo - usually ignored
        case UserMessageChunk():
            return None

        # Tool call start -> ToolCallStartEvent
        case ToolCallStart(
            tool_call_id=tool_call_id,
            title=title,
            kind=kind,
            content=content,
            locations=locations,
            raw_input=raw_input,
        ):
            return ToolCallStartEvent(
                tool_call_id=tool_call_id,
                tool_name=title,  # ACP uses title, not separate tool_name
                title=title,
                kind=kind or "other",
                content=convert_acp_content(list(content) if content else None),
                locations=convert_acp_locations(list(locations) if locations else None),
                raw_input=raw_input or {},
            )

        # Tool call progress -> ToolCallProgressEvent or ToolCallCompleteEvent
        case ToolCallProgress(
            tool_call_id=tool_call_id,
            status=status,
            title=title,
            content=content,
            raw_output=raw_output,
        ):
            # Terminal states end the tool call (ToolCallCompleteEvent, also for metadata)
            if status in {"completed", "failed"}:
                output = str(raw_output) if raw_output else ""
                return ToolCallCompleteEvent(
                    tool_call_id=tool_call_id,
                    tool_name=title or "unknown",
                    tool_input={},  # ACP doesn't provide input in progress updates
                    tool_result=output,
                    agent_name="",  # Will be set by agent
                    message_id="",
                    error=(output or "Tool call failed") if status == "failed" else None,
                )
            # Otherwise return progress event
            return ToolCallProgressEvent(
                tool_call_id=tool_call_id,
                status=status or "in_progress",
                title=title,
                items=convert_acp_content(list(content) if content else None),
                message=str(raw_output) if raw_output else None,
            )

        # Plan update -> PlanUpdateEvent
        case AgentPlanUpdate(entries=entries):
            from agentpool.utils.todos import PlanEntry

            native_entries = [
                PlanEntry(content=e.content, priority=e.priority, status=e.status) for e in entries
            ]
            return PlanUpdateEvent(entries=native_entries)

        case PromptSuggestionsUpdate(suggestions=suggestions):
            # Resource links are inlined as markdown so the suggestion keeps its referent.
            # Lossless proxying would need PromptSuggestionEvent to carry rich content
            # (e.g. list[list[UserContent]]) and the ACP server to filter image/audio/resource
            # blocks by the client's PromptSuggestionsCapabilities.
            texts = [text for s in suggestions if (text := _suggestion_to_text(s.prompt))]
            return PromptSuggestionEvent(suggestions=texts)

        case CompactionUpdate(status="in_progress"):
            return CompactionEvent(session_id=session_id, phase="starting")

        case CompactionUpdate(status="completed"):
            return CompactionEvent(session_id=session_id, phase="completed")

        case CompactionUpdate(status="failed" | "cancelled", error=error):
            return CompactionEvent(session_id=session_id, phase="failed", error=error)

        case Notice(
            severity="info" | "warning" | "error" as severity,
            title=title,
            description=description,
        ):
            return NoticeEvent(severity=severity, title=title, description=description)

        case Notice(title=title, description=description):
            return NoticeEvent(title=title, description=description)

        case _:
            return None


@overload
def mcp_config_to_acp(config: StdioMCPServerConfig) -> StdioMcpServer: ...


@overload
def mcp_config_to_acp(config: SSEMCPServerConfig) -> SseMcpServer: ...


@overload
def mcp_config_to_acp(config: StreamableHTTPMCPServerConfig) -> HttpMcpServer: ...


@overload
def mcp_config_to_acp(config: MCPServerConfig) -> McpServer: ...


def mcp_config_to_acp(config: MCPServerConfig) -> McpServer:
    """Convert native MCPServerConfig to ACP McpServer format.

    If the config has tool filtering (enabled_tools or disabled_tools),
    the server is wrapped with mcp-filter proxy to apply the filtering.

    Args:
        config: agentpool MCP server configuration

    Returns:
        ACP-compatible McpServer instance, or None if conversion not possible
    """
    from aclientp.schema.common import EnvVariable
    from aclientp.schema.mcp import HttpMcpServer, SseMcpServer, StdioMcpServer

    from agentpool_config.mcp_server import (
        SSEMCPServerConfig,
        StdioMCPServerConfig,
        StreamableHTTPMCPServerConfig,
    )

    # If filtering is configured, wrap with mcp-filter first
    if config.needs_tool_filtering():
        config = config.wrap_with_mcp_filter()

    match config:
        case StdioMCPServerConfig(command=command, args=args):
            envs = [EnvVariable(name=k, value=v) for k, v in config.get_env_vars().items()]
            args = list(args) if args else []
            return StdioMcpServer(name=config.name or command, command=command, args=args, env=envs)

        case SSEMCPServerConfig(url=url):
            return SseMcpServer(name=config.name or str(url), url=url, headers=[])

        case StreamableHTTPMCPServerConfig(url=url):
            return HttpMcpServer(name=config.name or str(url), url=url)

        case _ as unreachable:
            assert_never(unreachable)


# ============================================================================
# ACP Notifications → ChatMessages Converter
# ============================================================================


@dataclass
class _PendingToolCall:
    """Tracks a tool call from start to completion."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    result: Any = None
    completed: bool = False


@dataclass
class ACPMessageAccumulator:
    """Accumulates ACP session notifications into ChatMessage objects.

    This is the reverse of ACPEventConverter - instead of converting native events
    to ACP notifications for "replaying", this converts ACP notifications back
    into ChatMessage objects.

    The accumulator processes a stream of notifications and groups them by role:
    - UserMessageChunk → accumulates into ChatMessage with role="user"
    - Everything else → accumulates into ChatMessage with role="assistant"

    Message boundaries occur when the role switches.

    Example:
        ```python
        accumulator = ACPMessageAccumulator()
        for notification in acp_notifications:
            accumulator.process(notification.update)
        messages = accumulator.finalize()
        ```
    """

    session_id: str | None = None
    """Optional session ID for generated messages."""

    agent_name: str | None = None
    """Optional agent name for generated messages."""

    model_name: str | None = None
    """Optional model name for generated messages."""

    # Internal state
    _current_role: Literal["user", "assistant"] | None = field(default=None, repr=False)
    """Current role being accumulated."""

    _text_buffer: list[str] = field(default_factory=list, repr=False)
    """Accumulated text content."""

    _thinking_buffer: list[str] = field(default_factory=list, repr=False)
    """Accumulated thinking content."""

    _pending_tool_calls: dict[str, _PendingToolCall] = field(default_factory=dict, repr=False)
    """Tool calls in progress, keyed by tool_call_id."""

    _completed_tool_calls: list[_PendingToolCall] = field(default_factory=list, repr=False)
    """Tool calls that have completed."""

    _messages: list[ChatMessage[str]] = field(default_factory=list, repr=False)
    """Accumulated messages."""

    _last_parent_id: str | None = field(default=None, repr=False)
    """Parent ID for linking messages."""

    def reset(self) -> None:
        """Reset accumulator state for a new conversation."""
        self._current_role = None
        self._text_buffer.clear()
        self._thinking_buffer.clear()
        self._pending_tool_calls.clear()
        self._completed_tool_calls.clear()
        self._messages.clear()
        self._last_parent_id = None

    def _finalize_current_message(self) -> None:
        """Finalize the current message and add it to the messages list."""
        from agentpool.messaging.messages import ChatMessage

        if self._current_role is None:
            return
        message_id = str(uuid4())
        if self._current_role == "user":
            # Build user message
            content = "".join(self._text_buffer)
            parts: list[UserPromptPart] = [UserPromptPart(content=content)]
            model_message = ModelRequest(parts=parts, run_id=message_id)

            msg: ChatMessage[str] = ChatMessage(
                content=content,
                role="user",
                message_id=message_id,
                session_id=self.session_id,
                parent_id=self._last_parent_id,
                messages=[model_message],
                name=None,
            )
        else:
            # Build assistant message with proper parts
            # Structure: ModelResponse(ToolCallPart) -> ModelRequest(ToolReturnPart)
            #         -> ModelResponse(TextPart)
            all_messages: list[ModelMessage] = []
            response_parts: list[ModelResponsePart] = []
            # Add thinking part if present
            if self._thinking_buffer:
                thinking_content = "".join(self._thinking_buffer)
                response_parts.append(ThinkingPart(content=thinking_content))

            # Process completed tool calls - each creates a response + request pair
            for tc in self._completed_tool_calls:
                # First, a ModelResponse with the ToolCallPart
                call_part = ToolCallPart(
                    tool_name=tc.tool_name,
                    args=tc.args,
                    tool_call_id=tc.tool_call_id,
                )
                tool_call_response = ModelResponse(parts=[call_part], model_name=self.model_name)
                all_messages.append(tool_call_response)
                # Then, a ModelRequest with the ToolReturnPart
                return_part = ToolReturnPart(
                    tool_name=tc.tool_name,
                    content=tc.result if tc.result is not None else "",
                    tool_call_id=tc.tool_call_id,
                )
                tool_return_request = ModelRequest(parts=[return_part])
                all_messages.append(tool_return_request)

            # Add pending (incomplete) tool calls to response parts
            response_parts.extend(
                ToolCallPart(
                    tool_name=tc.tool_name,
                    args=tc.args,
                    tool_call_id=tc.tool_call_id,
                )
                for tc in self._pending_tool_calls.values()
            )

            # Add text part if present
            if self._text_buffer:
                text_content = "".join(self._text_buffer)
                response_parts.append(TextPart(content=text_content))

            # Add final response with text/thinking/pending tool calls
            if response_parts:
                final_response = ModelResponse(
                    parts=response_parts,
                    model_name=self.model_name,
                    run_id=message_id,
                )
                all_messages.append(final_response)

            msg = ChatMessage(
                content="".join(self._text_buffer),
                role="assistant",
                message_id=message_id,
                session_id=self.session_id,
                parent_id=self._last_parent_id,
                messages=all_messages,
                name=self.agent_name,
                model_name=self.model_name,
            )

        self._messages.append(msg)
        self._last_parent_id = message_id
        # Clear buffers for next message
        self._text_buffer.clear()
        self._thinking_buffer.clear()
        self._pending_tool_calls.clear()
        self._completed_tool_calls.clear()
        self._current_role = None

    def _switch_role(self, new_role: Literal["user", "assistant"]) -> None:
        """Switch to a new role, finalizing the current message if needed."""
        if self._current_role is not None and self._current_role != new_role:
            self._finalize_current_message()
        self._current_role = new_role

    def process(self, update: SessionUpdate) -> None:
        """Process a single ACP session update."""
        match update:
            # User message chunks → switch to user role
            case UserMessageChunk(content=content_block):
                self._switch_role("user")
                if isinstance(content_block, TextContentBlock):
                    self._text_buffer.append(content_block.text)

            # Agent message chunks → switch to assistant role
            case AgentMessageChunk(content=content_block):
                self._switch_role("assistant")
                if isinstance(content_block, TextContentBlock):
                    self._text_buffer.append(content_block.text)

            # Agent thought chunks → assistant role thinking
            case AgentThoughtChunk(content=content_block):
                self._switch_role("assistant")
                if isinstance(content_block, TextContentBlock):
                    self._thinking_buffer.append(content_block.text)

            # Tool call start → track pending tool call
            case ToolCallStart(tool_call_id=tool_call_id, title=title, raw_input=raw_input):
                self._switch_role("assistant")
                self._pending_tool_calls[tool_call_id] = _PendingToolCall(
                    tool_call_id=tool_call_id,
                    tool_name=title,
                    args=raw_input if isinstance(raw_input, dict) else {},
                )

            # Tool call progress → update or complete tool call
            case ToolCallProgress(tool_call_id=tool_call_id, status=status, raw_output=raw_output):
                self._switch_role("assistant")
                if tool_call_id in self._pending_tool_calls:
                    tc = self._pending_tool_calls[tool_call_id]
                    if raw_output is not None:
                        tc.result = raw_output
                    if status == "completed":
                        tc.completed = True
                        self._completed_tool_calls.append(tc)
                        del self._pending_tool_calls[tool_call_id]

            # Plan updates, mode updates, etc. - just ensure assistant role
            case AgentPlanUpdate() | _:
                if self._current_role is None:
                    self._current_role = "assistant"

    def finalize(self) -> list[ChatMessage[str]]:
        """Finalize accumulation and return all messages.

        This should be called after all notifications have been processed.
        It finalizes any pending message and returns the complete list.

        Returns:
            List of ChatMessage objects accumulated from the notifications
        """
        self._finalize_current_message()
        return list(self._messages)


def acp_notifications_to_messages(
    notifications: Iterable[SessionUpdate],
    *,
    session_id: str | None = None,
    agent_name: str | None = None,
    model_name: str | None = None,
) -> list[ChatMessage[str]]:
    """Convert a sequence of ACP notifications to ChatMessage objects.

    Convenience function that creates an accumulator, processes all notifications,
    and returns the finalized messages.

    Args:
        notifications: Iterable of SessionNotification or SessionUpdate objects
        session_id: Optional session ID for generated messages
        agent_name: Optional agent name for generated messages
        model_name: Optional model name for generated messages

    Returns:
        List of ChatMessage objects

    Example:
        ```python
        # From a list of notifications
        messages = acp_notifications_to_messages(notifications)

        # With metadata
        messages = acp_notifications_to_messages(
            notifications,
            session_id="conv-123",
            agent_name="goose",
            model_name="claude-3-opus",
        )
        ```
    """
    accumulator = ACPMessageAccumulator(
        session_id=session_id,
        agent_name=agent_name,
        model_name=model_name,
    )
    for item in notifications:
        accumulator.process(item)
    return accumulator.finalize()
