"""Pydantic models for a Python stdio client to pi's RPC interface.

Based on:
- packages/ai/src/types.ts (core LLM types)
- packages/agent/src/types.ts (agent loop types)
- packages/coding-agent/src/modes/rpc/rpc-client.ts (RPC client API)
- packages/coding-agent/src/core/agent-session.ts (session types)
"""

import sys
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, TypeAdapter
from pydantic.alias_generators import to_camel


IS_DEV = "pytest" in sys.modules


# =============================================================================
# Base Model
# =============================================================================


class PiBaseModel(BaseModel):
    """Base model for all pi RPC Pydantic models.

    Automatically generates camelCase aliases from snake_case field names,
    matching the TypeScript/JSON wire format.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
        extra="forbid" if IS_DEV else "ignore",
        defer_build=True,
        use_attribute_docstrings=True,
    )


# =============================================================================
# Enums / Literal Types
# =============================================================================

KnownApi = Literal[
    "openai-completions",
    "mistral-conversations",
    "openai-responses",
    "azure-openai-responses",
    "openai-codex-responses",
    "anthropic-messages",
    "bedrock-converse-stream",
    "google-generative-ai",
    "google-gemini-cli",
    "google-vertex",
]

Api = str  # KnownApi | arbitrary string

KnownProvider = Literal[
    "amazon-bedrock",
    "anthropic",
    "google",
    "google-gemini-cli",
    "google-antigravity",
    "google-vertex",
    "openai",
    "azure-openai-responses",
    "openai-codex",
    "github-copilot",
    "xai",
    "groq",
    "cerebras",
    "openrouter",
    "vercel-ai-gateway",
    "zai",
    "mistral",
    "minimax",
    "minimax-cn",
    "huggingface",
    "opencode",
    "opencode-go",
    "kimi-coding",
]

Provider = str  # KnownProvider | arbitrary string

StopReason = Literal["pending", "stop", "length", "toolUse", "error", "aborted", "deferred"]

ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]

CacheRetention = Literal["none", "short", "long"]

Transport = Literal["sse", "websocket", "auto"]

ToolExecutionMode = Literal["sequential", "parallel"]

InputType = Literal["text", "image"]

SteeringMode = Literal["all", "one-at-a-time"]


# =============================================================================
# Content Types
# =============================================================================


class TextContent(PiBaseModel):
    """Text content."""

    type: Literal["text"] = "text"
    text: str
    text_signature: str | None = None


class ThinkingContent(PiBaseModel):
    """Thinking content."""

    type: Literal["thinking"] = "thinking"
    thinking: str
    thinking_signature: str | None = None
    redacted: bool | None = None


class ImageContent(PiBaseModel):
    """Image content."""

    type: Literal["image"] = "image"
    data: str  # base64 encoded
    mime_type: str


class ToolCall(PiBaseModel):
    """Tool call content."""

    type: Literal["toolCall"] = "toolCall"
    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: str | None = None
    """Google-specific: opaque signature for reusing thought context."""
    namespace: str | None = None
    arguments_error: str | None = None


# =============================================================================
# Usage / Cost
# =============================================================================


class UsageCost(PiBaseModel):
    """Usage cost."""

    input: float
    output: float
    cache_read: float
    cache_write: float
    total: float
    total_from_provider: bool | None = None
    """True when `total` is the billed cost reported by the provider."""


class Usage(PiBaseModel):
    """Usage."""

    input: int
    output: int
    cache_read: int
    cache_write: int
    cache_write1h: int | None = None
    """Subset of `cache_write` written with 1h retention (Anthropic only)."""
    reasoning: int | None = None
    """Reasoning tokens, a subset of `output`."""
    image_output: int | None = None
    """Image output tokens, a subset of `output`."""
    total_tokens: int
    cost: UsageCost


# =============================================================================
# Tool Definition
# =============================================================================


class Tool(PiBaseModel):
    """Tool definition."""

    name: str
    description: str
    parameters: dict[str, Any]
    """JSON Schema (TypeBox TSchema)."""


class ToolReference(PiBaseModel):
    """Reference to a tool by name."""

    name: str


# =============================================================================
# Messages
# =============================================================================


class SystemMessage(PiBaseModel):
    """System instructions and tool declarations at one point in the transcript.

    The leading system message is the system prompt; later ones add instructions,
    replace or remove named sections, and add or remove tools.
    """

    role: Literal["system"] = "system"
    content: str | list[TextContent]
    sections: dict[str, str | None] | None = None
    tools_added: list[Tool] | None = None
    tools_removed: list[ToolReference] | None = None
    timestamp: int
    """Unix timestamp in milliseconds."""


class UserMessage(PiBaseModel):
    """User message."""

    role: Literal["user"] = "user"
    content: str | list[TextContent | ImageContent]
    timestamp: int
    """Unix timestamp in milliseconds."""


class AssistantMessage(PiBaseModel):
    """Assistant message."""

    role: Literal["assistant"] = "assistant"
    content: list[TextContent | ThinkingContent | ToolCall]
    api: str
    provider: str
    model: str
    response_model: str | None = None
    """Concrete model reported by the provider, when reported."""
    response_id: str | None = None
    provider_thinking_level: str | None = None
    """Exact provider-native effort level used for this response."""
    thinking_level: ThinkingLevel | None = None
    """Pi thinking level the agent loop requested for this response."""
    diagnostics: list[dict[str, Any]] | None = None
    """Redacted provider/runtime diagnostics for failures and recoveries."""
    usage: Usage
    stop_reason: StopReason
    deferred: DeferredHandle | None = None
    error_message: str | None = None
    raw_stop_reason: str | None = None
    end_turn: bool | None = None
    """Provider indication of whether the model explicitly ended its turn."""
    timestamp: int
    """Unix timestamp in milliseconds when the request started."""
    duration_ms: float | None = None


class DeferredHandle(PiBaseModel):
    """Handle of a deferred (asynchronously fetched) assistant response."""

    provider: str
    model_id: str
    api: str
    id: str
    expires_at: int | None = None
    poll_after_ms: int | None = None
    data: Any | None = None


class NestedToolCallRecord(PiBaseModel):
    """A tool call that another tool made while it ran (e.g. from a codemode script)."""

    id: str
    name: str
    arguments: dict[str, Any] | None = None
    arguments_bytes: int | None = None
    status: Literal["ok", "error", "unfinished"]
    duration_ms: float | None = None
    error: str | None = None


class NestedToolCalls(PiBaseModel):
    """Bounded record of the nested calls a tool made."""

    calls: list[NestedToolCallRecord]
    complete: bool


class ToolResultMessage(PiBaseModel):
    """Tool result message."""

    role: Literal["toolResult"] = "toolResult"
    tool_call_id: str
    tool_name: str
    content: list[TextContent | ImageContent]
    details: Any | None = None
    usage: Usage | None = None
    """Usage from the tool execution itself, if available."""
    nested_calls: NestedToolCalls | None = None
    """Calls this tool made to other tools (session record only)."""
    is_error: bool
    timestamp: int
    duration_ms: float | None = None


Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolResultMessage,
    Discriminator("role"),
]


# =============================================================================
# Custom Messages (coding-agent specific)
# =============================================================================


class BashExecutionMessage(PiBaseModel):
    """Bash execution message."""

    role: Literal["bashExecution"] = "bashExecution"
    command: str
    output: str
    exit_code: int | None = None
    """None if the process was killed or cancelled."""
    cancelled: bool
    truncated: bool
    full_output_path: str | None = None
    full_output_error: str | None = None
    """Why the full output could not be saved, when it was truncated."""
    timestamp: int
    exclude_from_context: bool | None = None


class CustomMessage(PiBaseModel):
    """Custom message."""

    role: Literal["custom"] = "custom"
    custom_type: str
    content: str | list[TextContent | ImageContent]
    display: bool
    details: Any | None = None
    timestamp: int


class BranchSummaryMessage(PiBaseModel):
    """Summary of an abandoned branch, added when navigating the session tree."""

    role: Literal["branchSummary"] = "branchSummary"
    summary: str
    from_id: str | None
    timestamp: int


class CompactionSummaryMessage(PiBaseModel):
    """Summary that replaces compacted history in the model context."""

    role: Literal["compactionSummary"] = "compactionSummary"
    summary: str
    tokens_before: int
    timestamp: int


AgentMessage = Annotated[
    SystemMessage
    | UserMessage
    | AssistantMessage
    | ToolResultMessage
    | BashExecutionMessage
    | CustomMessage
    | BranchSummaryMessage
    | CompactionSummaryMessage,
    Discriminator("role"),
]

AgentMessageAdapter: TypeAdapter[AgentMessage] = TypeAdapter(AgentMessage)


# =============================================================================
# Model
# =============================================================================


class ModelCostTier(PiBaseModel):
    """Request-wide pricing tier (applies when total input exceeds the threshold)."""

    input_tokens_above: float
    input: float
    output: float
    cache_read: float
    cache_write: float


class ModelCost(PiBaseModel):
    """Model cost per million tokens."""

    input: float
    """$/million tokens."""
    output: float
    cache_read: float
    cache_write: float
    image_output: float | None = None
    """Image output cost; unset means image tokens cost `output`."""
    tiers: list[ModelCostTier] | None = None


class Model(PiBaseModel):
    """Model configuration."""

    id: str
    name: str
    api: str
    provider: str
    base_url: str
    type: Literal["chat"] | None = None
    reasoning: bool
    input: list[InputType]
    input_limits: dict[str, Any] | None = None
    cost: ModelCost
    thinking_level_map: dict[ThinkingLevel, str | None] | None = None
    """Provider value per thinking level; None hides the level."""
    prompt_cache: dict[Literal["short", "long"], float] | None = None
    """Prompt cache lifetime in seconds per retention tier."""
    context_window: int
    max_tokens: int
    sampling_params: dict[str, Any] | None = None
    sampling_params_by_thinking_level: dict[str, Any] | None = None
    headers: dict[str, str] | None = None
    compat: dict[str, Any] | None = None


# =============================================================================
# Assistant Message Events (streaming protocol)
#
# Wire records are delta-only: RPC/JSON mode strips the SDK's cumulative
# `partial` snapshots (and `message_update.message`) so streams stay linear.
# =============================================================================


class EventStart(PiBaseModel):
    """Stream start event."""

    type: Literal["start"] = "start"


class EventTextStart(PiBaseModel):
    """Text content start event."""

    type: Literal["text_start"] = "text_start"
    content_index: int


class EventTextDelta(PiBaseModel):
    """Text content delta event."""

    type: Literal["text_delta"] = "text_delta"
    content_index: int
    delta: str


class EventTextEnd(PiBaseModel):
    """Text content end event."""

    type: Literal["text_end"] = "text_end"
    content_index: int
    content: str


class EventThinkingStart(PiBaseModel):
    """Thinking content start event."""

    type: Literal["thinking_start"] = "thinking_start"
    content_index: int


class EventThinkingDelta(PiBaseModel):
    """Thinking content delta event."""

    type: Literal["thinking_delta"] = "thinking_delta"
    content_index: int
    delta: str


class EventThinkingEnd(PiBaseModel):
    """Thinking content end event."""

    type: Literal["thinking_end"] = "thinking_end"
    content_index: int
    content: str


class EventToolcallStart(PiBaseModel):
    """Tool call start event."""

    type: Literal["toolcall_start"] = "toolcall_start"
    content_index: int
    id: str
    tool_name: str


class EventToolcallDelta(PiBaseModel):
    """Tool call delta event."""

    type: Literal["toolcall_delta"] = "toolcall_delta"
    content_index: int
    delta: str


class EventToolcallEnd(PiBaseModel):
    """Tool call end event."""

    type: Literal["toolcall_end"] = "toolcall_end"
    content_index: int
    tool_call: ToolCall


class EventDone(PiBaseModel):
    """Stream done event."""

    type: Literal["done"] = "done"
    reason: Literal["stop", "length", "toolUse"]
    message: AssistantMessage


class EventError(PiBaseModel):
    """Stream error event."""

    type: Literal["error"] = "error"
    reason: Literal["error", "aborted"]
    error: AssistantMessage


AssistantMessageEvent = Annotated[
    EventStart
    | EventTextStart
    | EventTextDelta
    | EventTextEnd
    | EventThinkingStart
    | EventThinkingDelta
    | EventThinkingEnd
    | EventToolcallStart
    | EventToolcallDelta
    | EventToolcallEnd
    | EventDone
    | EventError,
    Discriminator("type"),
]


# =============================================================================
# Agent Events (emitted over RPC)
# =============================================================================


class AgentStartEvent(PiBaseModel):
    """Agent start event."""

    type: Literal["agent_start"] = "agent_start"


class AgentEndEvent(PiBaseModel):
    """Agent end event."""

    type: Literal["agent_end"] = "agent_end"
    messages: list[AgentMessage]
    will_retry: bool = False
    """More work follows (retry, overflow recovery). Wait for `agent_settled`."""


class AgentSettledEvent(PiBaseModel):
    """Pi will not continue automatically (no retry, compaction recovery or queued input)."""

    type: Literal["agent_settled"] = "agent_settled"
    aborted: bool


class TurnStartEvent(PiBaseModel):
    """Turn start event."""

    type: Literal["turn_start"] = "turn_start"


class TurnEndEvent(PiBaseModel):
    """Turn end event."""

    type: Literal["turn_end"] = "turn_end"
    message: AgentMessage
    tool_results: list[ToolResultMessage]


class MessageStartEvent(PiBaseModel):
    """Message start event."""

    type: Literal["message_start"] = "message_start"
    message: AgentMessage


class MessageUpdateEvent(PiBaseModel):
    """Message update event."""

    type: Literal["message_update"] = "message_update"
    usage: Usage
    """Latest cumulative provider-reported usage for the assistant response."""
    assistant_message_event: AssistantMessageEvent


class MessageEndEvent(PiBaseModel):
    """Message end event."""

    type: Literal["message_end"] = "message_end"
    message: AgentMessage


class ToolExecutionStartEvent(PiBaseModel):
    """Tool execution start event."""

    type: Literal["tool_execution_start"] = "tool_execution_start"
    tool_call_id: str
    parent_tool_call_id: str | None = None
    """Set for calls a tool made through `ctx.executeTool()`."""
    tool_name: str
    args: Any


class ToolExecutionUpdateEvent(PiBaseModel):
    """Tool execution update event."""

    type: Literal["tool_execution_update"] = "tool_execution_update"
    tool_call_id: str
    parent_tool_call_id: str | None = None
    """Set for calls a tool made through `ctx.executeTool()`."""
    tool_name: str
    args: Any
    partial_result: Any


class ToolExecutionEndEvent(PiBaseModel):
    """Tool execution end event."""

    type: Literal["tool_execution_end"] = "tool_execution_end"
    tool_call_id: str
    parent_tool_call_id: str | None = None
    """Set for calls a tool made through `ctx.executeTool()`."""
    tool_name: str
    result: Any
    is_error: bool
    duration_ms: float | None = None
    """How long the tool's `execute()` took; absent when the tool did not run."""


AgentEvent = Annotated[
    AgentStartEvent
    | AgentEndEvent
    | TurnStartEvent
    | TurnEndEvent
    | MessageStartEvent
    | MessageUpdateEvent
    | MessageEndEvent
    | ToolExecutionStartEvent
    | ToolExecutionUpdateEvent
    | ToolExecutionEndEvent,
    Discriminator("type"),
]

AgentEventAdapter: TypeAdapter[AgentEvent] = TypeAdapter(AgentEvent)


# =============================================================================
# Session-specific Events (AgentSessionEvent extends AgentEvent)
# =============================================================================


class QueueUpdateEvent(PiBaseModel):
    """Queue update event."""

    type: Literal["queue_update"] = "queue_update"
    steering: list[str]
    follow_up: list[str]


class CompactionStartEvent(PiBaseModel):
    """Compaction start event."""

    type: Literal["compaction_start"] = "compaction_start"
    reason: Literal["manual", "threshold", "overflow"]


class CompactionEndEvent(PiBaseModel):
    """Compaction end event."""

    type: Literal["compaction_end"] = "compaction_end"
    reason: Literal["manual", "threshold", "overflow"]
    result: CompactionResult | None = None
    aborted: bool
    will_retry: bool
    error_message: str | None = None


class AutoRetryStartEvent(PiBaseModel):
    """Auto-retry start event."""

    type: Literal["auto_retry_start"] = "auto_retry_start"
    attempt: int
    max_attempts: int
    delay_ms: int
    error_message: str


class EntryAppendedEvent(PiBaseModel):
    """An extension appended a custom session entry through `pi.appendEntry()`."""

    type: Literal["entry_appended"] = "entry_appended"
    entry: SessionEntry


class SessionInfoChangedEvent(PiBaseModel):
    """The session display name changed (None: cleared)."""

    type: Literal["session_info_changed"] = "session_info_changed"
    name: str | None = None


class ThinkingLevelChangedEvent(PiBaseModel):
    """The active thinking level changed."""

    type: Literal["thinking_level_changed"] = "thinking_level_changed"
    level: ThinkingLevel


class SummarizationRetryScheduledEvent(PiBaseModel):
    """A compaction / branch-summary request failed and will be retried."""

    type: Literal["summarization_retry_scheduled"] = "summarization_retry_scheduled"
    attempt: int
    max_attempts: int
    delay_ms: int
    error_message: str


class SummarizationRetryAttemptStartEvent(PiBaseModel):
    """A compaction / branch-summary retry attempt started."""

    type: Literal["summarization_retry_attempt_start"] = "summarization_retry_attempt_start"
    source: Literal["compaction", "branchSummary"]
    reason: Literal["manual", "threshold", "overflow"] | None = None
    """Set for compaction retries only."""


class SummarizationRetryFinishedEvent(PiBaseModel):
    """Compaction / branch-summary retries finished."""

    type: Literal["summarization_retry_finished"] = "summarization_retry_finished"


class BashExecutionUpdateEvent(PiBaseModel):
    """RPC only: one output chunk of a direct `bash` command."""

    type: Literal["bash_execution_update"] = "bash_execution_update"
    id: str | None = None
    """ID of the originating `bash` command, if it had one."""
    delta: str


class ExtensionErrorEvent(PiBaseModel):
    """RPC only: an extension handler threw."""

    type: Literal["extension_error"] = "extension_error"
    extension_path: str
    event: str
    error: str


class AutoRetryEndEvent(PiBaseModel):
    """Auto-retry end event."""

    type: Literal["auto_retry_end"] = "auto_retry_end"
    success: bool
    attempt: int
    final_error: str | None = None


AgentSessionEvent = Annotated[
    AgentStartEvent
    | AgentEndEvent
    | TurnStartEvent
    | TurnEndEvent
    | MessageStartEvent
    | MessageUpdateEvent
    | MessageEndEvent
    | ToolExecutionStartEvent
    | ToolExecutionUpdateEvent
    | ToolExecutionEndEvent
    | QueueUpdateEvent
    | CompactionStartEvent
    | CompactionEndEvent
    | AutoRetryStartEvent
    | AutoRetryEndEvent
    | AgentSettledEvent
    | EntryAppendedEvent
    | SessionInfoChangedEvent
    | ThinkingLevelChangedEvent
    | SummarizationRetryScheduledEvent
    | SummarizationRetryAttemptStartEvent
    | SummarizationRetryFinishedEvent
    | BashExecutionUpdateEvent
    | ExtensionErrorEvent,
    Discriminator("type"),
]

AgentSessionEventAdapter: TypeAdapter[AgentSessionEvent] = TypeAdapter(AgentSessionEvent)


# =============================================================================
# RPC Session State
# =============================================================================


class ContextUsage(PiBaseModel):
    """Context window usage."""

    tokens: int | None
    context_window: int
    percent: float | None


class RpcSessionState(PiBaseModel):
    """RPC session state."""

    model: Model | None = None
    thinking_level: ThinkingLevel
    is_streaming: bool
    is_compacting: bool
    steering_mode: SteeringMode
    follow_up_mode: SteeringMode
    session_file: str | None = None
    session_id: str
    session_name: str | None = None
    auto_compaction_enabled: bool
    message_count: int
    pending_message_count: int


# =============================================================================
# Session Stats
# =============================================================================


class TokenStats(PiBaseModel):
    """Token statistics."""

    input: int
    output: int
    cache_read: int
    cache_write: int
    total: int


SourceScope = Literal["user", "project", "temporary"]
SourceOrigin = Literal["package", "top-level"]


class SourceInfo(PiBaseModel):
    """Source info for extension/resource origin."""

    path: str
    source: str
    scope: SourceScope
    origin: SourceOrigin
    base_dir: str | None = None


class SessionStats(PiBaseModel):
    """Session statistics."""

    session_file: str | None = None
    session_id: str
    user_messages: int
    assistant_messages: int
    tool_calls: int
    tool_results: int
    total_messages: int
    tokens: TokenStats
    cost: float
    context_usage: ContextUsage | None = None


# =============================================================================
# Bash Result
# =============================================================================


class BashResult(PiBaseModel):
    """Bash command result."""

    output: str
    exit_code: int | None = None
    cancelled: bool = False
    truncated: bool = False
    full_output_path: str | None = None
    full_output_error: str | None = None
    """Why the full output could not be saved, when it was truncated."""


# =============================================================================
# Compaction Result
# =============================================================================


class CompactionResult(PiBaseModel):
    """Compaction result."""

    summary: str
    first_kept_entry_id: str
    tokens_before: int
    estimated_tokens_after: int | None = None
    usage: Usage | None = None
    """Usage from the LLM call(s) that generated this summary."""
    details: Any | None = None


# =============================================================================
# Session Entries (get_entries / get_tree / entry_appended)
# =============================================================================


class SessionMessageEntry(PiBaseModel):
    """A message in the session tree."""

    type: Literal["message"] = "message"
    id: str
    parent_id: str | None
    timestamp: str
    message: AgentMessage


class ThinkingLevelChangeEntry(PiBaseModel):
    """Thinking level change."""

    type: Literal["thinking_level_change"] = "thinking_level_change"
    id: str
    parent_id: str | None
    timestamp: str
    thinking_level: str


class ModelChangeEntry(PiBaseModel):
    """Model change."""

    type: Literal["model_change"] = "model_change"
    id: str
    parent_id: str | None
    timestamp: str
    provider: str
    model_id: str


class UsageEntry(PiBaseModel):
    """Usage outside of assistant messages (e.g. cache warming)."""

    type: Literal["usage"] = "usage"
    id: str
    parent_id: str | None
    timestamp: str
    kind: str
    """Arbitrary usage category, such as "cache_warm"."""
    provider: str
    model: str
    usage: Usage
    note: str | None = None


class CompactionEntry(PiBaseModel):
    """Compaction boundary."""

    type: Literal["compaction"] = "compaction"
    id: str
    parent_id: str | None
    timestamp: str
    summary: str
    first_kept_entry_id: str
    tokens_before: int
    details: Any | None = None
    usage: Usage | None = None
    from_hook: bool | None = None
    """True if generated by an extension."""
    system_message: SystemMessage | None = None
    """Complete prompt and tool state at this compaction boundary."""


class BranchSummaryEntry(PiBaseModel):
    """Summary of an abandoned branch."""

    type: Literal["branch_summary"] = "branch_summary"
    id: str
    parent_id: str | None
    timestamp: str
    from_id: str
    summary: str
    details: Any | None = None
    usage: Usage | None = None
    from_hook: bool | None = None


class CustomEntry(PiBaseModel):
    """Extension state (not part of the model context)."""

    type: Literal["custom"] = "custom"
    id: str
    parent_id: str | None
    timestamp: str
    custom_type: str
    data: Any | None = None


class CustomMessageEntry(PiBaseModel):
    """Extension message that is part of the model context."""

    type: Literal["custom_message"] = "custom_message"
    id: str
    parent_id: str | None
    timestamp: str
    custom_type: str
    content: str | list[TextContent | ImageContent]
    details: Any | None = None
    display: bool


class ContextEditEntry(PiBaseModel):
    """Append-only change to an earlier entry's contribution to the model context."""

    type: Literal["context_edit"] = "context_edit"
    id: str
    parent_id: str | None
    timestamp: str
    target_id: str
    replacement: dict[str, Any] | None
    """None omits the target from the context; `{"content": ...}` replaces its content."""


class LabelEntry(PiBaseModel):
    """User-defined bookmark on an entry."""

    type: Literal["label"] = "label"
    id: str
    parent_id: str | None
    timestamp: str
    target_id: str
    label: str | None = None


class SessionInfoEntry(PiBaseModel):
    """Session metadata (display name)."""

    type: Literal["session_info"] = "session_info"
    id: str
    parent_id: str | None
    timestamp: str
    name: str | None = None


SessionEntry = Annotated[
    SessionMessageEntry
    | ThinkingLevelChangeEntry
    | ModelChangeEntry
    | UsageEntry
    | CompactionEntry
    | BranchSummaryEntry
    | CustomEntry
    | CustomMessageEntry
    | ContextEditEntry
    | LabelEntry
    | SessionInfoEntry,
    Discriminator("type"),
]


class SessionTreeNode(PiBaseModel):
    """Node of the session tree (`get_tree`)."""

    entry: SessionEntry
    children: list[SessionTreeNode]
    label: str | None = None
    label_timestamp: str | None = None


# =============================================================================
# Model Info (from getAvailableModels)
# =============================================================================


# ModelInfo is just Model — get_available_models returns full Model objects
ModelInfo = Model


# =============================================================================
# RPC Slash Command
# =============================================================================


class RpcSlashCommand(PiBaseModel):
    """RPC slash command."""

    name: str
    description: str | None = None
    source: Literal["extension", "prompt", "skill"]
    source_info: SourceInfo


# =============================================================================
# RPC Commands (client -> agent via stdin)
# =============================================================================


class RpcPromptCommand(PiBaseModel):
    """Prompt command."""

    type: Literal["prompt"] = "prompt"
    id: str
    message: str
    images: list[ImageContent] | None = None
    streaming_behavior: Literal["steer", "followUp"] | None = None


class RpcSteerCommand(PiBaseModel):
    """Steer command."""

    type: Literal["steer"] = "steer"
    id: str
    message: str
    images: list[ImageContent] | None = None


class RpcFollowUpCommand(PiBaseModel):
    """Follow-up command."""

    type: Literal["follow_up"] = "follow_up"
    id: str
    message: str
    images: list[ImageContent] | None = None


class RpcAbortCommand(PiBaseModel):
    """Abort command."""

    type: Literal["abort"] = "abort"
    id: str


class RpcClearQueueCommand(PiBaseModel):
    """Clear queued steering and follow-up messages."""

    type: Literal["clear_queue"] = "clear_queue"
    id: str


class RpcNewSessionCommand(PiBaseModel):
    """New session command."""

    type: Literal["new_session"] = "new_session"
    id: str
    parent_session: str | None = None


class RpcGetStateCommand(PiBaseModel):
    """Get state command."""

    type: Literal["get_state"] = "get_state"
    id: str


class RpcSetModelCommand(PiBaseModel):
    """Set model command."""

    type: Literal["set_model"] = "set_model"
    id: str
    provider: str
    model_id: str


class RpcCycleModelCommand(PiBaseModel):
    """Cycle model command."""

    type: Literal["cycle_model"] = "cycle_model"
    id: str


class RpcGetAvailableModelsCommand(PiBaseModel):
    """Get available models command."""

    type: Literal["get_available_models"] = "get_available_models"
    id: str


class RpcSetThinkingLevelCommand(PiBaseModel):
    """Set thinking level command."""

    type: Literal["set_thinking_level"] = "set_thinking_level"
    id: str
    level: ThinkingLevel


class RpcCycleThinkingLevelCommand(PiBaseModel):
    """Cycle thinking level command."""

    type: Literal["cycle_thinking_level"] = "cycle_thinking_level"
    id: str


class RpcGetAvailableThinkingLevelsCommand(PiBaseModel):
    """Get the thinking levels the current model supports."""

    type: Literal["get_available_thinking_levels"] = "get_available_thinking_levels"
    id: str


class RpcSetSteeringModeCommand(PiBaseModel):
    """Set steering mode command."""

    type: Literal["set_steering_mode"] = "set_steering_mode"
    id: str
    mode: SteeringMode


class RpcSetFollowUpModeCommand(PiBaseModel):
    """Set follow-up mode command."""

    type: Literal["set_follow_up_mode"] = "set_follow_up_mode"
    id: str
    mode: SteeringMode


class RpcCompactCommand(PiBaseModel):
    """Compact command."""

    type: Literal["compact"] = "compact"
    id: str
    custom_instructions: str | None = None


class RpcSetAutoCompactionCommand(PiBaseModel):
    """Set auto-compaction command."""

    type: Literal["set_auto_compaction"] = "set_auto_compaction"
    id: str
    enabled: bool


class RpcSetAutoRetryCommand(PiBaseModel):
    """Set auto-retry command."""

    type: Literal["set_auto_retry"] = "set_auto_retry"
    id: str
    enabled: bool


class RpcAbortRetryCommand(PiBaseModel):
    """Abort retry command."""

    type: Literal["abort_retry"] = "abort_retry"
    id: str


class RpcBashCommand(PiBaseModel):
    """Bash command."""

    type: Literal["bash"] = "bash"
    id: str
    command: str


class RpcAbortBashCommand(PiBaseModel):
    """Abort bash command."""

    type: Literal["abort_bash"] = "abort_bash"
    id: str


class RpcGetSessionStatsCommand(PiBaseModel):
    """Get session stats command."""

    type: Literal["get_session_stats"] = "get_session_stats"
    id: str


class RpcExportHtmlCommand(PiBaseModel):
    """Export HTML command."""

    type: Literal["export_html"] = "export_html"
    id: str
    output_path: str | None = None


class RpcSwitchSessionCommand(PiBaseModel):
    """Switch session command."""

    type: Literal["switch_session"] = "switch_session"
    id: str
    session_path: str


class RpcForkCommand(PiBaseModel):
    """Fork command."""

    type: Literal["fork"] = "fork"
    id: str
    entry_id: str


class RpcCloneCommand(PiBaseModel):
    """Clone the current session."""

    type: Literal["clone"] = "clone"
    id: str


class RpcGetForkMessagesCommand(PiBaseModel):
    """Get fork messages command."""

    type: Literal["get_fork_messages"] = "get_fork_messages"
    id: str


class RpcGetEntriesCommand(PiBaseModel):
    """Get session entries (optionally only those after `since`)."""

    type: Literal["get_entries"] = "get_entries"
    id: str
    since: str | None = None


class RpcGetTreeCommand(PiBaseModel):
    """Get the session tree."""

    type: Literal["get_tree"] = "get_tree"
    id: str


class RpcGetLastAssistantTextCommand(PiBaseModel):
    """Get last assistant text command."""

    type: Literal["get_last_assistant_text"] = "get_last_assistant_text"
    id: str


class RpcSetSessionNameCommand(PiBaseModel):
    """Set session name command."""

    type: Literal["set_session_name"] = "set_session_name"
    id: str
    name: str


class RpcGetMessagesCommand(PiBaseModel):
    """Get messages command."""

    type: Literal["get_messages"] = "get_messages"
    id: str


class RpcGetCommandsCommand(PiBaseModel):
    """Get commands command."""

    type: Literal["get_commands"] = "get_commands"
    id: str


RpcCommand = (
    RpcPromptCommand
    | RpcSteerCommand
    | RpcFollowUpCommand
    | RpcAbortCommand
    | RpcClearQueueCommand
    | RpcNewSessionCommand
    | RpcGetStateCommand
    | RpcSetModelCommand
    | RpcCycleModelCommand
    | RpcGetAvailableModelsCommand
    | RpcSetThinkingLevelCommand
    | RpcCycleThinkingLevelCommand
    | RpcGetAvailableThinkingLevelsCommand
    | RpcSetSteeringModeCommand
    | RpcSetFollowUpModeCommand
    | RpcCompactCommand
    | RpcSetAutoCompactionCommand
    | RpcSetAutoRetryCommand
    | RpcAbortRetryCommand
    | RpcBashCommand
    | RpcAbortBashCommand
    | RpcGetSessionStatsCommand
    | RpcExportHtmlCommand
    | RpcSwitchSessionCommand
    | RpcForkCommand
    | RpcCloneCommand
    | RpcGetForkMessagesCommand
    | RpcGetEntriesCommand
    | RpcGetTreeCommand
    | RpcGetLastAssistantTextCommand
    | RpcSetSessionNameCommand
    | RpcGetMessagesCommand
    | RpcGetCommandsCommand
)


# =============================================================================
# RPC Responses (agent -> client via stdout)
# =============================================================================


class RpcSuccessResponse(PiBaseModel):
    """RPC success response."""

    type: Literal["response"] = "response"
    id: str
    success: Literal[True] = True
    data: Any | None = None


class RpcErrorResponse(PiBaseModel):
    """RPC error response."""

    type: Literal["response"] = "response"
    id: str
    success: Literal[False] = False
    error: str


RpcResponse = RpcSuccessResponse | RpcErrorResponse


# =============================================================================
# Specific Response Data Types (returned inside RpcSuccessResponse.data)
# =============================================================================


QueuedInputDisposition = Literal["handled", "queued"]
PromptDisposition = Literal["handled", "queued", "started"]
"""What happened to a prompt: "handled" means no run started (don't wait for `agent_settled`)."""


class PromptData(PiBaseModel):
    """prompt response data."""

    disposition: PromptDisposition


class QueuedInputData(PiBaseModel):
    """steer / follow_up response data."""

    disposition: QueuedInputDisposition


class ClearQueueData(PiBaseModel):
    """clear_queue response data: the texts that were queued."""

    steering: list[str]
    follow_up: list[str]


class AvailableThinkingLevelsData(PiBaseModel):
    """get_available_thinking_levels response data."""

    levels: list[ThinkingLevel]


class CloneData(PiBaseModel):
    """clone response data."""

    cancelled: bool


class EntriesData(PiBaseModel):
    """get_entries response data."""

    entries: list[SessionEntry]
    leaf_id: str | None


class TreeData(PiBaseModel):
    """get_tree response data."""

    tree: list[SessionTreeNode]
    leaf_id: str | None


class NewSessionData(PiBaseModel):
    """New session response data."""

    cancelled: bool


# set_model returns a full Model object
SetModelData = Model


class CycleModelData(PiBaseModel):
    """Cycle model response data."""

    model: Model
    thinking_level: ThinkingLevel
    is_scoped: bool


class AvailableModelsData(PiBaseModel):
    """Available models response data."""

    models: list[ModelInfo]


class CycleThinkingLevelData(PiBaseModel):
    """Cycle thinking level response data."""

    level: ThinkingLevel


class ExportHtmlData(PiBaseModel):
    """Export HTML response data."""

    path: str


class SwitchSessionData(PiBaseModel):
    """Switch session response data."""

    cancelled: bool


class ForkMessageEntry(PiBaseModel):
    """Fork message entry."""

    entry_id: str
    text: str


class ForkData(PiBaseModel):
    """Fork response data."""

    text: str
    cancelled: bool


class ForkMessagesData(PiBaseModel):
    """Fork messages response data."""

    messages: list[ForkMessageEntry]


class LastAssistantTextData(PiBaseModel):
    """Last assistant text response data."""

    text: str | None


class MessagesData(PiBaseModel):
    """Messages response data."""

    messages: list[AgentMessage]


class CommandsData(PiBaseModel):
    """Commands data."""

    commands: list[RpcSlashCommand]


class SessionStatsData(PiBaseModel):
    """Wraps SessionStats in the RPC response."""

    stats: SessionStats


# =============================================================================
# Extension UI Events (agent -> client via stdout)
# =============================================================================

ExtensionUIMethod = Literal[
    "select",
    "confirm",
    "input",
    "editor",
    "notify",
    "setStatus",
    "setWidget",
    "setTitle",
    "set_editor_text",
]


class ExtensionUIRequest(PiBaseModel):
    """Extension UI request event emitted when an extension needs user input.

    Fields vary by method. All methods include type, id, and method.
    """

    type: Literal["extension_ui_request"] = "extension_ui_request"
    id: str
    method: ExtensionUIMethod
    title: str | None = None
    message: str | None = None
    options: list[str] | None = None
    placeholder: str | None = None
    prefill: str | None = None
    timeout: int | None = None
    notify_type: Literal["info", "warning", "error"] | None = None
    status_key: str | None = None
    status_text: str | None = None
    widget_key: str | None = None
    widget_lines: list[str] | None = None
    widget_placement: Literal["aboveEditor", "belowEditor"] | None = None
    text: str | None = None


class ExtensionUIResponseValue(PiBaseModel):
    """Extension UI response with a string value (select/input/editor)."""

    type: Literal["extension_ui_response"] = "extension_ui_response"
    id: str
    value: str


class ExtensionUIResponseConfirm(PiBaseModel):
    """Extension UI response for confirm dialogs."""

    type: Literal["extension_ui_response"] = "extension_ui_response"
    id: str
    confirmed: bool


class ExtensionUIResponseCancel(PiBaseModel):
    """Extension UI response for cancelled requests."""

    type: Literal["extension_ui_response"] = "extension_ui_response"
    id: str
    cancelled: Literal[True] = True


ExtensionUIResponse = (
    ExtensionUIResponseValue | ExtensionUIResponseConfirm | ExtensionUIResponseCancel
)
