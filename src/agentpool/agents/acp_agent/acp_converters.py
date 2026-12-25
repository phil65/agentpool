"""ACP v2 to native event converters.

This module provides conversion from ACP v2 session updates to native agentpool
streaming events, enabling ACPAgent to yield the same event types as native agents.

Also provides ACPMessageAccumulator for converting replayed ACP v2 session updates
into ChatMessage objects.
"""

import base64
from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Any, Literal, assert_never, overload
from urllib.parse import urlsplit
from uuid import uuid4

from aclientp.schema.v2 import (
    AddDiffChange,
    AgentMessage,
    AgentMessageChunk,
    AgentThought,
    AgentThoughtChunk,
    AudioContent,
    BlobResourceContents,
    BooleanSessionConfigOption,
    CompactionUpdate,
    Content,
    CopyDiffChange,
    DeleteDiffChange,
    Diff,
    EmbeddedResource,
    EnvVariable,
    HttpHeader,
    ImageContent,
    McpServerHttp,
    McpServerStdio,
    ModifyDiffChange,
    MoveDiffChange,
    Notice,
    PlanItems,
    PlanMarkdown,
    PlanRemoved,
    PlanUpdate,
    PromptSuggestionsUpdate,
    ResourceLink,
    SelectSessionConfigOption,
    SessionConfigSelectOption,
    Terminal,
    TextContent,
    ToolCallContentChunk,
    ToolCallSessionUpdate,
    UserMessage,
    UserMessageChunk,
    is_set,
)
from pydantic import MISSING
from pydantic_ai import (
    AudioUrl,
    BinaryContent,
    BinaryImage,
    CachePoint,
    DocumentUrl,
    ImageUrl,
    ModelRequest,
    ModelResponse,
    RunUsage,
    TextContent as PyAITextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
)

from agentpool.agents.events import (
    CompactionEvent,
    DiffContentItem,
    LocationContentItem,
    NoticeEvent,
    PartDeltaEvent,
    PatchContentItem,
    PlanUpdateEvent,
    PromptSuggestionEvent,
    TerminalContentItem,
    TextContentItem,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from datetime import datetime

    from aclientp.schema.v2 import (
        AuthStatusResponse,
        ContentBlock,
        Error,
        McpServer,
        QuotaMeter as ACPQuotaMeter,
        QuotaPool as ACPQuotaPool,
        SessionConfigOption,
        SessionUpdate,
        StopReason,
        ToolCallContent,
        ToolCallLocation,
        Usage,
    )
    from pydantic_ai import FinishReason, ModelMessage, ModelResponsePart, UserContent

    from agentpool.agents.auth import AuthStatus
    from agentpool.agents.events import RichAgentStreamEvent, ToolCallContentItem
    from agentpool.agents.events.events import ToolCallStatus
    from agentpool.agents.modes import ModeCategory, ModeInfo
    from agentpool.agents.quota import QuotaExceeded, QuotaMeter, QuotaPool, QuotaStatus
    from agentpool.messaging.messages import ChatMessage
    from agentpool.tools.base import ToolKind
    from agentpool.utils.todos import TodoPriority, TodoStatus
    from agentpool_config.mcp_server import (
        MCPServerConfig,
        SSEMCPServerConfig,
        StdioMCPServerConfig,
        StreamableHTTPMCPServerConfig,
    )


__all__ = [
    "STOP_REASON_MAP",
    "ACPMessageAccumulator",
    "ACPStreamConverter",
    "acp_notifications_to_messages",
    "acp_to_native_auth_status",
    "acp_to_native_event",
    "acp_to_native_quota",
    "acp_to_native_quota_exceeded",
    "convert_acp_content",
    "convert_acp_locations",
    "convert_to_acp_content",
    "mcp_config_to_acp",
    "to_finish_reason",
    "to_native_modes",
    "to_run_usage",
]


STOP_REASON_MAP: dict[str, FinishReason] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "max_turn_requests": "length",
    "refusal": "content_filter",
    "cancelled": "error",
    "error": "error",
}

_TERMINAL_TOOL_STATUSES = frozenset({"completed", "failed", "cancelled"})


def to_finish_reason(stop_reason: StopReason | None) -> FinishReason:
    """Convert an ACP v2 stop reason to a pydantic-ai FinishReason."""
    if stop_reason is None:
        return "stop"
    return STOP_REASON_MAP.get(stop_reason, "stop")


def to_run_usage(usage: Usage) -> RunUsage:
    """Convert an ACP v2 Usage object to a pydantic-ai RunUsage.

    ACP requires only the total. Tokens it doesn't attribute to input or output count as
    the side that is missing (as input when both are), so the total stays right.
    """
    input_tokens = _optional(usage.input_tokens)
    output_tokens = _optional(usage.output_tokens)
    if input_tokens is None:
        input_tokens = max(usage.total_tokens - (output_tokens or 0), 0)
    if output_tokens is None:
        output_tokens = max(usage.total_tokens - input_tokens, 0)
    return RunUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=(
            usage.cached_read_tokens
            if is_set(usage.cached_read_tokens) and usage.cached_read_tokens is not None
            else 0
        ),
        cache_write_tokens=(
            usage.cached_write_tokens
            if is_set(usage.cached_write_tokens) and usage.cached_write_tokens is not None
            else 0
        ),
        output_reasoning_tokens=(
            usage.thought_tokens
            if is_set(usage.thought_tokens) and usage.thought_tokens is not None
            else 0
        ),
    )


def _to_native_category(
    category: str | None,
) -> Literal["mode", "model", "thought_level", "speed", "other"]:
    match category:
        case "mode" | "model" | "thought_level" | "speed":
            return category
        case _:
            return "other"


def _to_native_tool_kind(kind: str | None) -> ToolKind:
    match kind:
        case (
            "read"
            | "edit"
            | "delete"
            | "move"
            | "search"
            | "execute"
            | "think"
            | "fetch"
            | "switch_mode"
            | "other"
        ):
            return kind
        case _:
            return "other"


def _to_native_tool_status(status: str | None) -> ToolCallStatus:
    match status:
        case "pending" | "in_progress" | "completed" | "failed":
            return status
        case "cancelled":
            return "failed"
        case _:
            return "in_progress"


def _to_native_plan_priority(priority: str) -> TodoPriority:
    match priority:
        case "high" | "medium" | "low":
            return priority
        case _:
            return "medium"


def _to_native_plan_status(status: str) -> TodoStatus:
    match status:
        case "pending" | "in_progress" | "completed" | "cancelled":
            return status
        case _:
            return "pending"


def _boolean_category(option: BooleanSessionConfigOption) -> ModeCategory:
    """A boolean option as a category with the values ``"true"`` and ``"false"``."""
    from agentpool.agents.modes import ModeCategory, ModeInfo

    modes = [
        ModeInfo(value=str(flag).lower(), name=name, category_id=option.config_id)
        for flag, name in ((True, "On"), (False, "Off"))
    ]
    raw_category = option.category if is_set(option.category) else None
    return ModeCategory(
        id=option.config_id,
        name=option.name,
        available_modes=modes,
        current_mode_id=str(option.current_value).lower(),
        category=_to_native_category(raw_category),
    )


def to_native_modes(config_options: Sequence[SessionConfigOption]) -> list[ModeCategory]:
    """Convert ACP v2 session config options to native ModeCategory objects."""
    from agentpool.agents.modes import ModeCategory, ModeInfo

    categories: list[ModeCategory] = []
    for config_opt in config_options:
        match config_opt:
            case BooleanSessionConfigOption():
                categories.append(_boolean_category(config_opt))
            case SelectSessionConfigOption():
                mode_infos: list[ModeInfo] = []
                for item in config_opt.options:
                    opts = [item] if isinstance(item, SessionConfigSelectOption) else item.options
                    mode_infos.extend(
                        ModeInfo(
                            value=sub_opt.value,
                            name=sub_opt.name,
                            description=(
                                sub_opt.description
                                if is_set(sub_opt.description) and sub_opt.description is not None
                                else ""
                            ),
                            category_id=config_opt.config_id,
                        )
                        for sub_opt in opts
                    )
                raw_category = config_opt.category if is_set(config_opt.category) else None
                categories.append(
                    ModeCategory(
                        id=config_opt.config_id,
                        name=config_opt.name,
                        available_modes=mode_infos,
                        current_mode_id=str(config_opt.current_value),
                        category=_to_native_category(raw_category),
                    )
                )
            case _:
                pass

    return categories


def convert_acp_locations(
    locations: Sequence[ToolCallLocation] | None,
) -> list[LocationContentItem]:
    """Convert ACP v2 ToolCallLocation list to native LocationContentItem list."""
    return [
        LocationContentItem(
            path=loc.path,
            line=loc.line if is_set(loc.line) and loc.line is not None else 0,
        )
        for loc in locations or ()
    ]


_PATCH_SECTION = re.compile(r"^diff --git .* (?:b/|(?=/))(.+)$", re.MULTILINE)
"""Where the changes of a file begin in a git patch."""


def _split_patch(patch: str, paths: Sequence[str]) -> list[str]:
    """The part of a git patch that is about each of ``paths`` (empty: none).

    The paths are absolute, those in the patch may be relative to any directory.
    """
    if len(paths) == 1:
        return [patch]
    headers = list(_PATCH_SECTION.finditer(patch))
    ends = [*(header.start() for header in headers[1:]), len(patch)]
    sections = {
        header[1].rstrip("\r"): patch[header.start() : end]
        for header, end in zip(headers, ends, strict=False)
    }
    parts = []
    for path in paths:
        full = "/" + path.replace("\\", "/").lstrip("/")
        names = [name for name in sections if full.endswith("/" + name.lstrip("/"))]
        parts.append(sections.pop(max(names, key=len)) if names else "")
    return parts


def _added_text(patch: str) -> str:
    """The content of a file from the patch that adds it."""
    lines: list[str] = []
    in_hunk = False
    for line in patch.split("\n"):  # Not splitlines: a line may have a form feed
        if line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            lines.append(line[1:] + "\n")
        elif in_hunk and line.startswith("\\") and lines:  # No newline at end of file
            lines[-1] = lines[-1].removesuffix("\n")
    return "".join(lines)


def _convert_diff(diff: Diff) -> list[DiffContentItem | PatchContentItem]:
    """The changed files of a diff.

    Only an added file's content is known. The others must not look like it is, or a revert
    would write something else into the file.
    """
    changes = [
        change
        for change in diff.changes
        if isinstance(
            change,
            AddDiffChange | DeleteDiffChange | ModifyDiffChange | MoveDiffChange | CopyDiffChange,
        )
    ]
    text = diff.patch.text if is_set(diff.patch) and diff.patch is not None else ""
    patches = _split_patch(text, [change.path for change in changes])
    items: list[DiffContentItem | PatchContentItem] = []
    for change, patch in zip(changes, patches, strict=True):
        match change:
            case AddDiffChange(path=path):
                items.append(DiffContentItem(path=path, new_text=_added_text(patch)))
            case DeleteDiffChange(path=path):
                items.append(PatchContentItem(path=path, patch=patch, status="deleted"))
            case _:
                items.append(PatchContentItem(path=change.path, patch=patch))
    return items


def convert_acp_content(content: Sequence[ToolCallContent] | None) -> list[ToolCallContentItem]:
    """Convert ACP v2 ToolCallContent list to native ToolCallContentItem list."""
    if not content:
        return []

    result: list[ToolCallContentItem] = []
    for item in content:
        match item:
            case Terminal(terminal_id=terminal_id):
                result.append(TerminalContentItem(terminal_id=terminal_id))
            case Diff() as diff:
                result.extend(_convert_diff(diff))
            case Content(content=TextContent(text=text)):
                result.append(TextContentItem(text=text))
            case _:
                pass
    return result


def convert_to_acp_content(prompts: Sequence[UserContent]) -> list[ContentBlock]:
    """Convert pydantic-ai UserContent to ACP v2 ContentBlock format.

    Handles text, images, audio, video, and document content types.

    Args:
        prompts: pydantic-ai UserContent items

    Returns:
        List of ACP v2 ContentBlock items
    """
    content_blocks: list[ContentBlock] = []

    for item in prompts:
        match item:
            case str(text) | PyAITextContent(content=text):
                content_blocks.append(TextContent(text=text))

            case BinaryImage(data=data, media_type=media_type):
                encoded = base64.b64encode(data).decode("utf-8")
                content_blocks.append(ImageContent(data=encoded, mime_type=media_type))

            case BinaryContent(data=data, media_type=typ):
                encoded = base64.b64encode(data).decode()
                if item.is_image:
                    content_blocks.append(ImageContent(data=encoded, mime_type=typ))
                elif item.is_audio:
                    content_blocks.append(AudioContent(data=encoded, mime_type=typ))
                elif item.is_document:
                    uri = f"data:application/pdf;base64,{encoded[:50]}..."
                    blob_resource = BlobResourceContents(
                        blob=encoded, mime_type=typ or MISSING, uri=uri
                    )
                    content_blocks.append(EmbeddedResource(resource=blob_resource))
                else:
                    uri = f"data:{typ or 'application/octet-stream'};base64,..."
                    blob_resource = BlobResourceContents(
                        blob=encoded, mime_type=typ or MISSING, uri=uri
                    )
                    content_blocks.append(EmbeddedResource(resource=blob_resource))

            case (
                AudioUrl(url=url, media_type=typ)
                | DocumentUrl(url=url, media_type=typ)
                | VideoUrl(url=url, media_type=typ)
                | ImageUrl(url=url, media_type=typ)
            ):
                name = type(item).__name__.removesuffix("Url")
                content_blocks.append(ResourceLink(uri=url, name=name, mime_type=typ or MISSING))

            case CachePoint() | UploadedFile():
                pass

            case _ as unreachable:
                assert_never(unreachable)

    return content_blocks


def acp_to_native_auth_status(response: AuthStatusResponse) -> AuthStatus:
    """Convert an ACP v2 AuthStatusResponse to native AuthStatus."""
    from agentpool.agents.auth import AuthAccount, AuthStatus

    raw_accounts = response.accounts if is_set(response.accounts) else ()
    accounts = [
        AuthAccount(
            label=a.label,
            description=a.description if is_set(a.description) else None,
            active=a.active if is_set(a.active) else None,
            name=a.name if is_set(a.name) else None,
            email=a.email if is_set(a.email) else None,
            organization=a.organization if is_set(a.organization) else None,
        )
        for a in raw_accounts
    ]
    match response.state:
        case "authenticated" | "unauthenticated" | "not_required" | "unknown" as state:
            return AuthStatus(state=state, accounts=accounts)
        case _:
            return AuthStatus(state="unknown", accounts=accounts)


def _acp_time(value: Any) -> datetime | None:
    from agentpool.agents.quota import parse_time

    if not isinstance(value, str):
        return None
    try:
        return parse_time(value)
    except ValueError:
        return None


def _optional[T](value: T | Any) -> T | None:
    """The value of an optional ACP field (None when omitted)."""
    return value if is_set(value) else None


def _acp_meter(meter: ACPQuotaMeter) -> QuotaMeter:
    from agentpool.agents.quota import QuotaMeter

    status = _optional(meter.status)
    return QuotaMeter(
        id=meter.meter_id,
        label=_optional(meter.label),
        used_percent=_optional(meter.used_percent),
        used=_optional(meter.used),
        limit=_optional(meter.limit),
        remaining=_optional(meter.remaining),
        unit=_optional(meter.unit),
        window=_optional(meter.window),
        resets_at=_acp_time(meter.resets_at),
        # Unknown statuses are shown neutrally: as no status
        status=status if status in ("ok", "warning", "exceeded") else None,
    )


def _acp_pool(pool: ACPQuotaPool) -> QuotaPool:
    from agentpool.agents.quota import QuotaPool

    match _optional(pool.state):
        case None:
            state = None
        case "available" | "exhausted" | "unavailable" as known:
            state = known
        case _:  # Unknown states (and extensions) mean unavailable
            state = "unavailable"
    return QuotaPool(
        id=pool.pool_id,
        label=_optional(pool.label),
        description=_optional(pool.description),
        state=state,
        meters=[_acp_meter(m) for m in pool.meters],
        url=_web_url(_optional(pool.url)),
    )


def _web_url(value: str | None) -> str | None:
    """A link the agent sent, if it is an ``http(s)`` one (it gets opened in a browser)."""
    if not value:
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    return value if parts.scheme in ("http", "https") and parts.netloc else None


def acp_to_native_quota(pools: Sequence[ACPQuotaPool]) -> QuotaStatus:
    """An ACP v2 quota snapshot (``quota/status`` result or update) as a ``QuotaStatus``.

    ACP has a usage page per pool; the snapshot's is the first one named.
    """
    from agentpool.agents.quota import QuotaStatus

    native = [_acp_pool(p) for p in pools]
    return QuotaStatus(pools=native, usage_url=next((p.url for p in native if p.url), None))


def acp_to_native_quota_exceeded(error: Error) -> QuotaExceeded | None:
    """The limit an ACP ``-32003`` (Quota exceeded) error names; None for other errors."""
    from aclientp.schema.v2 import QUOTA_EXCEEDED, QuotaExceededErrorData

    from agentpool.agents.quota import QuotaExceeded

    if error.code != QUOTA_EXCEEDED:
        return None
    data = _optional(error.data)
    if isinstance(data, QuotaExceededErrorData):
        pool_id, meter_id = _optional(data.pool_id), _optional(data.meter_id)
        resets_at = _acp_time(data.resets_at)
    elif isinstance(data, dict):
        pool_id, meter_id = data.get("poolId"), data.get("meterId")
        resets_at = _acp_time(data.get("resetsAt"))
    else:
        pool_id = meter_id = resets_at = None
    return QuotaExceeded(
        message=error.message,
        pool_id=pool_id if isinstance(pool_id, str) else None,
        meter_id=meter_id if isinstance(meter_id, str) else None,
        resets_at=resets_at,
    )


def _suggestion_to_text(blocks: Sequence[ContentBlock]) -> str:
    parts: list[str] = []
    for block in blocks:
        match block:
            case TextContent(text=text):
                parts.append(text)
            case ResourceLink(uri=uri, name=name, title=title):
                label = title if is_set(title) and title else name
                parts.append(f"[{label}]({uri})")
            case _:
                pass
    return "".join(parts)


@dataclass
class _TrackedToolCall:
    """Mutable state of one tool call across v2 ``tool_call_update`` patches."""

    tool_call_id: str
    name: str | None = None
    title: str | None = None
    kind: ToolKind = "other"
    status: str = "pending"
    content: list[ToolCallContentItem] = field(default_factory=list)
    locations: list[LocationContentItem] = field(default_factory=list)
    raw_input: dict[str, Any] = field(default_factory=dict)
    raw_output: Any = None
    completed: bool = False

    @property
    def effective_name(self) -> str:
        return self.name or self.title or "unknown"

    @property
    def effective_title(self) -> str:
        return self.title or self.name or "unknown"


@dataclass
class ACPStreamConverter:
    """Stateful per-turn converter from ACP v2 session updates to native events.

    Tracks tool calls across v2 ``tool_call_update`` patch upserts and
    ``tool_call_content_chunk`` appends, deduplicates ``compaction_update`` start
    events per ``compaction_id``, and avoids duplicating text between streamed
    message chunks and whole-message upserts.
    """

    session_id: str
    _tool_calls: dict[str, _TrackedToolCall] = field(default_factory=dict)
    _compaction_ids: set[str] = field(default_factory=set)
    _streamed_message_ids: set[str] = field(default_factory=set)

    def convert(self, update: SessionUpdate) -> list[RichAgentStreamEvent[str]]:  # noqa: PLR0911
        """Convert one ACP v2 session update to zero or more native events."""
        match update:
            case AgentMessageChunk(message_id=mid, content=TextContent(text=text)):
                self._streamed_message_ids.add(mid)
                return [PartDeltaEvent.text(index=0, content=text)]

            case AgentThoughtChunk(message_id=mid, content=TextContent(text=text)):
                self._streamed_message_ids.add(mid)
                return [PartDeltaEvent.thinking(index=0, content=text)]

            case AgentMessage(message_id=mid, content=content):
                if mid in self._streamed_message_ids or not is_set(content) or not content:
                    return []
                self._streamed_message_ids.add(mid)
                return [
                    PartDeltaEvent.text(index=0, content=block.text)
                    for block in content
                    if isinstance(block, TextContent)
                ]

            case AgentThought(message_id=mid, content=content):
                if mid in self._streamed_message_ids or not is_set(content) or not content:
                    return []
                self._streamed_message_ids.add(mid)
                return [
                    PartDeltaEvent.thinking(index=0, content=block.text)
                    for block in content
                    if isinstance(block, TextContent)
                ]

            case UserMessageChunk() | UserMessage():
                return []

            case ToolCallSessionUpdate() as tc_update:
                return self._convert_tool_call_update(tc_update)

            case ToolCallContentChunk(tool_call_id=tool_call_id, content=content):
                return self._convert_tool_call_content_chunk(tool_call_id, content)

            case PlanUpdate(plan=plan):
                return self._convert_plan_update(plan)

            case PlanRemoved():
                return [PlanUpdateEvent(entries=[])]

            case PromptSuggestionsUpdate(suggestions=suggestions):
                texts = [text for s in suggestions if (text := _suggestion_to_text(s.prompt))]
                return [PromptSuggestionEvent(suggestions=texts)]

            case CompactionUpdate() as compaction:
                return self._convert_compaction(compaction)

            case Notice(severity=raw_severity, title=title, description=raw_desc):
                description = raw_desc if is_set(raw_desc) else None
                match raw_severity:
                    case "info" | "warning" | "error" as severity:
                        return [
                            NoticeEvent(severity=severity, title=title, description=description)
                        ]
                    case _:
                        return [NoticeEvent(title=title, description=description)]

            case _:
                return []

    def _convert_tool_call_update(
        self, update: ToolCallSessionUpdate
    ) -> list[RichAgentStreamEvent[str]]:
        existing = self._tool_calls.get(update.tool_call_id)
        if existing is None:
            tc = _TrackedToolCall(tool_call_id=update.tool_call_id)
            self._apply_tool_call_patch(tc, update)
            self._tool_calls[update.tool_call_id] = tc
            events: list[RichAgentStreamEvent[str]] = [
                ToolCallStartEvent(
                    tool_call_id=tc.tool_call_id,
                    tool_name=tc.effective_name,
                    title=tc.effective_title,
                    kind=tc.kind,
                    content=list(tc.content),
                    locations=list(tc.locations),
                    raw_input=dict(tc.raw_input),
                )
            ]
            if tc.status in _TERMINAL_TOOL_STATUSES:
                tc.completed = True
                events.append(self._make_tool_complete(tc))
            return events

        self._apply_tool_call_patch(existing, update)
        if existing.status in _TERMINAL_TOOL_STATUSES:
            if existing.completed:
                return []
            existing.completed = True
            return [self._make_tool_complete(existing)]

        existing.completed = False
        has_content = is_set(update.content)
        return [
            ToolCallProgressEvent(
                tool_call_id=existing.tool_call_id,
                status=_to_native_tool_status(existing.status),
                title=update.title if is_set(update.title) else None,
                items=list(existing.content) if has_content else [],
                replace_content=has_content,
                message=(
                    str(update.raw_output)
                    if is_set(update.raw_output) and update.raw_output is not None
                    else None
                ),
            )
        ]

    def _apply_tool_call_patch(self, tc: _TrackedToolCall, update: ToolCallSessionUpdate) -> None:
        if is_set(update.name):
            tc.name = update.name
        if is_set(update.title):
            tc.title = update.title
        if is_set(update.kind):
            tc.kind = _to_native_tool_kind(update.kind)
        if is_set(update.status):
            # v2 spec: null resets status to "pending"
            tc.status = update.status or "pending"
        if is_set(update.content):
            tc.content = convert_acp_content(update.content) if update.content is not None else []
        if is_set(update.locations):
            tc.locations = (
                convert_acp_locations(update.locations) if update.locations is not None else []
            )
        if is_set(update.raw_input):
            tc.raw_input = update.raw_input if isinstance(update.raw_input, dict) else {}
        if is_set(update.raw_output):
            tc.raw_output = update.raw_output

    def _make_tool_complete(self, tc: _TrackedToolCall) -> ToolCallCompleteEvent:
        output = str(tc.raw_output) if tc.raw_output is not None else ""
        error: str | None = None
        if tc.status == "failed":
            error = output or "Tool call failed"
        elif tc.status == "cancelled":
            error = output or "Tool call cancelled"
        return ToolCallCompleteEvent(
            tool_call_id=tc.tool_call_id,
            tool_name=tc.effective_name,
            tool_input=dict(tc.raw_input),
            tool_result=output,
            agent_name="",  # Enriched by stream adapter
            message_id="",
            error=error,
        )

    def _convert_tool_call_content_chunk(
        self, tool_call_id: str, content: ToolCallContent
    ) -> list[RichAgentStreamEvent[str]]:
        items = convert_acp_content([content])
        existing = self._tool_calls.get(tool_call_id)
        if existing is None:
            tc = _TrackedToolCall(tool_call_id=tool_call_id, content=list(items))
            self._tool_calls[tool_call_id] = tc
            return [
                ToolCallStartEvent(
                    tool_call_id=tc.tool_call_id,
                    tool_name=tc.effective_name,
                    title=tc.effective_title,
                    content=list(items),
                )
            ]
        existing.content.extend(items)
        return [
            ToolCallProgressEvent(
                tool_call_id=tool_call_id,
                status=_to_native_tool_status(existing.status),
                items=items,
                replace_content=False,
            )
        ]

    def _convert_plan_update(self, plan: Any) -> list[RichAgentStreamEvent[str]]:
        from agentpool.utils.todos import PlanEntry

        match plan:
            case PlanItems(entries=entries):
                native_entries = [
                    PlanEntry(
                        content=e.content,
                        priority=_to_native_plan_priority(e.priority),
                        status=_to_native_plan_status(e.status),
                    )
                    for e in entries
                ]
                return [PlanUpdateEvent(entries=native_entries)]
            case PlanMarkdown(content=content):
                return [
                    PlanUpdateEvent(
                        entries=[
                            PlanEntry(content=content, priority="medium", status="in_progress")
                        ]
                    )
                ]
            case _:
                return []

    def _convert_compaction(self, update: CompactionUpdate) -> list[RichAgentStreamEvent[str]]:
        if is_set(update.status):
            status = update.status or "in_progress"
        elif update.compaction_id not in self._compaction_ids:
            status = "in_progress"
        else:
            return []

        match status:
            case "in_progress":
                if update.compaction_id in self._compaction_ids:
                    return []
                self._compaction_ids.add(update.compaction_id)
                return [CompactionEvent(session_id=self.session_id, phase="starting")]
            case "completed":
                return [CompactionEvent(session_id=self.session_id, phase="completed")]
            case "failed" | "cancelled":
                error = update.error if is_set(update.error) else None
                return [CompactionEvent(session_id=self.session_id, phase="failed", error=error)]
            case _:
                return []


def acp_to_native_event(update: SessionUpdate, session_id: str) -> RichAgentStreamEvent[Any] | None:
    """Convert a single ACP v2 session update to a native streaming event.

    Stateless convenience wrapper around :class:`ACPStreamConverter` for
    single-update conversions. For multi-update streams with tool call patches,
    prefer :class:`ACPStreamConverter`.
    """
    events = ACPStreamConverter(session_id=session_id).convert(update)
    return events[0] if events else None


@overload
def mcp_config_to_acp(config: StdioMCPServerConfig) -> McpServerStdio: ...


@overload
def mcp_config_to_acp(config: StreamableHTTPMCPServerConfig) -> McpServerHttp: ...


@overload
def mcp_config_to_acp(config: SSEMCPServerConfig) -> None: ...


@overload
def mcp_config_to_acp(config: MCPServerConfig) -> McpServer | None: ...


def mcp_config_to_acp(config: MCPServerConfig) -> McpServer | None:
    """Convert native MCPServerConfig to ACP v2 McpServer format.

    If the config has tool filtering (enabled_tools or disabled_tools),
    the server is wrapped with mcp-filter proxy to apply the filtering.
    SSE servers return ``None`` because ACP v2 does not support SSE MCP servers.

    Args:
        config: agentpool MCP server configuration

    Returns:
        ACP v2 McpServer instance, or None if the transport is unsupported in ACP v2
    """
    from agentpool_config.mcp_server import (
        SSEMCPServerConfig,
        StdioMCPServerConfig,
        StreamableHTTPMCPServerConfig,
    )

    if config.needs_tool_filtering():
        config = config.wrap_with_mcp_filter()

    match config:
        case StdioMCPServerConfig(command=command, args=args):
            envs = [EnvVariable(name=k, value=v) for k, v in config.get_env_vars().items()]
            return McpServerStdio(
                name=config.name or command,
                command=command,
                args=list(args) if args else [],
                env=envs,
            )

        case StreamableHTTPMCPServerConfig(url=url, resolved_headers=raw_headers):
            headers = [HttpHeader(name=k, value=v) for k, v in (raw_headers or {}).items()]
            return McpServerHttp(
                name=config.name or str(url),
                url=str(url),
                headers=headers or MISSING,
            )

        case SSEMCPServerConfig():
            return None

        case _ as unreachable:
            assert_never(unreachable)


# ============================================================================
# ACP Notifications -> ChatMessages Converter
# ============================================================================


@dataclass
class _PendingToolCall:
    """Tracks a tool call from start to completion during replay."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    result: Any = None
    completed: bool = False


@dataclass
class ACPMessageAccumulator:
    """Accumulates ACP v2 session updates into ChatMessage objects.

    Converts replayed ACP v2 session updates (from ``session/resume`` with
    ``replayFrom``) back into ChatMessage objects.

    The accumulator processes a stream of updates and groups them by role:
    - ``UserMessageChunk`` / ``UserMessage`` -> accumulates into ChatMessage with ``role="user"``
    - Agent message/thought/tool call updates -> accumulates into ``role="assistant"``

    Message boundaries occur when the role switches.
    """

    session_id: str | None = None
    """Optional session ID for generated messages."""

    agent_name: str | None = None
    """Optional agent name for generated messages."""

    model_name: str | None = None
    """Optional model name for generated messages."""

    _current_role: Literal["user", "assistant"] | None = field(default=None, repr=False)
    _text_buffer: list[str] = field(default_factory=list, repr=False)
    _thinking_buffer: list[str] = field(default_factory=list, repr=False)
    _pending_tool_calls: dict[str, _PendingToolCall] = field(default_factory=dict, repr=False)
    _completed_tool_calls: list[_PendingToolCall] = field(default_factory=list, repr=False)
    _messages: list[ChatMessage[str]] = field(default_factory=list, repr=False)
    _last_parent_id: str | None = field(default=None, repr=False)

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
            all_messages: list[ModelMessage] = []
            response_parts: list[ModelResponsePart] = []
            if self._thinking_buffer:
                thinking_content = "".join(self._thinking_buffer)
                response_parts.append(ThinkingPart(content=thinking_content))

            for tc in self._completed_tool_calls:
                call_part = ToolCallPart(
                    tool_name=tc.tool_name,
                    args=tc.args,
                    tool_call_id=tc.tool_call_id,
                )
                tool_call_response = ModelResponse(parts=[call_part], model_name=self.model_name)
                all_messages.append(tool_call_response)
                return_part = ToolReturnPart(
                    tool_name=tc.tool_name,
                    content=tc.result if tc.result is not None else "",
                    tool_call_id=tc.tool_call_id,
                )
                tool_return_request = ModelRequest(parts=[return_part])
                all_messages.append(tool_return_request)

            response_parts.extend(
                ToolCallPart(
                    tool_name=tc.tool_name,
                    args=tc.args,
                    tool_call_id=tc.tool_call_id,
                )
                for tc in self._pending_tool_calls.values()
            )

            if self._text_buffer:
                text_content = "".join(self._text_buffer)
                response_parts.append(TextPart(content=text_content))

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
        """Process a single ACP v2 session update."""
        match update:
            case UserMessageChunk(content=content_block):
                self._switch_role("user")
                if isinstance(content_block, TextContent):
                    self._text_buffer.append(content_block.text)

            case UserMessage(content=blocks):
                self._switch_role("user")
                if is_set(blocks):
                    self._text_buffer.clear()
                    if blocks:
                        self._text_buffer.extend(
                            b.text for b in blocks if isinstance(b, TextContent)
                        )

            case AgentMessageChunk(content=content_block):
                self._switch_role("assistant")
                if isinstance(content_block, TextContent):
                    self._text_buffer.append(content_block.text)

            case AgentMessage(content=blocks):
                self._switch_role("assistant")
                if is_set(blocks):
                    self._text_buffer.clear()
                    if blocks:
                        self._text_buffer.extend(
                            b.text for b in blocks if isinstance(b, TextContent)
                        )

            case AgentThoughtChunk(content=content_block):
                self._switch_role("assistant")
                if isinstance(content_block, TextContent):
                    self._thinking_buffer.append(content_block.text)

            case AgentThought(content=blocks):
                self._switch_role("assistant")
                if is_set(blocks):
                    self._thinking_buffer.clear()
                    if blocks:
                        self._thinking_buffer.extend(
                            b.text for b in blocks if isinstance(b, TextContent)
                        )

            case ToolCallSessionUpdate() as tc_update:
                self._switch_role("assistant")
                self._process_tool_call_update(tc_update)

            case ToolCallContentChunk():
                self._switch_role("assistant")

            case _:
                # Lifecycle / metadata updates (replay_complete, state_update,
                # config_option_update, usage_update, session_info_update, etc.)
                # do not start a message.
                pass

    def _process_tool_call_update(self, update: ToolCallSessionUpdate) -> None:
        tc_id = update.tool_call_id
        tc = self._pending_tool_calls.get(tc_id)
        if tc is None:
            name = (
                update.name
                if is_set(update.name) and update.name
                else update.title
                if is_set(update.title) and update.title
                else "unknown"
            )
            args = (
                update.raw_input
                if is_set(update.raw_input) and isinstance(update.raw_input, dict)
                else {}
            )
            tc = _PendingToolCall(tool_call_id=tc_id, tool_name=name, args=args)
            self._pending_tool_calls[tc_id] = tc
        else:
            if is_set(update.name) and update.name:
                tc.tool_name = update.name
            elif is_set(update.title) and update.title and tc.tool_name == "unknown":
                tc.tool_name = update.title
            if is_set(update.raw_input) and isinstance(update.raw_input, dict):
                tc.args = update.raw_input

        if is_set(update.raw_output) and update.raw_output is not None:
            tc.result = update.raw_output

        if is_set(update.status) and update.status in _TERMINAL_TOOL_STATUSES:
            tc.completed = True
            self._completed_tool_calls.append(tc)
            self._pending_tool_calls.pop(tc_id, None)

    def finalize(self) -> list[ChatMessage[str]]:
        """Finalize accumulation and return all messages."""
        self._finalize_current_message()
        return list(self._messages)


def acp_notifications_to_messages(
    notifications: Iterable[SessionUpdate],
    *,
    session_id: str | None = None,
    agent_name: str | None = None,
    model_name: str | None = None,
) -> list[ChatMessage[str]]:
    """Convert a sequence of ACP v2 session updates to ChatMessage objects.

    Args:
        notifications: Iterable of ACP v2 SessionUpdate objects
        session_id: Optional session ID for generated messages
        agent_name: Optional agent name for generated messages
        model_name: Optional model name for generated messages

    Returns:
        List of ChatMessage objects
    """
    accumulator = ACPMessageAccumulator(
        session_id=session_id,
        agent_name=agent_name,
        model_name=model_name,
    )
    for item in notifications:
        accumulator.process(item)
    return accumulator.finalize()
