"""Convert between Codex and AgentPool types.

Provides converters for:
- Event conversion (Codex streaming events -> AgentPool events)
- MCP server configs (Native configs -> Codex types)
"""

import base64
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, assert_never, overload

from codexed.helpers import kebab_to_camel
from codexed.models import (
    ThreadItemAgentMessage,
    ThreadItemCollabAgentToolCall,
    ThreadItemContextCompaction,
    ThreadItemDynamicToolCall,
    ThreadItemEnteredReviewMode,
    ThreadItemExitedReviewMode,
    ThreadItemPlan,
    ThreadItemReasoning,
    ThreadItemUserMessage,
    ThreadItemWebSearch,
)
from codexed.models.v2_protocol import SandboxPolicy
from pydantic import TypeAdapter
from pydantic_ai import (
    AudioUrl,
    BinaryContent,
    CachePoint,
    FileUrl,
    ImageUrl,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    RequestUsage,
    RunUsage,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    UploadedFile,
    UserContent,
    UserPromptPart,
)

from agentpool.agents.backend_position import BackendPosition
from agentpool.agents.codex_agent.own_turns import is_spoken, user_text
from agentpool.messaging import ChatMessage
from agentpool.sessions import SessionData
from agentpool.utils.pydantic_ai_helpers import get_builtin_tool_parts


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from codexed import SandboxMode
    from codexed.models import (
        ApprovalDecision,
        CollabAgentTool,
        ElicitationAction,
        GetAccountResponse,
        HttpMcpServer,
        InputModality,
        McpServerConfig,
        McpServerElicitationRequestParams,
        Model,
        StdioMcpServer,
        Thread,
        ThreadItem,
        TokenUsageBreakdown,
        Turn,
        TurnStatus,
        UserInput,
    )
    from codexed.request_handlers import ApprovalParams, ApprovalResponse
    from pydantic_ai import FinishReason

    from agentpool.agents.auth import AuthStatus
    from agentpool.agents.events import ToolCallContentItem, ToolCallStartEvent
    from agentpool.llm.model_info import Modality, ModelInfo as AgentModelInfo
    from agentpool.tools.base import ToolKind
    from agentpool.tools.decisions import ToolDecision
    from agentpool_config.mcp_server import (
        MCPServerConfig,
        SSEMCPServerConfig,
        StdioMCPServerConfig,
        StreamableHTTPMCPServerConfig,
    )


COLLAB_TITLES: dict[CollabAgentTool, str] = {
    "spawnAgent": "Start a subagent",
    "sendInput": "Message a subagent",
    "resumeAgent": "Resume a subagent",
    "wait": "Wait for subagents",
    "closeAgent": "Close a subagent",
    "sendMessage": "Message a subagent",
    "followupTask": "Give a subagent another task",
    "interruptAgent": "Interrupt a subagent",
    "listAgents": "List subagents",
}
"""Titles of the calls Codex manages its subagents with."""

MAX_TITLE_PATHS = 3
"""Most files named in the title of a file change."""

_MODALITY_MAP: dict[InputModality, Modality] = {"text": "text", "image": "image"}


def to_auth_status(response: GetAccountResponse) -> AuthStatus:
    from codexed.models.v2_protocol import (
        AmazonBedrockAccount,
        ApiKeyAccount,
        ChatgptAccount,
        GcpAccount,
    )

    from agentpool.agents.auth import AuthAccount, AuthStatus

    match response.account:
        case None if response.requires_openai_auth:
            return AuthStatus(state="unauthenticated")
        case None:
            return AuthStatus(state="not_required")
        case ApiKeyAccount():
            account = AuthAccount(label="OpenAI API key", active=True)
        case ChatgptAccount(email=email, plan_type=plan_type, workspace_name=workspace):
            account = AuthAccount(
                label=f"ChatGPT {plan_type}", active=True, email=email, organization=workspace
            )
        case AmazonBedrockAccount():
            account = AuthAccount(label="Amazon Bedrock", active=True)
        case GcpAccount():
            account = AuthAccount(label="Google Cloud Vertex AI", active=True)
        case _ as unreachable:
            assert_never(unreachable)
    return AuthStatus(state="authenticated", accounts=[account])


def approval_response(data: ApprovalParams, decision: ToolDecision) -> ApprovalResponse:
    """Codex's answer for the user's ``decision`` on an approval request.

    Always for this once: a decision for the session is kept by the session itself.
    """
    from codexed.models import (
        CommandExecutionRequestApprovalParams,
        CommandExecutionRequestApprovalResponse,
        FileChangeRequestApprovalParams,
        FileChangeRequestApprovalResponse,
        GrantedPermissionProfile,
        PermissionsRequestApprovalParams,
        PermissionsRequestApprovalResponse,
        SkillRequestApprovalParams,
        SkillRequestApprovalResponse,
    )

    answer: ApprovalDecision = elicitation_action(decision)
    match data:
        case CommandExecutionRequestApprovalParams():
            return CommandExecutionRequestApprovalResponse(decision=answer)
        case FileChangeRequestApprovalParams():
            return FileChangeRequestApprovalResponse(decision=answer)
        case PermissionsRequestApprovalParams(permissions=requested):
            granted = GrantedPermissionProfile()  # Nothing
            if answer == "accept":
                granted = GrantedPermissionProfile.from_request(requested)
            return PermissionsRequestApprovalResponse(permissions=granted)
        case SkillRequestApprovalParams():
            return SkillRequestApprovalResponse(decision="allow" if answer == "accept" else "deny")
        case _ as unreachable:
            assert_never(unreachable)


def elicitation_action(decision: ToolDecision) -> ElicitationAction:
    """The user's ``decision`` in the words approvals and elicitations share."""
    from agentpool.tools.decisions import Approve, Deny

    match decision:
        case Approve():
            return "accept"
        case Deny(stop=True):
            return "cancel"
        case Deny():
            return "decline"
        case _ as unreachable:
            assert_never(unreachable)


@dataclass(frozen=True)
class McpToolApproval:
    """An MCP server's tool Codex wants to call."""

    tool_name: str
    """With its server's, as a decision for the session is for this tool only."""
    tool_input: dict[str, Any]
    description: str
    can_allow_always: bool
    """Whether Codex offers to remember the approval in its configuration."""


def mcp_tool_approval(data: McpServerElicitationRequestParams) -> McpToolApproval | None:
    """The tool an elicitation asks to approve (None: it asks for something else).

    Codex asks for approval of MCP tools with an elicitation of its own, without fields.
    """
    match data.meta:
        case {"codex_approval_kind": "mcp_tool_call", "tool_name": str(tool), **rest}:
            match rest.get("tool_params"):
                case dict() as tool_input:
                    pass
                case _:
                    tool_input = {}
            match rest.get("persist"):
                case list() as offered:
                    can_allow_always = "always" in offered
                case offered:
                    can_allow_always = offered == "always"
            name = f"{data.server_name}/{tool}"
            return McpToolApproval(name, tool_input, data.message, can_allow_always)
        case _:
            return None


def to_finish_reason(status: TurnStatus) -> FinishReason:
    """Convert Codex TurnStatusValue to pydantic-ai FinishReason."""
    match status:
        case "completed":
            return "stop"
        case "interrupted":
            return "stop"
        case "failed":
            return "error"
        case "inProgress":
            return "stop"


def to_sandbox_policy(mode: SandboxMode) -> SandboxPolicy:
    """The sandbox policy ``mode`` stands for (with Codex's defaults)."""
    policy: SandboxPolicy = TypeAdapter(SandboxPolicy).validate_python({
        "type": kebab_to_camel(mode)
    })
    return policy


def to_run_usage(usage: TokenUsageBreakdown) -> RunUsage:
    """Usage of one model request (Codex's ``last``) as a run of that request."""
    return RunUsage(requests=1) + to_request_usage(usage)


def to_request_usage(usage: TokenUsageBreakdown) -> RequestUsage:
    # OpenAI's convention matches pydantic-ai's: cached input is inside ``input_tokens``,
    # reasoning inside ``output_tokens``
    return RequestUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cached_input_tokens,
        output_reasoning_tokens=usage.reasoning_output_tokens,
    )


@overload
def mcp_config_to_codex(config: StdioMCPServerConfig) -> tuple[str, StdioMcpServer]: ...


@overload
def mcp_config_to_codex(config: SSEMCPServerConfig) -> tuple[str, HttpMcpServer]: ...


@overload
def mcp_config_to_codex(
    config: StreamableHTTPMCPServerConfig,
) -> tuple[str, HttpMcpServer]: ...


@overload
def mcp_config_to_codex(config: MCPServerConfig) -> tuple[str, McpServerConfig]: ...


def mcp_config_to_codex(config: MCPServerConfig) -> tuple[str, McpServerConfig]:
    """Convert native MCPServerConfig to (name, Codex McpServerConfig) tuple.

    Args:
        config: Native MCP server configuration

    Returns:
        Tuple of (server name, Codex-compatible MCP server configuration)
    """
    from codexed.models import HttpMcpServer, StdioMcpServer

    from agentpool_config.mcp_server import (
        SSEMCPServerConfig,
        StdioMCPServerConfig,
        StreamableHTTPMCPServerConfig,
    )

    # Name should not be None by the time we use it
    server_name = config.name or f"server_{id(config)}"
    server: McpServerConfig
    match config:
        case StdioMCPServerConfig(command=command, args=args, env=env):
            server = StdioMcpServer(command=command, args=args, env=env)
        # Codex uses its HTTP transport for SSE too
        case SSEMCPServerConfig(url=url, resolved_headers=headers):
            server = HttpMcpServer(url=str(url), http_headers=headers)
        case StreamableHTTPMCPServerConfig(url=url, resolved_headers=headers):
            server = HttpMcpServer(url=str(url), http_headers=headers)
        case _ as unreachable:
            assert_never(unreachable)
    server.enabled = config.enabled
    server.enabled_tools = config.enabled_tools
    server.disabled_tools = config.disabled_tools
    # Only what the user set: else Codex's own defaults (longer for tool calls)
    if "init_timeout" in config.model_fields_set:
        server.startup_timeout_sec = config.init_timeout
    if "timeout" in config.model_fields_set:
        server.tool_timeout_sec = config.timeout
    return server_name, server


def to_model_info(model_data: Model, provider: str = "openai") -> AgentModelInfo:
    from agentpool.llm.model_info import ModelInfo as AgentModelInfo

    model_id = model_data.model or model_data.id
    return AgentModelInfo(
        id=model_id,
        name=model_data.display_name or model_data.id,
        provider=provider,
        description=model_data.description or None,
        id_override=model_id,
        input_modalities={_MODALITY_MAP[m] for m in model_data.input_modalities or []},
        metadata={
            k: v
            for k, v in {
                "hidden": model_data.hidden or None,
                "is_default": model_data.is_default or None,
                "upgrade": model_data.upgrade,
                "supports_personality": model_data.supports_personality or None,
            }.items()
            if v is not None
        },
    )


def to_session_data(thread_data: Thread, agent_name: str, cwd: str | None) -> SessionData:
    created_at = datetime.fromtimestamp(thread_data.created_at, tz=UTC)
    return SessionData(
        session_id=thread_data.id,
        agent_name=agent_name,
        cwd=thread_data.cwd or cwd,
        created_at=created_at,
        last_active=created_at,  # Codex doesn't track separate last_active
        metadata={"title": thread_data.preview} if thread_data.preview else {},
    )


def user_content_to_codex(content: Sequence[UserContent]) -> Iterator[UserInput]:
    """Convert pydantic-ai UserContent list to Codex UserInput list.

    Codex takes text, images and audio. Other text files become text; what it can't take
    (PDFs, videos) is named, so neither the model nor the user takes it as read.
    """
    from codexed.models import TextUserInput
    from codexed.models.v2_protocol import (
        AudioUserInputUrlUserInput as AudioUserInput,
        UrlUserInput,
    )

    for item in content:
        match item:
            case str(text) | TextContent(content=text):
                yield TextUserInput(text=text)
            case ImageUrl(url=url):
                yield UrlUserInput(url=url)
            case AudioUrl(url=url):
                yield AudioUserInput(url=url)
            case BinaryContent(is_image=True):
                yield UrlUserInput(url=item.data_uri)
            case BinaryContent(is_audio=True):
                yield AudioUserInput(url=item.data_uri)
            case BinaryContent(media_type=media_type, data=data) if media_type.startswith("text/"):
                text = data.decode(errors="replace")
                yield TextUserInput(text=f'<context ref="{item.identifier}">\n{text}\n</context>')
            case FileUrl(url=url):
                yield TextUserInput(text=f"[Attached, but not readable here: {url}]")
            case BinaryContent(media_type=media_type) | UploadedFile(media_type=media_type):
                name = f"{item.identifier} ({media_type})"
                yield TextUserInput(text=f"[Attached, but not readable here: {name}]")
            case CachePoint():
                pass
            case _ as unreachable:
                assert_never(unreachable)


def item_error(item: ThreadItem) -> str | None:  # noqa: PLR0911
    """Error message of a completed tool-like thread item (None if it succeeded)."""
    from codexed.models import (
        ThreadItemCommandExecution,
        ThreadItemFileChange,
        ThreadItemImageGeneration,
        ThreadItemMcpToolCall,
    )

    match item:
        case ThreadItemCommandExecution(status="declined"):
            return "Command was declined"
        case ThreadItemCommandExecution(status="failed", exit_code=exit_code):
            return f"Command failed (exit code {exit_code})"
        case ThreadItemFileChange(status="declined"):
            return "File change was declined"
        case ThreadItemFileChange(status="failed"):
            return "File change failed"
        case ThreadItemMcpToolCall(error=error) if error is not None:
            return error.message
        case ThreadItemMcpToolCall(status="failed"):
            return "MCP tool call failed"
        case ThreadItemDynamicToolCall(success=False):
            return "Tool call failed"
        case ThreadItemImageGeneration(failure=failure) if failure is not None:
            return f"Image generation failed ({failure.type})"
        case ThreadItemCollabAgentToolCall(status="failed"):
            return "Subagent call failed"
        case _:
            return None


async def _format_tool_result(item: ThreadItem) -> str | list[str | BinaryContent]:
    """Format tool result from a completed ThreadItem.

    Args:
        item: Completed thread item

    Returns:
        Formatted result string, or list of content items for MCP tool results.
    """
    from codexed.models import (
        ThreadItemCommandExecution,
        ThreadItemFileChange,
        ThreadItemImageGeneration,
        ThreadItemMcpToolCall,
    )

    from agentpool.mcp_server.conversions import from_mcp_content

    match item:
        case ThreadItemCommandExecution(aggregated_output=output):
            return f"```\n{output}\n```" if output else ""
        case ThreadItemFileChange(changes=changes):
            # Format file changes with their diffs
            parts = []
            for change in changes:
                parts.append(f"{change.kind.type.upper()}: {change.path}")
                if change.diff:
                    parts.append(change.diff)
            return "\n".join(parts)
        case ThreadItemMcpToolCall(result=result) if result and result.content:
            return await from_mcp_content(result.content)
        case ThreadItemMcpToolCall(error=error) if error:
            return f"Error: {error.message}"
        case ThreadItemImageGeneration(result=data, saved_path=path) if data:
            image = BinaryContent(base64.b64decode(data), media_type=_image_type(data))
            return [f"Image saved to {path}", image] if path else [image]
        case _:
            return ""


def _image_type(base64_data: str) -> str:
    """Media type of a generated image, from its first bytes (PNG unless known better)."""
    if base64_data.startswith("/9j/"):
        return "image/jpeg"
    return "image/webp" if base64_data.startswith("UklGR") else "image/png"


def tool_start(item: ThreadItem) -> ToolCallStartEvent | None:
    """The start of a tool-like item, with what clients show of it (None for other items)."""
    from codexed.models import (
        ThreadItemCommandExecution,
        ThreadItemFileChange,
        ThreadItemImageView,
        ThreadItemMcpToolCall,
        ThreadItemSubAgentActivity,
    )

    from agentpool.agents.codex_agent.patches import proposed_changes
    from agentpool.agents.events import LocationContentItem, ToolCallStartEvent

    if (part := _thread_item_to_tool_call_part(item)) is None:
        return None
    kind: ToolKind = "other"
    content: list[ToolCallContentItem] = []
    locations: list[LocationContentItem] = []
    match item:
        case ThreadItemCommandExecution(command=command):
            title = f"Execute: {command}"
            kind = "execute"
        case ThreadItemFileChange(changes=changes):
            paths = [c.path for c in changes]
            title = f"Edit: {', '.join(paths[:MAX_TITLE_PATHS])}"
            if (more := len(paths) - MAX_TITLE_PATHS) > 0:
                title += f" (+{more} more)"
            kind = "edit"
            content = [*proposed_changes(changes)]
            locations = [LocationContentItem(path=path) for path in paths]
        case ThreadItemMcpToolCall(tool=tool):
            title = f"Call {tool}"
        case ThreadItemWebSearch(query=query):
            title = f"Search: {query}" if query else "Search the web"
            kind = "fetch"
        case ThreadItemImageView(path=path):
            title = f"View {path}"
            kind = "read"
            locations = [LocationContentItem(path=path)]
        case ThreadItemCollabAgentToolCall(tool=tool):
            title = COLLAB_TITLES[tool]
        case ThreadItemSubAgentActivity(agent_path=path, kind=activity):
            title = f"Subagent {path.rsplit('/', 1)[-1]} {activity}"
        case _:
            title = f"Call {part.tool_name}"
    return ToolCallStartEvent(
        tool_call_id=part.tool_call_id,
        tool_name=part.tool_name,
        title=title,
        kind=kind,
        content=content,
        locations=locations,
        raw_input=part.args_as_dict(),
    )


def _thread_item_to_tool_call_part(item: ThreadItem) -> ToolCallPart | NativeToolCallPart | None:  # noqa: PLR0911
    """Convert a ThreadItem to a ToolCallPart or NativeToolCallPart.

    Codex built-in tools (bash, file changes, web search, etc.) are converted to
    NativeToolCallPart since they're provided by the remote Codex agent.
    MCP tools are converted to ToolCallPart (they may be from local ToolBridge).

    Args:
        item: Thread item from Codex

    Returns:
        ToolCallPart for MCP tools, NativeToolCallPart for Codex built-ins, or None
    """
    from codexed.models import (
        ThreadItemCommandExecution,
        ThreadItemFileChange,
        ThreadItemFunctionCallOutput,
        ThreadItemHookPrompt,
        ThreadItemImageGeneration,
        ThreadItemImageView,
        ThreadItemMcpToolCall,
        ThreadItemSleep,
        ThreadItemSubAgentActivity,
        ThreadItemWebSearch,
    )

    match item:
        case ThreadItemImageGeneration(id=tc_id, revised_prompt=prompt):
            return NativeToolCallPart(
                tool_name="image_generation",
                args={"prompt": prompt} if prompt else {},
                tool_call_id=tc_id,
            )
        case ThreadItemSubAgentActivity(kind="completed" | "interrupted"):
            return None  # No call of the model's: the end of the subagent's task
        case ThreadItemSubAgentActivity(id=tc_id, agent_path=agent_path, kind=kind):
            return NativeToolCallPart(
                tool_name="subagent",
                args={"agent_path": agent_path, "kind": kind},
                tool_call_id=tc_id,
            )
        case ThreadItemFunctionCallOutput() | ThreadItemHookPrompt() | ThreadItemSleep():
            return None
        case ThreadItemCommandExecution(id=tc_id):
            return NativeToolCallPart(
                tool_name="bash",
                args=item.inferred_arguments,
                tool_call_id=tc_id,
            )
        case ThreadItemFileChange(id=tc_id):
            return NativeToolCallPart(
                tool_name="file_change",
                args=item.inferred_arguments,
                tool_call_id=tc_id,
            )
        case ThreadItemWebSearch(id=tc_id):
            return NativeToolCallPart(
                tool_name="web_search",
                args=item.inferred_arguments,
                tool_call_id=tc_id,
            )
        case ThreadItemImageView(id=tc_id):
            return NativeToolCallPart(
                tool_name="image_view",
                args=item.inferred_arguments,
                tool_call_id=tc_id,
            )
        case ThreadItemCollabAgentToolCall(id=tc_id):
            return NativeToolCallPart(
                tool_name="subagent",
                args=item.inferred_arguments,
                tool_call_id=tc_id,
            )
        case (
            ThreadItemMcpToolCall(id=id_, tool=tool, arguments=arguments)
            | ThreadItemDynamicToolCall(id=id_, tool=tool, arguments=arguments)
        ):
            # TODO: Distinguish between local (ToolBridge) and remote MCP tools
            # Currently all MCP tools use ToolCallPart, but ideally:
            # - Tools from AgentPool's ToolBridge → ToolCallPart (our tools)
            # - Tools from Codex's own MCP servers → NativeToolCallPart (their tools)
            # This requires tracking which tools came from ToolBridge vs Codex config
            return ToolCallPart(tool_name=tool, args=arguments or {}, tool_call_id=id_)
        case (
            ThreadItemAgentMessage()
            | ThreadItemContextCompaction()
            | ThreadItemUserMessage()
            | ThreadItemReasoning()
            | ThreadItemPlan()
            | ThreadItemEnteredReviewMode()
            | ThreadItemExitedReviewMode()
        ):
            return None
        case _ as unreachable:
            assert_never(unreachable)


def _user_input_to_content(inp: UserInput) -> UserContent:  # noqa: PLR0911
    """Convert Codex UserInput to pydantic-ai UserContent."""
    from codexed.models import (
        LocalImageUserInput,
        MentionUserInput,
        SkillUserInput,
        TextUserInput,
    )
    from codexed.models.v2_protocol import (
        AudioUserInputFileIdUserInput,
        AudioUserInputUrlUserInput,
        FileIdUserInput,
        LocalAudioUserInput,
        UrlUserInput,
    )

    match inp:
        case TextUserInput(text=text):
            return text
        case UrlUserInput(url=url):
            return ImageUrl(url=url)
        case LocalImageUserInput(path=path):
            return ImageUrl(url=f"file://{path}")
        case AudioUserInputUrlUserInput(url=url):
            return AudioUrl(url=url)
        case LocalAudioUserInput(path=path):
            return AudioUrl(url=f"file://{path}")
        case FileIdUserInput(file_id=file_id):
            return f"[image file: {file_id}]"
        case AudioUserInputFileIdUserInput(file_id=file_id):
            return f"[audio file: {file_id}]"
        case SkillUserInput(name=name):
            return f"[Skill: {name}]"
        case MentionUserInput(name=name):
            return f"@{name}"
        case _ as unreachable:
            assert_never(unreachable)


def _turn_to_chat_messages(  # noqa: PLR0915
    turn: Turn, thread_id: str
) -> list[ChatMessage[list[UserContent]]]:
    """Convert one Turn to ChatMessages (user and optionally assistant).

    Each ThreadItem in the turn becomes one "conversational beat" in the assistant
    message's messages list (one ModelResponse per item).

    Args:
        turn: Single Turn from Codex thread
        thread_id: The thread it is from

    Returns:
        List of ChatMessages - always includes user message, assistant message
        only if there are assistant responses (handles interrupted/incomplete turns)
    """
    from codexed.models import (
        ThreadItemAgentMessage,
        ThreadItemCollabAgentToolCall,
        ThreadItemCommandExecution,
        ThreadItemEnteredReviewMode,
        ThreadItemExitedReviewMode,
        ThreadItemFileChange,
        ThreadItemFunctionCallOutput,
        ThreadItemHookPrompt,
        ThreadItemImageGeneration,
        ThreadItemImageView,
        ThreadItemMcpToolCall,
        ThreadItemReasoning,
        ThreadItemSleep,
        ThreadItemSubAgentActivity,
        ThreadItemUserMessage,
        ThreadItemWebSearch,
    )
    from codexed.models.v2_protocol import InputTextFunctionCallOutputContentItem

    user_content: list[UserContent] = []
    assistant_responses: list[ModelRequest | ModelResponse] = []  # One per ThreadItem
    last_text = ""  # The answer of a turn in plan mode is its plan

    for item in turn.items:
        match item:
            case ThreadItemUserMessage() if is_spoken(item):
                if text := user_text(item):
                    user_content.append(text)
            case ThreadItemUserMessage(content=msg_content):
                user_content.extend(_user_input_to_content(i) for i in msg_content)
            case ThreadItemFunctionCallOutput(
                kind="delegation" | "automation", output=output_body
            ):  # Sent instead of a user message: by another thread or a schedule
                if isinstance(output_body, str):
                    user_content.append(output_body)
                else:
                    user_content.extend(
                        part.text
                        for part in output_body
                        if isinstance(part, InputTextFunctionCallOutputContentItem)
                    )
            case ThreadItemAgentMessage(text=text) | ThreadItemPlan(text=text):
                assistant_responses.append(ModelResponse(parts=[TextPart(content=text)]))
                last_text = text
            case ThreadItemReasoning(summary=summary):
                # summary is list[str] - create one ThinkingPart per summary item
                # But we want one ModelResponse per ThreadItem, so combine them
                thinking_parts = [ThinkingPart(content=s) for s in summary]
                assistant_responses.append(ModelResponse(parts=thinking_parts))
            case ThreadItemCommandExecution(id=tc_id, aggregated_output=out):
                output = out or ""
                parts = get_builtin_tool_parts(
                    tool_name="bash",
                    args=item.inferred_arguments,
                    tc_id=tc_id,
                    content=output,
                )
                assistant_responses.append(ModelResponse(parts=parts))

            case ThreadItemFileChange(id=tc_id):
                parts = get_builtin_tool_parts(
                    tool_name="edit",
                    args=item.inferred_arguments,
                    tc_id=tc_id,
                    content="Edit successful.",
                )
                assistant_responses.append(ModelResponse(parts=parts))

            case ThreadItemMcpToolCall(result=mcp_result, arguments=mcp_args, id=tc_id, tool=tool):
                result_text = ""
                if mcp_result and mcp_result.content:
                    texts = [str(b.model_dump().get("text", "")) for b in mcp_result.content]
                    result_text = " ".join(texts)
                args = mcp_args or {}
                parts = get_builtin_tool_parts(
                    tool_name=tool, args=args, tc_id=tc_id, content=result_text
                )
                assistant_responses.append(ModelResponse(parts=parts))

            case ThreadItemDynamicToolCall(
                content_items=items,
                arguments=args,
                id=tc_id,
                tool=tool,
            ):
                result_text = ""
                if items:
                    texts = [str(b.model_dump().get("text", "")) for b in items]
                    result_text = " ".join(texts)
                parts = get_builtin_tool_parts(
                    tool_name=tool, args=args or {}, tc_id=tc_id, content=result_text
                )
                assistant_responses.append(ModelResponse(parts=parts))

            case ThreadItemWebSearch(query=query, id=tc_id):
                parts = get_builtin_tool_parts(
                    tool_name="web_search",
                    args={"query": query},
                    tc_id=tc_id,
                    content="Search completed",
                )
                assistant_responses.append(ModelResponse(parts=parts))

            case ThreadItemImageView(path=path, id=tc_id):
                parts = get_builtin_tool_parts(
                    tool_name="view_image",
                    args={"path": path},
                    tc_id=tc_id,
                    content="Image viewed",
                )
                assistant_responses.append(ModelResponse(parts=parts))

            case ThreadItemEnteredReviewMode(review=review):
                tp = TextPart(content=f"Entered review mode: {review}")
                assistant_responses.append(ModelResponse(parts=[tp]))

            case ThreadItemExitedReviewMode(review=review):
                tp = TextPart(content=f"Exited review mode: {review}")
                assistant_responses.append(ModelResponse(parts=[tp]))

            case ThreadItemCollabAgentToolCall(tool=tool, id=tc_id, agents_states=agents_states):
                # Get first agent state from the dict, if any
                first_state = next(iter(agents_states.values()), None)
                status = first_state.status if first_state else "unknown"
                parts = get_builtin_tool_parts(
                    tool_name="collab_agent",
                    args=item.inferred_arguments,
                    tc_id=tc_id,
                    content=f"Status: {status}",
                )
                assistant_responses.append(ModelResponse(parts=parts))
            case ThreadItemImageGeneration(id=tc_id, revised_prompt=prompt, saved_path=path):
                parts = get_builtin_tool_parts(
                    tool_name="image_generation",
                    args={"prompt": prompt} if prompt else {},
                    tc_id=tc_id,
                    content=f"Image saved to {path}" if path else "Image generated",
                )
                assistant_responses.append(ModelResponse(parts=parts))

            case ThreadItemSubAgentActivity(kind="completed" | "interrupted"):
                pass  # The end of the subagent's task, no call
            case ThreadItemSubAgentActivity(id=tc_id, agent_path=agent_path, kind=kind):
                parts = get_builtin_tool_parts(
                    tool_name="subagent",
                    args={"agent_path": agent_path, "kind": kind},
                    tc_id=tc_id,
                    content=f"Subagent {kind}",
                )
                assistant_responses.append(ModelResponse(parts=parts))

            case (
                ThreadItemContextCompaction()
                | ThreadItemFunctionCallOutput()
                | ThreadItemHookPrompt()
                | ThreadItemSleep()
            ):
                pass
            case _ as unreachable:
                assert_never(unreachable)

    result: list[ChatMessage[Any]] = []
    if user_content:  # Codex goes on with a goal without any
        user_msg = ChatMessage[list[UserContent]](
            content=user_content,
            role="user",
            message_id=f"{turn.id}-user",
            messages=[ModelRequest(parts=[UserPromptPart(content=user_content)])],
        )
        result.append(user_msg)

    # Create assistant message only if there are assistant responses
    if assistant_responses:
        assistant_msg = ChatMessage[str](
            content=turn.final_response or last_text,
            role="assistant",
            message_id=f"{turn.id}-assistant",
            messages=assistant_responses,
            metadata=BackendPosition(thread_id, turn.id).metadata(),
        )
        result.append(assistant_msg)

    return result


def turns_to_chat_messages(
    turns: list[Turn], thread_id: str
) -> list[ChatMessage[list[UserContent]]]:
    """Convert Codex turns to ChatMessage list for session loading.

    Each turn that shows something produces one or two ChatMessages:
    - User message (if present: a turn Codex started itself may have none) with content as
      list[UserContent] (proper types for images etc.)
    - Assistant message (if present) with content as display text, plus messages field
      containing the full ModelMessage structure. Each ThreadItem becomes one
      "conversational beat" (one ModelResponse in the messages list).

    Handles incomplete/interrupted turns that may only have user content.

    Args:
        turns: List of Turn objects from Codex thread
        thread_id: The thread they are from

    Returns:
        List of ChatMessages with proper content types and model messages
    """
    return [msg for turn in turns for msg in _turn_to_chat_messages(turn, thread_id)]


MANAGED_THREAD_OPTIONS = frozenset({
    "thread_id",
    "path",
    "cwd",
    "model",
    "base_instructions",
    "developer_instructions",
    "sandbox",
    "approval_policy",
    "personality",
    "mcp_servers",
    "last_turn_id",
    "before_turn_id",
    "exclude_turns",
})
"""``thread/start`` (resume, fork) parameters agentpool sets itself, or per call."""


def _codex_namespace() -> dict[str, Any]:
    """Where the codexed signatures' type names resolve (they name them for type checking)."""
    import importlib
    import pkgutil

    import codexed
    import codexed.models

    namespace: dict[str, Any] = {k: getattr(codexed, k) for k in dir(codexed)}
    for name in ("codexed.client.client", "codexed.client.session"):
        namespace |= vars(importlib.import_module(name))
    for module in pkgutil.iter_modules(codexed.models.__path__):
        namespace |= vars(importlib.import_module(f"codexed.models.{module.name}"))
    return namespace


def codex_thread_options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Pass-through ``thread/start`` parameters, converted to codexed's types.

    Raises:
        ValueError: An unknown or agentpool-managed parameter, or a value of the wrong type
    """
    if not raw:
        return {}
    from codexed.client.client import CodexClient

    from agentpool.agents.backend_options import check_backend_options, parameter_types

    fields = parameter_types(CodexClient.thread_start, _codex_namespace())
    return check_backend_options(
        raw, fields, managed=MANAGED_THREAD_OPTIONS, backend="Codex thread/start"
    )


def options_taken_by(method: Callable[..., Any], options: Mapping[str, Any]) -> dict[str, Any]:
    """The ``options`` that ``method`` takes as keyword parameters (resume and fork take less)."""
    from agentpool.utils.signatures import get_forwardref_signature

    parameters = get_forwardref_signature(method).parameters
    return {name: value for name, value in options.items() if name in parameters}
