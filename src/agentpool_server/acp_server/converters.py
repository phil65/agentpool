"""Content conversion utilities for ACP v2 integration.

This module handles conversion between pydantic-ai / agentpool formats and ACP v2
protocol content blocks, MCP server configs, config options, auth status, quota, and usage.
"""

import base64
from dataclasses import dataclass, field
from datetime import UTC
import difflib
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING, Any, assert_never, overload

from aclientp.exceptions import RequestError
from aclientp.schema.v2 import (
    QUOTA_EXCEEDED,
    AudioContent,
    AuthAccount,
    AuthStatusResponse,
    BlobResourceContents,
    CumulativeUsage,
    EmbeddedResource,
    Error,
    ImageContent,
    McpServerAcp,
    McpServerHttp,
    McpServerStdio,
    ModelUsage,
    QuotaExceededErrorData,
    QuotaMeter,
    QuotaPool,
    ResourceLink,
    SelectSessionConfigOption,
    SessionConfigSelectOption,
    SessionInfo,
    SkillReference,
    TextContent,
    TextResourceContents,
    UnknownContent,
    UnknownMcpServer,
    Usage,
    is_set,
)
from pydantic import MISSING, HttpUrl
from pydantic_ai import BinaryContent, BinaryImage
from pydantic_ai.messages import _document_format_lookup
from pydantic_ai.usage import RunUsage

from agentpool.log import get_logger
from agentpool.utils.pydantic_ai_helpers import (
    format_uri_as_link,
    get_file_url_obj,
    uri_to_path_reference,
)
from agentpool_config.mcp_server import (
    AcpMCPServerConfig,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
)


if TYPE_CHECKING:
    from datetime import datetime

    from aclientp.schema.v2 import ContentBlock, McpServer, SystemPrompt
    from fsspec.asyn import AsyncFileSystem
    from pydantic_ai import UserContent
    from pydantic_ai.usage import UsageBase

    from agentpool.agents.auth import AuthStatus
    from agentpool.agents.events.events import FileChangeStatus
    from agentpool.agents.modes import ModeCategory, ModeInfo
    from agentpool.agents.quota import (
        QuotaExceeded,
        QuotaMeter as NativeQuotaMeter,
        QuotaPool as NativeQuotaPool,
        QuotaStatus,
    )
    from agentpool.common_types import PathReference
    from agentpool.sessions import SessionData
    from agentpool_config.mcp_server import AnyMCPServerConfig

logger = get_logger(__name__)


def given[T](value: T | None) -> T | Any:
    """Return ``MISSING`` when ``value`` is None, otherwise ``value``."""
    return MISSING if value is None else value


def _patch_path(path: str) -> str:
    """``path`` as patch headers have it: with forward slashes, relative."""
    if PureWindowsPath(path).drive:
        path = PureWindowsPath(path).as_posix()
    return path.lstrip("/")


def git_patch(path: str, old_text: str | None, new_text: str) -> str:
    """A ``diff --git`` section for one file, as v2's ``git_patch`` format expects."""
    rel = _patch_path(path)
    old_lines = (old_text or "").splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    header = [f"diff --git a/{rel} b/{rel}\n"]
    if old_text is None:
        header.append("new file mode 100644\n")
    body = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile="/dev/null" if old_text is None else f"a/{rel}",
        tofile=f"b/{rel}",
    )
    # difflib leaves a last line without newline unterminated, gluing the next line to
    # it; git marks such a line instead.
    lines = [
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n" for line in body
    ]
    return "".join([*header, *lines])


def to_git_patch(path: str, patch: str, status: FileChangeStatus) -> str | None:
    """A unified diff of one file as a ``diff --git`` section (None without hunks)."""
    lines = patch.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if line.startswith("@@")), None)
    if start is None:
        return None
    rel = _patch_path(path)
    if not lines[-1].endswith("\n"):  # Else git calls the patch corrupt
        lines[-1] += "\n"
    mode = {"added": "new file mode 100644\n", "deleted": "deleted file mode 100644\n"}
    old = "/dev/null" if status == "added" else f"a/{rel}"
    new = "/dev/null" if status == "deleted" else f"b/{rel}"
    header = f"diff --git a/{rel} b/{rel}\n{mode.get(status, '')}--- {old}\n+++ {new}\n"
    return header + "".join(lines[start:])


@overload
def convert_acp_mcp_server_to_config(
    acp_server: McpServerHttp,
) -> StreamableHTTPMCPServerConfig: ...


@overload
def convert_acp_mcp_server_to_config(
    acp_server: McpServerStdio,
) -> StdioMCPServerConfig: ...


@overload
def convert_acp_mcp_server_to_config(acp_server: McpServerAcp) -> AcpMCPServerConfig: ...


@overload
def convert_acp_mcp_server_to_config(acp_server: McpServer) -> AnyMCPServerConfig: ...


def convert_acp_mcp_server_to_config(acp_server: McpServer) -> AnyMCPServerConfig:
    """Convert an ACP v2 McpServer to a native MCPServerConfig.

    Args:
        acp_server: ACP v2 McpServer object from a session setup request

    Returns:
        MCPServerConfig instance

    Raises:
        RequestError: For unsupported/unknown MCP server transports (``invalid_params``)
    """
    match acp_server:
        case McpServerStdio(name=name, command=cmd, args=raw_args, env=raw_env):
            args = list(raw_args) if is_set(raw_args) else []
            env = {e.name: e.value for e in raw_env} if is_set(raw_env) else {}
            return StdioMCPServerConfig(name=name, command=cmd, args=args, env=env)
        case McpServerHttp(name=name, url=url, headers=raw_headers):
            headers = {h.name: h.value for h in raw_headers} if is_set(raw_headers) else {}
            # The client's values are literal: it must not read our environment through them
            literal = {key: value.replace("$", "$$") for key, value in headers.items()}
            return StreamableHTTPMCPServerConfig(name=name, url=HttpUrl(url), headers=literal)
        case McpServerAcp(name=name, server_id=server_id):
            # Reached over the session's ACP connection (see `mcp_over_acp`)
            return AcpMCPServerConfig(name=name, server_id=server_id)
        case UnknownMcpServer(type=kind):
            raise RequestError.invalid_params({"details": f"Unsupported MCP transport: {kind!r}"})
        case _ as unreachable:
            assert_never(unreachable)


def from_acp_content(  # noqa: PLR0911
    block: ContentBlock,
    fs: AsyncFileSystem | None = None,
) -> UserContent | PathReference:
    """Convert ACP v2 content blocks to UserContent or PathReference objects.

    File/directory references are converted to PathReference objects, deferring
    context resolution to the prompt conversion layer (convert_prompts).

    Args:
        block: ACP v2 ContentBlock
        fs: Optional filesystem for file references

    Returns:
        UserContent or PathReference objects
    """
    logger.info("Processing block", block_type=type(block).__name__)
    match block:
        case TextContent(text=text):
            return text

        case ImageContent(data=data, mime_type=mime_type):
            binary_data = base64.b64decode(data)
            return BinaryImage(data=binary_data, media_type=mime_type)

        case AudioContent(data=data, mime_type=mime_type):
            binary_data = base64.b64decode(data)
            return BinaryContent(data=binary_data, media_type=mime_type)

        case ResourceLink(uri=uri, mime_type=raw_mime):
            mime_type = raw_mime if is_set(raw_mime) else None
            if mime_type:
                if obj := get_file_url_obj(uri, mime_type):
                    return obj
                # Try to create a PathReference for file:// URIs
                if ref := uri_to_path_reference(uri, mime_type, fs):
                    return ref
                return format_uri_as_link(uri)
            # No MIME type - try to create PathReference for file:// URIs
            if ref := uri_to_path_reference(uri, mime_type, fs):
                return ref
            return format_uri_as_link(uri)

        case EmbeddedResource(resource=resource):
            return resource_to_content(resource)

        case SkillReference(name=name):
            raise RequestError.invalid_params({
                "details": f"Unsupported prompt content block type 'skill' ({name!r})"
            })

        case UnknownContent(type=kind):
            raise RequestError.invalid_params({
                "details": f"Unsupported prompt content block type: {kind!r}"
            })

        case _ as unreachable:
            assert_never(unreachable)


def resource_to_content(
    resource: TextResourceContents | BlobResourceContents,
) -> str | BinaryImage | BinaryContent:
    match resource:
        case TextResourceContents(uri=uri, text=text):
            return format_uri_as_link(uri) + f'\n<context ref="{uri}">\n{text}\n</context>'
        case BlobResourceContents(blob=blob, mime_type=raw_mime):
            mime_type = raw_mime if is_set(raw_mime) else None
            binary_data = base64.b64decode(blob)
            if mime_type and mime_type.startswith("image/"):
                return BinaryImage(data=binary_data, media_type=mime_type)
            if (
                mime_type and mime_type.startswith("audio/")
            ) or mime_type in _document_format_lookup:
                return BinaryContent(data=binary_data, media_type=mime_type or "")
            formatted_uri = format_uri_as_link(resource.uri)
            return f"Binary Resource: {formatted_uri}"
        case _ as unreachable:
            assert_never(unreachable)


def to_session_select_option(mode: ModeInfo) -> SessionConfigSelectOption:
    return SessionConfigSelectOption(
        value=str(mode.value),
        name=mode.name,
        description=given(mode.description or None),
    )


def to_session_config_option(category: ModeCategory) -> SelectSessionConfigOption:
    seen: set[str] = set()
    options: list[SessionConfigSelectOption] = []
    for mode in category.available_modes:
        val = str(mode.value)
        if val in seen:
            continue
        seen.add(val)
        options.append(to_session_select_option(mode))
    current = category.current_mode_id
    if current and current not in seen:
        options.insert(0, SessionConfigSelectOption(value=current, name=current))
    return SelectSessionConfigOption(
        config_id=category.id,
        name=category.name,
        description=MISSING,
        category=category.category,
        current_value=current,
        options=options,
    )


def to_auth_status_response(status: AuthStatus) -> AuthStatusResponse:
    accounts = [
        AuthAccount(
            label=a.label,
            description=given(a.description),
            active=given(a.active),
            name=given(a.name),
            email=given(a.email),
            organization=given(a.organization),
        )
        for a in status.accounts
    ]
    return AuthStatusResponse(state=status.state, accounts=accounts)


def _rfc3339(value: datetime | None) -> str | Any:
    if value is None:
        return MISSING
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _to_quota_meter(meter: NativeQuotaMeter) -> QuotaMeter:
    return QuotaMeter(
        meter_id=meter.id,
        label=given(meter.label),
        used_percent=given(meter.used_percent),
        used=given(meter.used),
        limit=given(meter.limit),
        remaining=given(meter.remaining),
        unit=given(meter.unit),
        window=given(meter.window),
        resets_at=_rfc3339(meter.resets_at),
        status=given(meter.status),
    )


def _to_quota_pool(pool: NativeQuotaPool, usage_url: str | None) -> QuotaPool:
    return QuotaPool(
        pool_id=pool.id,
        label=given(pool.label),
        description=given(pool.description),
        state=given(pool.state),
        url=given(pool.url or usage_url),
        meters=[_to_quota_meter(m) for m in pool.meters],
    )


def to_quota_pools(status: QuotaStatus | None) -> list[QuotaPool]:
    """A quota snapshot as ACP pools (none when the agent has no quota data).

    ACP has a usage page per pool: a pool without its own gets the snapshot's.
    """
    if status is None:
        return []
    return [_to_quota_pool(p, status.usage_url) for p in status.pools]


def to_quota_exceeded_error(exceeded: QuotaExceeded) -> Error:
    """A quota failure as ACP's ``-32003`` (Quota exceeded) error."""
    data = QuotaExceededErrorData(
        pool_id=given(exceeded.pool_id),
        meter_id=given(exceeded.meter_id),
        resets_at=_rfc3339(exceeded.resets_at),
    )
    return Error(code=QUOTA_EXCEEDED, message=exceeded.message, data=data)


def system_prompt_text(system_prompt: SystemPrompt | Any) -> str | None:
    """Flatten a client-provided system prompt into text instructions.

    Raises:
        RequestError: For unsupported modes (only ``append`` is supported) or
            non-text content blocks (``invalid_params``).
    """
    if not is_set(system_prompt) or system_prompt is None:
        return None
    if is_set(system_prompt.mode) and system_prompt.mode != "append":
        raise RequestError.invalid_params({
            "details": f"Unsupported systemPrompt mode: {system_prompt.mode!r}"
        })
    texts: list[str] = []
    for block in system_prompt.content:
        if not isinstance(block, TextContent):
            raise RequestError.invalid_params({
                "details": f"Unsupported systemPrompt content block: {type(block).__name__}"
            })
        texts.append(block.text)
    return "\n\n".join(texts) or None


def to_session_info(session_data: SessionData) -> SessionInfo:
    return SessionInfo(
        session_id=session_data.session_id,
        cwd=session_data.cwd or "",
        title=given(session_data.title),
        updated_at=given(session_data.updated_at),
    )


def _usage_counts(usage: UsageBase) -> dict[str, Any]:
    return {
        "total_tokens": usage.total_tokens,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "thought_tokens": given(usage.details.get("reasoning_tokens") or None),
        "cached_read_tokens": given(usage.cache_read_tokens or None),
        "cached_write_tokens": given(usage.cache_write_tokens or None),
    }


def to_usage(usage: UsageBase) -> Usage:
    return Usage(**_usage_counts(usage))


@dataclass
class TokenTotals:
    """Running total of the tokens a session's runs reported, for ``cumulativeUsage``.

    Covers what the session's own runs reported (like its cost), from the moment the
    session was created or loaded here.
    """

    total: RunUsage = field(default_factory=RunUsage)
    models: dict[str, RunUsage] = field(default_factory=dict)
    """The total split by model; tokens of an unknown model are in no entry."""

    def add(self, usage: RunUsage, model: str | None) -> None:
        """Count ``usage`` of new model calls (never the same tokens twice)."""
        self.total.incr(usage)
        if model:
            self.models.setdefault(model, RunUsage()).incr(usage)

    def to_cumulative(self) -> CumulativeUsage | None:
        """The total as ACP reports it; None while nothing was counted."""
        if self.total.total_tokens <= 0:
            return None
        models = [ModelUsage(model=m, usage=to_usage(u)) for m, u in self.models.items()]
        return CumulativeUsage(**_usage_counts(self.total), models=models or MISSING)
