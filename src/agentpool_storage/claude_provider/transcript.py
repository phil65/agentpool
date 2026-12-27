"""Claude Code's transcripts: writing turns as the CLI does, and following them.

A transcript is a chain of lines (``parentUuid``): one for the prompt, one per content block
of a model response (those of one response share ``message.id`` and its usage), and one per
tool result, whose parent is the line of its call. See the ``ARCHITECTURE.md`` of
``clawd_code_sdk.storage``.
"""

import base64
from datetime import UTC
import json
import os
import re
import threading
from typing import TYPE_CHECKING, Any, Literal, cast, get_args
from uuid import uuid4

from clawd_code_sdk import __cli_version__
from clawd_code_sdk.models import (
    Base64PDFSource,
    DocumentBlock as ClaudeDocumentBlock,
    ImageBlock as ClaudeImageBlock,
    ImageSource as ClaudeImageSource,
    TextBlock as ClaudeTextBlock,
    ThinkingBlock as ClaudeThinkingBlock,
    ToolResultBlock as ClaudeToolResultBlock,
    ToolUseBlock as ClaudeToolUseBlock,
)
from clawd_code_sdk.storage.chain import resolve_chain
from clawd_code_sdk.storage.helpers import _entry_to_json
from clawd_code_sdk.storage.models import (
    ClaudeApiMessage,
    ClaudeAssistantEntry,
    ClaudeCompactBoundaryEntry,
    ClaudeEntry,
    ClaudeEntryBase,
    ClaudeUsage,
    ClaudeUserEntry,
    ClaudeUserMessage,
    chain_entry_types,
)
import jsonlscan
from pydantic_ai import (
    AudioUrl,
    BinaryContent,
    CachePoint,
    DocumentUrl,
    ImageUrl,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
)

from agentpool.utils.time_utils import parse_iso_timestamp


if TYPE_CHECKING:
    from collections.abc import Container, Iterable, Sequence
    from datetime import datetime
    from pathlib import Path

    from clawd_code_sdk.models import StopReason
    from clawd_code_sdk.storage.models import ClaudeJSONLEntry
    from pydantic_ai import RequestUsage, RunUsage, UserContent

    from agentpool.messaging import ChatMessage


type RawEntry = dict[str, Any]
type Entry = ClaudeUserEntry | ClaudeAssistantEntry
type _MediaType = Literal["image/png", "image/jpeg", "image/gif", "image/webp"]

ENTRYPOINT = "agentpool"
"""``entrypoint`` of the lines written here (the CLI has its own: ``cli``, ``sdk-py``, ...)."""

LEGACY_VERSION = "agentpool"
"""``version`` of the lines agentpool wrote before: only the answers, without a chain."""

CONVERSATION_TYPES = frozenset({"user", "assistant", "system"})
"""What it takes to tell the conversation: system entries mark compactions and withdrawals."""

TAIL_CHUNK = 1 << 16
_IMAGE_TYPES = frozenset(get_args(_MediaType.__value__))
"""The images Claude's API takes."""
_STOP_REASONS: dict[str, StopReason] = {"length": "max_tokens", "content_filter": "refusal"}
_append_lock = threading.Lock()
"""Held from reading a transcript's end to appending to it."""


def is_ours(entry: RawEntry) -> bool:
    """Whether agentpool wrote a transcript line."""
    return entry.get("entrypoint") == ENTRYPOINT or entry.get("version") == LEGACY_VERSION


def append_message(
    path: Path,
    message: ChatMessage[Any],
    session_id: str,
    *,
    cwd: str,
    taken: Container[str] = frozenset(),
) -> None:
    """Append the lines of ``message`` to the transcript ``path``, after its last message.

    Existing lines are never touched, and the new ones are written at once: another process
    (the CLI) can append to the same file.

    An answer of the CLI itself (a Claude Code agent's) is left out where the CLI writes the
    transcript.

    Args:
        path: The transcript (created if missing)
        message: The message; an answer comes with its whole exchange (``message.messages``)
        session_id: The session, as in the file's name
        cwd: Working directory of a new session (an existing one keeps its own)
        taken: IDs that lines of the transcript have already (see :func:`start_over`)
    """
    with _append_lock:
        last = last_message_entry(path)
        # (other backends, e.g. Codex, name their own session there)
        by_cli = message.metadata.get("sdk_session_id") == session_id
        if by_cli and last is not None and not is_ours(last):
            return
        entries = message_entries(message, session_id, cwd, after=last)
        if last is not None:
            _rename_repeated_calls(entries, path)
        for entry in entries:
            if entry.uuid in taken:  # Two lines with one ID would make a circle of the chain
                _rename(entries, entry, str(uuid4()))
        _append(path, entries)


def start_over(path: Path, session_id: str) -> set[str]:
    """Let the conversation in ``path`` start anew with the next message.

    For a conversation that is replaced (compacted, rewound) or cleared: the lines before stay
    (they are Claude Code's), but they aren't part of it any more, as after a compaction.

    Returns:
        The IDs of the lines in the transcript: messages that are stored again need others
    """
    with _append_lock:
        table = jsonlscan.scan([str(path)], {"uuid": "uuid"})
        taken = {uuid for (uuid,) in table.rows if isinstance(uuid, str)}
        last = last_message_entry(path)
        if last is None or last.get("type") == "system":
            return taken
        boundary = ClaudeCompactBoundaryEntry(
            type="system",
            subtype="compact_boundary",
            content="Conversation compacted",
            level="info",
            uuid=str(uuid4()),
            parent_uuid=None,
            logical_parent_uuid=last["uuid"],
            session_id=session_id,
            timestamp=last.get("timestamp") or "",
            compact_metadata={"trigger": "manual", "preTokens": 0},
            cwd=last.get("cwd") or "",
            git_branch=last.get("gitBranch") or "",
            version=__cli_version__,
            entrypoint=ENTRYPOINT,
            user_type="external",
            is_sidechain=False,
        )
        _append(path, [boundary])
        return taken


def _append(path: Path, entries: Sequence[ClaudeEntryBase]) -> None:
    if not entries:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_entry_to_json(cast("ClaudeJSONLEntry", entry)) for entry in entries]
    data = ("\n".join(lines) + "\n").encode("utf-8", "replace")
    with path.open("ab", buffering=0) as file:
        if _ends_within_a_line(path):  # A writer was stopped: leave its line alone
            data = b"\n" + data
        while data:
            data = data[file.write(data) :]


def _ends_within_a_line(path: Path) -> bool:
    with path.open("rb") as file:
        if not file.seek(0, os.SEEK_END):
            return False
        file.seek(-1, os.SEEK_END)
        return file.read(1) != b"\n"


def last_message_entry(path: Path) -> RawEntry | None:
    """The last user or assistant line of the main conversation, read from the file's end.

    Or the line of :func:`start_over`, if nothing was said since.

    The CLI continues a session from it, too (``clawd_code_sdk.storage.chain.find_leaf``).
    """
    if not path.exists():
        return None
    for line in _lines_backwards(path):
        if not any(kind in line for kind in (b'"user"', b'"assistant"', b'"compact_boundary"')):
            continue
        try:
            # Not anyenv: it refuses half an emoji, which a text the CLI cut off can end with
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        if (
            (entry.get("type") in ("user", "assistant") or _is_new_start(entry))
            and isinstance(entry.get("uuid"), str)
            and not any(entry.get(key) for key in ("isSidechain", "isMeta", "teamName"))
        ):
            return entry
    return None


def _is_new_start(entry: RawEntry) -> bool:
    """Whether :func:`start_over` wrote a line."""
    return entry.get("subtype") == "compact_boundary" and entry.get("entrypoint") == ENTRYPOINT


def _lines_backwards(path: Path) -> Iterable[bytes]:
    """The lines of a file, the last one first, without reading all of it."""
    with path.open("rb") as file:
        position = file.seek(0, os.SEEK_END)
        rest: list[bytes] = []  # Of the line that starts further up, its end first
        while position:
            size = min(TAIL_CHUNK, position)
            position -= size
            file.seek(position)
            first, *lines = file.read(size).split(b"\n")
            if lines:
                yield b"".join([lines.pop(), *reversed(rest)])
                yield from reversed(lines)
                rest = []
            rest.append(first)
        yield b"".join(reversed(rest))


def message_entries(
    message: ChatMessage[Any], session_id: str, cwd: str, *, after: RawEntry | None = None
) -> list[Entry]:
    """The transcript lines of ``message``, chained to the line ``after``.

    The answer's last line has the message's ID.
    """
    chain = _Chain(session_id, cwd, message, after)
    match message.role:
        case "user":
            for item in message.messages:  # Tool results, too: of a conversation that is copied
                if isinstance(item, ModelRequest):
                    chain.add_request(item)
            if not chain.entries:
                chain.add_user(_content_blocks(message.content))
        case "assistant":
            for item in message.messages:
                if isinstance(item, ModelRequest):
                    chain.add_request(item)
                else:
                    chain.add_response(item)
            if not any(isinstance(m, ModelResponse) for m in message.messages):
                text = message.content if isinstance(message.content, str) else str(message.content)
                chain.add_answer(text)
    last = next((e for e in reversed(chain.entries) if e.type == message.role), None)
    if last is not None:
        _rename(chain.entries, last, message.message_id)
    return chain.entries


SHORT_ID = 20
"""Longer call IDs are random ones, which don't repeat."""


def _rename_repeated_calls(entries: list[Entry], path: Path) -> None:
    """Give tool calls whose ID the transcript has already another one, with their results.

    Some providers count from ``call_0`` in each turn, but a conversation of Claude's needs
    IDs of its own: results are found by them.
    """
    blocks = [
        block
        for entry in entries
        if not isinstance(entry.message.content, str)
        for block in entry.message.content
    ]
    results = {b.tool_use_id: b for b in blocks if isinstance(b, ClaudeToolResultBlock)}
    for block in blocks:
        if (
            isinstance(block, ClaudeToolUseBlock)
            and len(block.id) < SHORT_ID
            and (result := results.get(block.id)) is not None  # Else it comes on its own
            and jsonlscan.search([str(path)], f'"{block.id}"').files
        ):
            block.id = result.tool_use_id = f"{block.id}_{uuid4().hex[:12]}"


def _rename(entries: list[Entry], entry: Entry, uuid: str) -> None:
    """Give ``entry`` another ID, also where others refer to it."""
    for other in entries:
        if other.parent_uuid == entry.uuid:
            other.parent_uuid = uuid
        if isinstance(other, ClaudeUserEntry) and other.source_tool_assistant_uuid == entry.uuid:
            other.source_tool_assistant_uuid = uuid
    entry.uuid = uuid


class _Chain:
    """Lines of one message, each after the one before it."""

    def __init__(
        self, session_id: str, cwd: str, message: ChatMessage[Any], after: RawEntry | None
    ) -> None:
        self.entries: list[Entry] = []
        self.message = message
        self._calls: dict[str, str] = {}
        """The line of each tool call, by the call's ID."""
        after = after or {}
        self._parent: str | None = after.get("uuid")
        self._time = parse_iso_timestamp(after["timestamp"]) if after.get("timestamp") else None
        self._common: dict[str, Any] = {
            "session_id": session_id,
            "cwd": after.get("cwd") or cwd,
            "git_branch": after.get("gitBranch") or "",
            "version": __cli_version__,
            "entrypoint": ENTRYPOINT,
            "user_type": "external",
            "is_sidechain": False,
        }

    def _add(self, entry: Entry) -> None:
        self.entries.append(entry)
        self._parent = entry.uuid

    def _context(self, when: datetime, parent: str | None = None) -> dict[str, Any]:
        # The CLI continues from the latest line: a provider's clock (often in whole
        # seconds) must not put a line before its parent
        when = max(when.astimezone(UTC), self._time or when.astimezone(UTC))
        self._time = when
        timestamp = when.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        parent_uuid = parent or self._parent
        return {
            **self._common,
            "uuid": str(uuid4()),
            "parent_uuid": parent_uuid,
            "timestamp": timestamp,
        }

    def add_user(self, blocks: Sequence[Any], when: datetime | None = None) -> None:
        """A prompt: its text, or its blocks if there is more."""
        if not blocks:
            return
        match blocks:
            case [ClaudeTextBlock(text=text)]:
                body = ClaudeUserMessage(role="user", content=text)
            case _:
                body = ClaudeUserMessage(role="user", content=list(blocks))
        context = self._context(when or self.message.timestamp)
        self._add(ClaudeUserEntry(type="user", message=body, **context))

    def add_request(self, request: ModelRequest) -> None:
        """Tool results (a line each, after their call's), then what the user said."""
        when = request.timestamp or self.message.timestamp
        said: list[Any] = []
        for part in request.parts:
            match part:
                case ToolReturnPart():
                    content = _result_content(part.content_items(mode="str", wrap_if_error=False))
                    self._add_result(part.tool_call_id, content, part.outcome != "success", when)
                case RetryFeedbackPart():
                    said += _content_blocks(part.model_response())
                case UserPromptPart(content=content):
                    said += _content_blocks(content)
                case _:  # Instructions
                    pass
        self.add_user(said, when)

    def _add_result(
        self, call_id: str, content: str | list[dict[str, Any]], failed: bool, when: datetime
    ) -> None:
        call_id = _call_id(call_id)
        block = ClaudeToolResultBlock(tool_use_id=call_id, content=content)
        if failed:
            block.is_error = True
        call = self._calls.get(call_id)
        entry = ClaudeUserEntry(
            type="user",
            message=ClaudeUserMessage(role="user", content=[block]),
            **self._context(when, parent=call),
        )
        if call is not None:
            entry.source_tool_assistant_uuid = call
        if isinstance(content, str):
            entry.tool_use_result = content
        self._add(entry)

    def add_response(self, response: ModelResponse) -> None:
        """A response: a line per block, all with its ID and usage."""
        blocks: list[ClaudeTextBlock | ClaudeThinkingBlock | ClaudeToolUseBlock] = []
        for part in response.parts:
            match part:
                case TextPart(content=text) if text.strip():
                    blocks.append(ClaudeTextBlock(text=text))
                # Claude's API takes only its own signatures, and no unsigned thinking
                case ThinkingPart(content=text, signature=str(sign)) if (
                    text and sign and (part.provider_name or response.provider_name) == "anthropic"
                ):
                    blocks.append(ClaudeThinkingBlock(thinking=text, signature=sign))
                case ToolCallPart():
                    call = ClaudeToolUseBlock(
                        id=_call_id(part.tool_call_id),
                        name=part.tool_name,
                        input=part.args_as_dict(),
                    )
                    blocks.append(call)
                case _:
                    pass
        calls = any(isinstance(block, ClaudeToolUseBlock) for block in blocks)
        reason = _STOP_REASONS.get(response.finish_reason or "", "end_turn")
        self._add_blocks(
            blocks,
            model=response.model_name,
            # Not the provider's: a response can be stored again (see start_over), and the
            # lines with one ID are put together
            response_id=f"msg_{uuid4().hex}",
            stop_reason="tool_use" if calls else reason,
            usage=response.usage,
            when=response.timestamp,
        )

    def add_answer(self, text: str) -> None:
        """An answer without its exchange."""
        self._add_blocks(
            [ClaudeTextBlock(text=text)] if text.strip() else [],
            model=self.message.model_name,
            response_id=f"msg_{uuid4().hex}",
            stop_reason="end_turn",
            usage=self.message.usage,
            when=self.message.timestamp,
        )

    def _add_blocks(
        self,
        blocks: Sequence[ClaudeTextBlock | ClaudeThinkingBlock | ClaudeToolUseBlock],
        *,
        model: str | None,
        response_id: str,
        stop_reason: StopReason,
        usage: RequestUsage | RunUsage,
        when: datetime,
    ) -> None:
        for block in blocks:
            body = ClaudeApiMessage(
                model=model or self.message.model_name or "unknown",
                id=response_id,
                role="assistant",
                content=[block],
                stop_reason=stop_reason,
                stop_sequence=None,
                usage=_usage(usage),
            )
            entry = ClaudeAssistantEntry(type="assistant", message=body, **self._context(when))
            self._add(entry)
            if isinstance(block, ClaudeToolUseBlock):
                self._calls[block.id] = entry.uuid


def _usage(usage: RequestUsage | RunUsage) -> ClaudeUsage:
    # pydantic-ai's input_tokens includes the cache reads and writes, Anthropic's doesn't
    cached = usage.cache_read_tokens + usage.cache_write_tokens
    return ClaudeUsage(
        input_tokens=max(usage.input_tokens - cached, 0),
        output_tokens=usage.output_tokens,
        cache_read_input_tokens=usage.cache_read_tokens,
        cache_creation_input_tokens=usage.cache_write_tokens,
    )


def _call_id(call_id: str) -> str:
    """A tool call's ID in the characters Claude's API takes (some providers use others)."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", call_id)


def _content_blocks(content: Any) -> list[Any]:
    """What a user said as blocks: text, images and PDFs, a note for what has no block."""
    if isinstance(content, str) or not isinstance(content, list | tuple):
        content = [content]
    return [block for item in content if (block := _content_block(item)) is not None]


def _content_block(item: UserContent | Any) -> Any:  # noqa: PLR0911
    match item:
        case str() | TextContent():
            text = item if isinstance(item, str) else item.content
            return ClaudeTextBlock(text=text) if text.strip() else None
        case BinaryContent(media_type=media_type, data=data) if media_type in _IMAGE_TYPES:
            encoded = base64.b64encode(data).decode()
            source = ClaudeImageSource(media_type=cast("_MediaType", media_type), data=encoded)
            return ClaudeImageBlock(source=source)
        case BinaryContent(media_type="application/pdf", data=data):
            encoded = base64.b64encode(data).decode()
            return ClaudeDocumentBlock(source=Base64PDFSource(data=encoded))
        case BinaryContent(media_type=media_type):
            return ClaudeTextBlock(text=f"[{media_type}]")
        case CachePoint():
            return None
        case ImageUrl(url=name) | AudioUrl(url=name) | DocumentUrl(url=name) | VideoUrl(url=name):
            return ClaudeTextBlock(text=f"[{name}]")
        case UploadedFile(file_id=name):
            return ClaudeTextBlock(text=f"[{name}]")
        case _:
            return ClaudeTextBlock(text=str(item))


def _result_content(items: Sequence[Any]) -> str | list[dict[str, Any]]:
    """A tool's result: text, or blocks if it has files."""
    if all(isinstance(item, str) for item in items):
        return "\n".join(items)
    return [
        block.model_dump(mode="json", exclude_none=True) for block in _content_blocks(list(items))
    ]


def conversation(path: Path, entries: Sequence[ClaudeJSONLEntry]) -> list[ClaudeEntry]:
    """The messages of the conversation as it is now, without what the user rewound.

    Like in Claude Code: the thread that ends at the last message, which starts with the
    summary after a compaction (then come the last messages before it, if they were kept). All
    messages if the thread can't be followed (entries it leads through are missing, or
    agentpool wrote answers without their prompts).

    Args:
        path: The transcript
        entries: Its entries of the ``CONVERSATION_TYPES``
    """
    starts = [
        index
        for index, entry in enumerate(entries)
        if isinstance(entry, ClaudeCompactBoundaryEntry) and entry.entrypoint == ENTRYPOINT
    ]
    if starts:  # What was there before start_over() isn't part of the conversation
        entries = entries[starts[-1] :]
    messages = [entry for entry in entries if isinstance(entry, ClaudeEntry)]
    if any(
        "parent_uuid" not in m.model_fields_set
        or (m.version == LEGACY_VERSION and m.entrypoint != ENTRYPOINT)
        for m in messages
    ):
        return messages
    known = {entry.uuid: entry for entry in entries if isinstance(entry, ClaudeEntryBase)}
    if any(e.parent_uuid is not None and e.parent_uuid not in known for e in known.values()):
        # It leads through other entries (attachments, mostly): only their links are read
        parents = _parents(path, chain_entry_types() - CONVERSATION_TYPES)
        for entry in list(known.values()):
            parent = entry.parent_uuid
            seen: set[str] = set()
            while parent is not None and parent not in known and parent in parents.keys() - seen:
                seen.add(parent)
                parent = parents[parent]
            if parent != entry.parent_uuid:
                known[entry.uuid] = entry.model_copy(update={"parent_uuid": parent})
    thread = resolve_chain(known.values())
    if not thread or thread[0].parent_uuid is not None:
        return messages
    kept = {entry.uuid for entry in thread}
    said = [message for message in messages if message.uuid in kept]
    start = next((e for e in reversed(thread) if isinstance(e, ClaudeCompactBoundaryEntry)), None)
    anchor, uuids = _kept_verbatim(start)
    index = next((i for i, message in enumerate(said) if message.uuid == anchor), None)
    if index is not None:
        before = [m for m in messages if m.uuid in uuids and m.uuid not in kept]
        said[index + 1 : index + 1] = before
    return said


def _kept_verbatim(boundary: ClaudeCompactBoundaryEntry | None) -> tuple[str | None, set[str]]:
    """The last messages before a compaction, which Claude Code keeps besides the summary.

    They stay where they are in the file. The boundary has their IDs (``preservedMessages``)
    and the entry they follow in the conversation now: the summary.
    """
    metadata = boundary.compact_metadata if boundary is not None else None
    match (metadata or {}).get("preservedMessages"):
        case {"anchorUuid": str(anchor), "uuids": list(uuids)}:
            return anchor, {uuid for uuid in uuids if isinstance(uuid, str)}
        case _:
            return None, set()


def _parents(path: Path, types: Iterable[str]) -> dict[str, str | None]:
    """The parent of each entry of ``types`` in a transcript."""
    table = jsonlscan.scan(
        [str(path)],
        {"uuid": "uuid", "parent": "parentUuid"},
        where=jsonlscan.field("type").is_in(sorted(types)),
    )
    return {
        uuid: parent if isinstance(parent, str) else None
        for uuid, parent in table.rows
        if isinstance(uuid, str)
    }
