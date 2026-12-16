"""Antigravity transcripts: one JSON line per step of a conversation.

The harness writes ``transcript.jsonl`` and ``transcript_full.jsonl`` into
``brain/<conversation id>/.system_generated/logs/``. Both have the same lines; the compact one
truncates long fields (and names them in ``truncated_fields``), the full one never does. A line:

- ``step_index``, ``source`` (``USER_EXPLICIT``, ``MODEL``, ``SYSTEM``), ``type``, ``status``
  (``DONE``, ``RUNNING``, ``ERROR``, ``CANCELED``, ``INVALID``) and ``created_at`` (UTC, to
  the second): always.
- ``content``, ``thinking``, ``error``, ``exit_code``, ``media`` (``[{mime_type, uri}]``): by type.
- ``tool_calls`` (``[{name, args}]``, without call ids), ``model``, ``input_tokens`` (without
  the cached ones), ``cache_read_tokens``, ``output_tokens``: on a model's answer.

Step types:

- ``USER_INPUT``: the user's text in ``<USER_REQUEST>`` tags, followed by blocks the harness
  adds for the model (local time, changed settings).
- ``PLANNER_RESPONSE``: one answer of the model: thinking, text and tool calls.
- ``GENERIC``: the result of a tool call. The results follow their ``PLANNER_RESPONSE`` in the
  order of its calls.
- ``SYSTEM_MESSAGE``: a message the harness sends the model (a finished background task, the
  task of a subagent: a subagent's conversation has no ``USER_INPUT``).
- ``CHECKPOINT``: the summary a compaction continues from (with the tokens it cost).
- ``ERROR_MESSAGE``: a failed model request; not part of the conversation.

The trajectory itself (``conversations/<id>.db``) holds the same steps as protobuf messages
of a schema the Antigravity SDK does not ship, so only the harness can read it. The transcript
is what this module reads, and all it needs: no SDK, no running app.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock
from typing import TYPE_CHECKING, Any, Final

import anyenv
import jsonlscan
from pydantic_ai import (
    AudioUrl,
    DocumentUrl,
    ImageUrl,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    RequestUsage,
    RunUsage,
    TextPart,
    ThinkingPart,
    UserPromptPart,
    VideoUrl,
)

from agentpool.log import get_logger
from agentpool.messaging import ChatMessage
from agentpool.utils.time_utils import get_now


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from pydantic_ai import ModelResponsePart, UserContent

    from agentpool_storage.models import StatsFilters


logger = get_logger(__name__)

type Step = dict[str, Any]
"""One line of a transcript."""

USER_INPUT: Final = "USER_INPUT"
PLANNER_RESPONSE: Final = "PLANNER_RESPONSE"
GENERIC: Final = "GENERIC"
SYSTEM_MESSAGE: Final = "SYSTEM_MESSAGE"
CHECKPOINT: Final = "CHECKPOINT"

MESSAGE_STEP_TYPES: Final = (USER_INPUT, SYSTEM_MESSAGE, CHECKPOINT, PLANNER_RESPONSE)
"""The steps counted as messages: what the model was sent, and each of its answers."""

USAGE_STEP_TYPES: Final = (PLANNER_RESPONSE, CHECKPOINT)
"""The steps that carry token counts."""

_REQUEST_OPEN: Final = "<USER_REQUEST>\n"
_REQUEST_CLOSE: Final = "\n</USER_REQUEST>"

_UNSEARCHABLE: Final = frozenset('"\\\u2028\u2029')
"""Characters a JSON line holds escaped, besides the control characters: a text with one of
them isn't in the line as it is."""


def user_request(content: str) -> str:
    """The user's text of a ``USER_INPUT`` step, without what the harness wraps around it.

    The text is in ``<USER_REQUEST>`` tags; the blocks after them are for the model. Content
    that isn't wrapped comes back unchanged.
    """
    if not content.startswith(_REQUEST_OPEN):
        return content
    end = content.rfind(_REQUEST_CLOSE, len(_REQUEST_OPEN) - 1)
    if end == -1:
        return content
    return content[len(_REQUEST_OPEN) : end]


def read_steps(path: Path) -> list[Step]:
    """The steps of a transcript, in file order.

    Lines that aren't a JSON object are skipped: the harness may be writing the last one.
    """
    steps: list[Step] = []
    with path.open("rb") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                steps.append(anyenv.load_json(line, return_type=dict))
            except anyenv.JsonLoadError, TypeError:
                continue
    return steps


def _text(step: Step, key: str) -> str:
    value = step.get(key)
    return value if isinstance(value, str) else ""


def _tokens(step: Step, key: str) -> int:
    value = step.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _usage(step: Step) -> RequestUsage:
    """The tokens of a model answer (pydantic-ai counts the cached ones as input too)."""
    cache_read = _tokens(step, "cache_read_tokens")
    return RequestUsage(
        input_tokens=_tokens(step, "input_tokens") + cache_read,
        cache_read_tokens=cache_read,
        output_tokens=_tokens(step, "output_tokens"),
    )


def _timestamp(step: Step, fallback: datetime) -> datetime:
    value = step.get("created_at")
    if not isinstance(value, str):
        return fallback
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return fallback
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _media(step: Step) -> list[UserContent]:
    """The files attached to a step (``media``), as URLs of their kind."""
    media = step.get("media")
    if not isinstance(media, list):
        return []
    result: list[UserContent] = []
    for item in media:
        if not isinstance(item, dict) or not isinstance(uri := item.get("uri"), str):
            continue
        mime = item.get("mime_type")
        mime_type = mime if isinstance(mime, str) and mime else None
        match (mime_type or "").partition("/")[0]:
            case "image":
                result.append(ImageUrl(url=uri, media_type=mime_type))
            case "audio":
                result.append(AudioUrl(url=uri, media_type=mime_type))
            case "video":
                result.append(VideoUrl(url=uri, media_type=mime_type))
            case _:
                result.append(DocumentUrl(url=uri, media_type=mime_type))
    return result


@dataclass(slots=True)
class _Response:
    """One answer of the model, with the results of its tool calls."""

    parts: list[ModelResponsePart]
    model: str | None
    usage: RequestUsage
    timestamp: datetime
    failed: bool = False
    unanswered: deque[NativeToolCallPart] = field(default_factory=deque)
    """The calls still waiting for their result, in call order."""

    def add_result(self, content: str, step_index: int) -> None:
        """Put a tool result after the call it answers: the oldest one without a result."""
        if self.unanswered:
            call = self.unanswered.popleft()
            position = next(i for i, part in enumerate(self.parts) if part is call) + 1
        else:  # More results than calls (the transcript names no call ids): keep the output
            call_id = f"step{step_index}-result"
            call = NativeToolCallPart(tool_name="unknown", args={}, tool_call_id=call_id)
            self.parts.append(call)
            position = len(self.parts)
        result = NativeToolReturnPart(
            tool_name=call.tool_name, content=content, tool_call_id=call.tool_call_id
        )
        self.parts.insert(position, result)


@dataclass(slots=True)
class _Turn:
    """The model's answers between two requests: one assistant message."""

    step_index: int
    timestamp: datetime
    responses: list[_Response] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)

    def add_response(self, step: Step, step_index: int, timestamp: datetime) -> None:
        parts: list[ModelResponsePart] = []
        if thinking := _text(step, "thinking"):
            parts.append(ThinkingPart(content=thinking))
        if content := _text(step, "content"):
            parts.append(TextPart(content=content))
            self.texts.append(content)
        calls: deque[NativeToolCallPart] = deque()
        tool_calls = step.get("tool_calls")
        for number, call in enumerate(tool_calls if isinstance(tool_calls, list) else []):
            if not isinstance(call, dict):
                continue
            args = call.get("args")
            part = NativeToolCallPart(
                tool_name=_text(call, "name") or "unknown",
                args=args if isinstance(args, dict) else {},
                tool_call_id=f"step{step_index}-call{number}",
            )
            parts.append(part)
            calls.append(part)
        usage = _usage(step)
        if not parts and not usage.has_values():
            return
        model = _text(step, "model") or None
        failed = step.get("status") == "ERROR"
        self.responses.append(_Response(parts, model, usage, timestamp, failed, calls))

    def add_result(self, step: Step, step_index: int, timestamp: datetime) -> None:
        if not self.responses:  # A result before any answer (a transcript that starts late)
            self.responses.append(_Response([], None, RequestUsage(), timestamp))
        content = _text(step, "content") or _text(step, "error")
        self.responses[-1].add_result(content, step_index)

    def to_message(
        self, *, session_id: str, agent_name: str, parent_id: str | None
    ) -> ChatMessage[str]:
        usage = RunUsage()
        for response in self.responses:
            usage.incr(response.usage)
        models = [response.model for response in self.responses if response.model]
        return ChatMessage[str](
            content="\n\n".join(self.texts),
            role="assistant",
            name=agent_name,
            session_id=session_id,
            message_id=f"{session_id}:{self.step_index}",
            parent_id=parent_id,
            timestamp=self.timestamp,
            model_name=models[-1] if models else None,
            usage=usage,
            finish_reason="error" if self.responses[-1].failed else None,
            messages=[
                ModelResponse(
                    parts=response.parts,
                    model_name=response.model,
                    usage=response.usage,
                    timestamp=response.timestamp,
                )
                for response in self.responses
            ],
        )


def steps_to_chat_messages(
    steps: Iterable[Step],
    *,
    session_id: str,
    agent_name: str,
) -> list[ChatMessage[str]]:
    """Convert the steps of a transcript into messages.

    A ``USER_INPUT`` is a user message with the user's own text. What the harness sends the
    model (``SYSTEM_MESSAGE``, ``CHECKPOINT``) is a user message too, with its step type in
    ``metadata["step_type"]``; a ``CHECKPOINT``'s has the tokens the compaction cost as its
    usage, so that the usage of the messages adds up to what ``usage_stats`` counts. The
    model's answers up to the next of those are one assistant
    message: a ``ModelResponse`` per answer, with thinking, text, tool calls and the results
    of the calls (Antigravity runs its tools itself: native tool parts).

    The transcript has no call ids: a result belongs to the oldest call of the answer before
    it that has none yet. Message ids are ``<session_id>:<step index>``, each message's
    parent is the one before it.

    Args:
        steps: The lines of a transcript
        session_id: The conversation's id
        agent_name: The name the assistant messages get
    """
    messages: list[ChatMessage[str]] = []
    turn: _Turn | None = None
    timestamp = get_now()

    def parent_id() -> str | None:
        return messages[-1].message_id if messages else None

    def close(answers: _Turn | None) -> None:
        if answers is not None and answers.responses:
            message = answers.to_message(
                session_id=session_id, agent_name=agent_name, parent_id=parent_id()
            )
            messages.append(message)

    for position, step in enumerate(steps):
        raw_index = step.get("step_index")
        step_index = raw_index if isinstance(raw_index, int) else position
        timestamp = _timestamp(step, timestamp)
        match step.get("type"):
            case "USER_INPUT" | "SYSTEM_MESSAGE" | "CHECKPOINT" as step_type:
                close(turn)
                turn = None
                content = _text(step, "content")
                text = user_request(content) if step_type == USER_INPUT else content
                media = _media(step)
                prompt = UserPromptPart(content=[text, *media] if media else text)
                usage = RunUsage()
                if step_type == CHECKPOINT:
                    usage.incr(_usage(step))
                messages.append(
                    ChatMessage[str](
                        content=text,
                        role="user",
                        session_id=session_id,
                        message_id=f"{session_id}:{step_index}",
                        parent_id=parent_id(),
                        timestamp=timestamp,
                        usage=usage,
                        metadata={} if step_type == USER_INPUT else {"step_type": step_type},
                        messages=[ModelRequest(parts=[prompt], timestamp=timestamp)],
                    )
                )
            case "PLANNER_RESPONSE":
                if turn is None:
                    turn = _Turn(step_index, timestamp)
                turn.add_response(step, step_index, timestamp)
            case "GENERIC":
                if turn is None:
                    turn = _Turn(step_index, timestamp)
                turn.add_result(step, step_index, timestamp)
            case _:
                continue
    close(turn)
    return messages


def load_messages(path: Path, *, session_id: str, agent_name: str) -> list[ChatMessage[str]]:
    """The messages of the transcript at ``path`` (blocking: transcripts can be 10s of MB)."""
    return steps_to_chat_messages(read_steps(path), session_id=session_id, agent_name=agent_name)


# --- Scans (jsonlscan: no line becomes a document) ------------------------------------


@dataclass(frozen=True, slots=True)
class TranscriptInfo:
    """What a scan of a transcript tells about it."""

    steps: int
    """All lines."""

    messages: int
    """The steps of ``MESSAGE_STEP_TYPES``."""

    first: datetime | None
    """When the first step was created."""

    last: datetime | None
    """When the last step was created."""


def _scanned_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _log_errors(stats: jsonlscan.Stats) -> None:
    for error in stats.errors:
        logger.warning(
            "Could not read Antigravity transcript", path=error.path, error=error.message
        )


def scan_transcripts(paths: Sequence[Path]) -> dict[Path, TranscriptInfo]:
    """Step count, message count and first and last time of each transcript, in one pass.

    A transcript without a line has no entry. Blocking: run it in a thread from async code.
    """
    if not paths:
        return {}
    by_name = {str(path): path for path in paths}
    table = jsonlscan.aggregate(
        list(by_name),
        {
            "steps": jsonlscan.count(),
            "messages": jsonlscan.count(
                where=jsonlscan.field("type").is_in(list(MESSAGE_STEP_TYPES))
            ),
            "first": jsonlscan.first("created_at"),
            "last": jsonlscan.last("created_at"),
        },
        group_by={"file": jsonlscan.file()},
    )
    _log_errors(table.stats)
    return {
        by_name[str(row["file"])]: TranscriptInfo(
            steps=int(row["steps"]),
            messages=int(row["messages"]),
            first=_scanned_time(row["first"]),
            last=_scanned_time(row["last"]),
        )
        for row in table.dicts()
    }


class TranscriptIndex:
    """Scan results of transcripts, kept until a file changes (size or modification time)."""

    def __init__(self) -> None:
        self._entries: dict[Path, tuple[int, int, TranscriptInfo | None]] = {}
        self._lock = Lock()

    def infos(self, paths: Iterable[Path]) -> dict[Path, TranscriptInfo]:
        """The info of each of ``paths`` that has steps, scanning only new and changed files."""
        result: dict[Path, TranscriptInfo] = {}
        stale: dict[Path, tuple[int, int]] = {}
        with self._lock:
            for path in paths:
                try:
                    stat = path.stat()
                except OSError:
                    continue
                key = (stat.st_mtime_ns, stat.st_size)
                entry = self._entries.get(path)
                if entry is None or entry[:2] != key:
                    stale[path] = key
                elif entry[2] is not None:
                    result[path] = entry[2]
            if stale:
                scanned = scan_transcripts(list(stale))
                for path, (mtime, size) in stale.items():
                    info = scanned.get(path)
                    self._entries[path] = (mtime, size, info)
                    if info is not None:
                        result[path] = info
        return result


def first_requests(paths: Sequence[Path]) -> dict[Path, str]:
    """The user's first text of each transcript that has a ``USER_INPUT`` (blocking)."""
    if not paths:
        return {}
    by_name = {str(path): path for path in paths}
    table = jsonlscan.aggregate(
        list(by_name),
        {"content": jsonlscan.first("content")},
        group_by={"file": jsonlscan.file()},
        where=jsonlscan.field("type").eq(USER_INPUT),
    )
    _log_errors(table.stats)
    return {
        by_name[str(row["file"])]: user_request(content)
        for row in table.dicts()
        if isinstance(content := row["content"], str)
    }


def started_by_harness(paths: Sequence[Path]) -> set[Path]:
    """The transcripts that start with a ``SYSTEM_MESSAGE`` and have no ``USER_INPUT``.

    A subagent's conversation is such a one: its task comes from the harness (blocking).
    """
    if not paths:
        return set()
    by_name = {str(path): path for path in paths}
    table = jsonlscan.aggregate(
        list(by_name),
        {
            "first": jsonlscan.first("type"),
            "requests": jsonlscan.count(where=jsonlscan.field("type").eq(USER_INPUT)),
        },
        group_by={"file": jsonlscan.file()},
    )
    _log_errors(table.stats)
    return {
        by_name[str(row["file"])]
        for row in table.dicts()
        if row["first"] == SYSTEM_MESSAGE and not row["requests"]
    }


def transcripts_containing(paths: Sequence[Path], needle: str) -> set[Path] | None:
    """The transcripts with a line that contains ``needle``, without parsing them.

    A raw search of the JSON lines: a match is a candidate (the text may be in a tool's
    output, not in a message), a file without one can't have a message with the text.
    Returns None when the search can't tell: a text with characters JSON escapes is not in
    the line as it is.
    """
    if not needle or any(char in _UNSEARCHABLE or char < " " for char in needle):
        return None
    if not paths:
        return set()
    by_name = {str(path): path for path in paths}
    found = jsonlscan.search(list(by_name), needle)
    _log_errors(found.stats)
    return {by_name[name] for name in found.files}


def usage_stats(
    paths: Sequence[Path], filters: StatsFilters, *, agent_name: str
) -> dict[str, dict[str, Any]]:
    """Token usage of the model answers in ``paths`` since ``filters.cutoff`` (blocking).

    Sums by model (and hour or day) in one parallel pass over the steps with token counts;
    other lines aren't parsed. ``created_at`` is UTC to the second (``...Z``): compared and
    bucketed as text. ``messages`` counts the model's answers; a compaction's tokens count
    too, under the model ``unknown`` (its step names none).
    """
    if not paths:
        return {}
    created = jsonlscan.field("created_at")
    cutoff = filters.cutoff.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S")
    match filters.group_by:
        case "hour":
            bucket: dict[str, jsonlscan.ExprLike] = {"bucket": created.slice(0, 13)}
        case "day":
            bucket = {"bucket": created.slice(0, 10)}
        case _:
            bucket = {}
    table = jsonlscan.aggregate(
        [str(path) for path in paths],
        {
            "messages": jsonlscan.count(where=jsonlscan.field("type").eq(PLANNER_RESPONSE)),
            "input": jsonlscan.sum("input_tokens"),
            "cache_read": jsonlscan.sum("cache_read_tokens"),
            "output": jsonlscan.sum("output_tokens"),
        },
        group_by={**bucket, "model": "model"},
        where=jsonlscan.field("type").is_in(list(USAGE_STEP_TYPES))
        & created.slice(0, 19).ge(cutoff),
    )
    _log_errors(table.stats)
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"usage": RunUsage(), "messages": 0, "models": set()}
    )
    for row in table.dicts():
        raw_model = row["model"]
        model = raw_model if isinstance(raw_model, str) and raw_model else "unknown"
        match filters.group_by:
            case "model":
                key = model
            case "hour":
                key = f"{str(row['bucket']).replace('T', ' ')}:00"
            case "day":
                key = str(row["bucket"])
            case _:
                key = agent_name
        cache_read = int(row["cache_read"] or 0)
        entry = stats[key]
        entry["messages"] += int(row["messages"] or 0)
        entry["usage"] += RunUsage(
            input_tokens=int(row["input"] or 0) + cache_read,  # pydantic-ai: cached ones too
            cache_read_tokens=cache_read,
            output_tokens=int(row["output"] or 0),
        )
        entry["models"].add(model)
    for value in stats.values():  # Sets to lists, for JSON
        value["models"] = sorted(value["models"])
    return dict(stats)
