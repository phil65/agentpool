"""Context usage of a session (``/api/experimental/session/{id}/context/usage`` and ``/raw``).

A port of OpenCode's ``session/context-usage.ts`` (2.6.0) onto the projected messages.
OpenCode attributes the exact request it sends (system prompt slices, tool definitions);
AgentPool's agents build their own requests, so ``prompt`` stays empty (source
``"estimated"``) and the items of the active epoch (from the last completed compaction on)
are estimated at about 4 characters per token (3.5 for tool calls, tool output and shell
output). The measured numbers come from each assistant step's token usage: before each
step, the items added since the previous one are scaled to the provider's prompt delta when
the ratio is plausible, as OpenCode does.
"""

from dataclasses import dataclass, field
import json
from typing import TYPE_CHECKING, Any, Literal

from opencode_v2_sdk.models import (
    ModelRef,
    SessionContextUsageBucket,
    SessionContextUsageBucketItem,
    SessionContextUsageCache,
    SessionContextUsageCacheTokens,
    SessionContextUsageInfo,
    SessionContextUsageItemRef,
    SessionContextUsageMedia,
    SessionContextUsagePrompt,
    SessionContextUsageRawInfo,
    SessionContextUsageRawPart,
    SessionContextUsageStep,
    SessionContextUsageWindow,
    SessionMessageAssistant,
    SessionMessageAssistantReasoning,
    SessionMessageAssistantText,
    SessionMessageAssistantTool,
    SessionMessageCompactionCompleted,
    SessionMessageLocationSwitched,
    SessionMessageShell,
    SessionMessageSkill,
    SessionMessageSynthetic,
    SessionMessageSystem,
    SessionMessageToolStateCompleted,
    SessionMessageToolStateError,
    SessionMessageUser,
    SessionStepEnded,
    SessionStepFailed,
    ToolTextContent,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from opencode_v2_sdk.models import (
        ModelInfoLimit,
        SessionContextUsageBucketID,
        SessionMessageInfo,
    )


type Role = Literal["system", "tools", "user", "assistant", "tool"]

DEFAULT_TOP_ITEMS = 12
MAX_STEPS = 200
IMAGE_TOKEN_ESTIMATE = 1_500
PDF_TOKEN_ESTIMATE = 2_000
VIDEO_BASE64_PER_TOKEN = 500
AUDIO_BASE64_PER_TOKEN = 650

_FILE_INNER = frozenset({"read", "edit", "write", "grep", "glob", "ls"})
_FILE_DIRECT = _FILE_INNER | {"list"}
_SHELL_TOOLS = frozenset({"shell", "bash"})
_SYNTHETIC_SOURCES: dict[str, tuple[SessionContextUsageBucketID, float]] = {
    "subagent": ("agents", 4.0),
    "codemode": ("codemode", 3.5),
    "shell": ("shell", 3.5),
}


def estimate_tokens(chars: int, chars_per_token: float = 4.0) -> int:
    """Tokens of ``chars`` characters (rounded like JavaScript's ``Math.round``)."""
    return int(chars / chars_per_token + 0.5) if chars > 0 else 0


def estimate_media(mime: str, base64_length: int) -> int:
    """Tokens of one media attachment: a fixed estimate, or by size for audio and video."""
    kind = mime.lower()
    if kind.startswith("image/"):
        return IMAGE_TOKEN_ESTIMATE
    if kind == "application/pdf":
        return PDF_TOKEN_ESTIMATE
    if kind.startswith("video/"):
        return max(IMAGE_TOKEN_ESTIMATE, -(-base64_length // VIDEO_BASE64_PER_TOKEN))
    if kind.startswith("audio/"):
        return -(-base64_length // AUDIO_BASE64_PER_TOKEN)
    return 0


def _is_media(mime: str) -> bool:
    kind = mime.lower()
    return kind.startswith(("image/", "audio/", "video/")) or kind == "application/pdf"


def _snip(text: str, limit: int = 48) -> str:
    return " ".join(text.split())[:limit]


def _json(value: Any) -> str:
    try:
        return json.dumps(value, separators=(",", ":"), default=str)
    except ValueError:
        return ""


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def classify_tool_call(  # noqa: PLR0911
    name: str, tool_input: Any, metadata: Any
) -> tuple[SessionContextUsageBucketID, str, bool]:
    """Bucket, label and whether it counts as Code Mode, like OpenCode's ``classifyToolCall``."""
    args = tool_input if isinstance(tool_input, dict) else {}
    if name == "execute":
        calls = metadata.get("toolCalls") if isinstance(metadata, dict) else None
        kinds: set[str] = set()
        path = command = tool = ""
        for call in calls if isinstance(calls, list) else []:
            if not isinstance(call, dict):
                continue
            inner = _text(call.get("tool"))
            tool = tool or inner
            raw_input = call.get("input")
            call_input = raw_input if isinstance(raw_input, dict) else {}
            path = path or _text(call_input.get("path"))
            command = command or _text(call_input.get("command"))
            kinds.add(
                "files" if inner in _FILE_INNER else "shell" if inner in _SHELL_TOOLS else "other"
            )
        if kinds == {"files"}:
            return "files", path or "execute", False
        if kinds == {"shell"}:
            return "shell", _snip(command) or "shell", False
        return "codemode", f"execute ({tool})" if tool else "execute", True
    if name == "skill":
        return "skills", _text(args.get("id")) or "skill", False
    if name in {"subagent", "task"}:
        return "agents", _snip(_text(args.get("description"))) or name, False
    if name in _FILE_DIRECT:
        label = (
            _text(args.get("path"))
            or _text(args.get("filePath"))
            or _text(args.get("pattern"))
            or name
        )
        return "files", label, False
    if name in _SHELL_TOOLS:
        return "shell", _snip(_text(args.get("command"))) or "shell", False
    return "codemode", name, True


@dataclass
class _Wire:
    """One part of the request as the model sees it, with its estimate."""

    wire: str
    role: Role
    category: SessionContextUsageBucketID
    title: str
    chars: int
    tokens: int
    ref: SessionContextUsageItemRef | None = None
    meta: str | None = None
    group: str | None = None
    """Tool call and its result count as one item."""
    direction: Literal["in", "out"] | None = None
    code_mode: bool = False
    media_bytes: int | None = None


@dataclass
class _Step:
    """A measured assistant step: the provider's numbers for the prompt it was sent."""

    seq: int
    message_id: str
    model_key: str
    prompt: int
    input: int
    output: int
    reasoning: int
    cache_read: int
    cache_write: int


@dataclass
class _Epoch:
    entries: list[_Wire | _Step]
    compaction_count: int
    model: ModelRef | None


def _message_ref(message_id: str, **kwargs: Any) -> SessionContextUsageItemRef:
    return SessionContextUsageItemRef(kind="message", message_id=message_id, **kwargs)


def _part_ref(message_id: str, **kwargs: Any) -> SessionContextUsageItemRef:
    return SessionContextUsageItemRef(kind="part", message_id=message_id, **kwargs)


def _wire(index: int, part: int, parts: int) -> str:
    return f"messages[{index}].content[{part}]" if parts > 1 else f"messages[{index}]"


def _user_wires(message: SessionMessageUser, index: int) -> list[_Wire]:
    wires: list[_Wire] = []

    def add(
        category: SessionContextUsageBucketID, title: str, chars: int, tokens: int, **kw: Any
    ) -> None:
        wires.append(_Wire("", "user", category, title, chars, tokens, **kw))

    for position, skill in enumerate(message.skills or []):
        if skill.text is not None:
            chars = len(skill.text)
            ref = _message_ref(message.id, index=position, name=skill.name)
            add("skills", skill.name, chars, estimate_tokens(chars), ref=ref)
    if message.text:
        chars = len(message.text)
        title = _snip(message.text) or "User message"
        add("chat", title, chars, estimate_tokens(chars), ref=_message_ref(message.id))
    for position, file in enumerate(message.files or []):
        title = file.name or file.mime
        ref = _message_ref(message.id, index=position, **({"name": file.name} if file.name else {}))
        size = round(len(file.data) * 0.75)
        if _is_media(file.mime):
            tokens = estimate_media(file.mime, len(file.data))
            add("media", title, 0, tokens, ref=ref, meta=file.mime, media_bytes=size)
        else:
            add("files", title, size, estimate_tokens(size), ref=ref)
    for position, wire in enumerate(wires):
        wire.wire = _wire(index, position, len(wires))
    return wires


def _synthetic_wire(message: SessionMessageSynthetic, index: int) -> _Wire:
    source = _text((message.metadata or {}).get("source"))
    category, chars_per_token = _SYNTHETIC_SOURCES.get(source, ("notices", 4.0))
    hit = source in _SYNTHETIC_SOURCES
    label = message.description or (source if hit else f"{source} notice" if source else "notice")
    chars = len(message.text)
    return _Wire(
        wire=f"messages[{index}]",
        role="user",
        category=category,
        title=label,
        chars=chars,
        tokens=estimate_tokens(chars, chars_per_token),
        ref=_message_ref(message.id),
    )


def _assistant_wires(message: SessionMessageAssistant, index: int) -> tuple[list[_Wire], int]:
    """Wires of an assistant message and how many request messages it becomes."""
    wires: list[_Wire] = []
    content = message.content
    reasoning_parts = sum(isinstance(p, SessionMessageAssistantReasoning) for p in content)
    reasoning_tokens = max(0, int(message.tokens.reasoning)) if message.tokens else 0
    reasoning_seen = 0
    results: list[SessionMessageAssistantTool] = []
    for position, part in enumerate(content):
        wire = _wire(index, position, len(content))
        match part:
            case SessionMessageAssistantText(text=text):
                wires.append(
                    _Wire(
                        wire=wire,
                        role="assistant",
                        category="chat",
                        title=_snip(text) or "Assistant reply",
                        chars=len(text),
                        tokens=estimate_tokens(len(text)),
                        ref=_part_ref(message.id, index=position),
                    )
                )
            case SessionMessageAssistantReasoning(text=text):
                if reasoning_tokens > 0 and reasoning_parts > 0:
                    extra = 1 if reasoning_seen < reasoning_tokens % reasoning_parts else 0
                    tokens = reasoning_tokens // reasoning_parts + extra
                    reasoning_seen += 1
                else:
                    tokens = estimate_tokens(len(text))
                wires.append(
                    _Wire(
                        wire=wire,
                        role="assistant",
                        category="reasoning",
                        title=(_snip(text) or "Reasoning") if text else "Encrypted thinking",
                        chars=len(text),
                        tokens=tokens,
                        ref=_part_ref(message.id, index=position, name="reasoning"),
                    )
                )
            case SessionMessageAssistantTool(id=call_id, name=name, state=state):
                metadata = (
                    state.metadata
                    if isinstance(
                        state, SessionMessageToolStateCompleted | SessionMessageToolStateError
                    )
                    else None
                )
                tool_input = getattr(state, "input", None)
                category, label, code_mode = classify_tool_call(name, tool_input, metadata)
                chars = len(name) + len(_json(tool_input))
                wires.append(
                    _Wire(
                        wire=wire,
                        role="assistant",
                        category=category,
                        title=label,
                        chars=chars,
                        tokens=estimate_tokens(chars, 3.5),
                        ref=_part_ref(message.id, part_id=call_id, tool_name=name),
                        group=f"{message.id}:{call_id}",
                        direction="in",
                        code_mode=code_mode,
                    )
                )
                if isinstance(state, SessionMessageToolStateError) or getattr(
                    state, "content", None
                ):
                    results.append(part)
    for position, tool in enumerate(results):
        state = tool.state
        output = getattr(state, "content", None) or []
        metadata = (
            state.metadata
            if isinstance(state, SessionMessageToolStateCompleted | SessionMessageToolStateError)
            else None
        )
        category, label, code_mode = classify_tool_call(tool.name, state.input, metadata)
        ref = _part_ref(message.id, part_id=tool.id, tool_name=tool.name)
        wire = _wire(index + 1, position, len(results))
        # A failed call goes back to the model as its error plus any content.
        text_chars = (
            len(_json(state.error.model_dump(mode="json", by_alias=True, exclude_none=True)))
            if isinstance(state, SessionMessageToolStateError)
            else 0
        )
        for content_index, item in enumerate(output):
            if isinstance(item, ToolTextContent):
                text_chars += len(item.text)
                continue
            comma = item.uri.find(",") if item.uri.startswith("data:") else -1
            base64_length = len(item.uri) - comma - 1 if comma >= 0 else len(item.uri)
            tokens = estimate_media(item.mime, base64_length)
            if tokens <= 0:
                continue
            extra = {"name": item.name} if item.name else {}
            wires.append(
                _Wire(
                    wire=wire,
                    role="tool",
                    category="media",
                    title=item.name or item.mime,
                    chars=0,
                    tokens=tokens,
                    ref=ref.model_copy(update={"index": content_index, **extra}),
                    meta=item.mime,
                    media_bytes=round(base64_length * 0.75) if comma >= 0 else 0,
                )
            )
        if text_chars > 0:
            wires.append(
                _Wire(
                    wire=wire,
                    role="tool",
                    category=category,
                    title=label,
                    chars=text_chars,
                    tokens=estimate_tokens(text_chars, 3.5),
                    ref=ref,
                    group=f"{message.id}:{tool.id}",
                    direction="out",
                    code_mode=code_mode,
                )
            )
    return wires, 2 if results else 1


def _step_seqs(events: Iterable[Any]) -> dict[str, int]:
    """Durable sequence number of the event that settled each assistant step."""
    return {
        event.data.assistant_message_id: event.durable.seq
        for event in events
        if isinstance(event, SessionStepEnded | SessionStepFailed)
    }


def project_epoch(
    messages: Sequence[SessionMessageInfo],
    events: Iterable[Any] = (),
    default_model: ModelRef | None = None,
) -> _Epoch:
    """Measured steps and estimated request parts of the active epoch, in request order.

    The model is the last assistant message's (also before a compaction), else ``default_model``
    (the session's).
    """
    completed = [
        i for i, m in enumerate(messages) if isinstance(m, SessionMessageCompactionCompleted)
    ]
    epoch = messages[completed[-1] :] if completed else messages
    seqs = _step_seqs(events)
    entries: list[_Wire | _Step] = []
    model = next(
        (m.model for m in reversed(messages) if isinstance(m, SessionMessageAssistant)),
        default_model,
    )
    index = 0
    for message in epoch:
        match message:
            case SessionMessageAssistant():
                tokens = message.tokens
                if tokens is not None:
                    prompt = max(0, int(tokens.input + tokens.cache.read + tokens.cache.write))
                    if prompt > 0:
                        entries.append(
                            _Step(
                                seq=seqs.get(message.id, 0),
                                message_id=message.id,
                                model_key=f"{message.model.provider_id}/{message.model.id}",
                                prompt=prompt,
                                input=max(0, int(tokens.input)),
                                output=max(0, int(tokens.output)),
                                reasoning=max(0, int(tokens.reasoning)),
                                cache_read=max(0, int(tokens.cache.read)),
                                cache_write=max(0, int(tokens.cache.write)),
                            )
                        )
                wires, used = _assistant_wires(message, index)
                entries.extend(wires)
                index += used
            case SessionMessageUser():
                wires = _user_wires(message, index)
                entries.extend(wires)
                index += 1 if wires else 0
            case SessionMessageSynthetic():
                entries.append(_synthetic_wire(message, index))
                index += 1
            case SessionMessageSystem(text=text) if text:
                entries.append(
                    _Wire(
                        wire=f"messages[{index}]",
                        role="system",
                        category="notices",
                        title=message.description or "system update",
                        chars=len(text),
                        tokens=max(1, estimate_tokens(len(text))),
                        ref=_message_ref(message.id),
                    )
                )
                index += 1
            case SessionMessageSkill():
                chars = len(message.text)
                entries.append(
                    _Wire(
                        wire=f"messages[{index}]",
                        role="user",
                        category="skills",
                        title=message.name,
                        chars=chars,
                        tokens=estimate_tokens(chars),
                        ref=_message_ref(message.id, name=message.name),
                    )
                )
                index += 1
            case SessionMessageShell() if not (message.metadata or {}).get("background"):
                # Background shell results enter the context through their completion notice.
                chars = len(message.command) + (len(message.output.output) if message.output else 0)
                entries.append(
                    _Wire(
                        wire=f"messages[{index}]",
                        role="user",
                        category="shell",
                        title=_snip(message.command) or "shell",
                        chars=chars,
                        tokens=estimate_tokens(chars, 3.5),
                        ref=_message_ref(message.id),
                    )
                )
                index += 1
            case SessionMessageLocationSwitched():
                chars = len(message.location.directory)
                entries.append(
                    _Wire(
                        wire=f"messages[{index}]",
                        role="user",
                        category="notices",
                        title=message.location.directory,
                        chars=chars,
                        tokens=estimate_tokens(chars),
                        ref=_message_ref(message.id),
                    )
                )
                index += 1
            case SessionMessageCompactionCompleted(summary=summary):
                chars = len(summary)
                entries.append(
                    _Wire(
                        wire=f"messages[{index}]",
                        role="user",
                        category="compaction",
                        title="Compaction checkpoint",
                        chars=chars,
                        tokens=estimate_tokens(chars),
                        ref=SessionContextUsageItemRef(kind="compaction", message_id=message.id),
                    )
                )
                index += 1
            case _:
                pass
    return _Epoch(entries=entries, compaction_count=len(completed), model=model)


@dataclass
class _Item:
    id: str
    label: str
    tokens: int
    chars: int
    ref: SessionContextUsageItemRef | None
    in_tok: int = 0
    out_tok: int = 0


@dataclass
class _Bucket:
    tokens: int = 0
    count: int = 0
    in_tok: int = 0
    out_tok: int = 0
    items: list[_Item] = field(default_factory=list)


@dataclass
class _Attribution:
    last_step: _Step | None
    buckets: list[SessionContextUsageBucket]
    steps: list[SessionContextUsageStep]
    media: SessionContextUsageMedia
    cache: SessionContextUsageCache


def _attribute(entries: list[_Wire | _Step], top_items: int) -> _Attribution:  # noqa: PLR0915
    """Attribute the epoch to buckets, stopping at the last measured step (OpenCode's way)."""
    last_index = max((i for i, e in enumerate(entries) if isinstance(e, _Step)), default=-1)
    buckets: dict[SessionContextUsageBucketID, _Bucket] = {}
    grouped: dict[str, _Item] = {}
    steps: list[SessionContextUsageStep] = []
    pending: dict[SessionContextUsageBucketID, int] = {}
    pending_wires: list[_Wire] = []
    top: tuple[int, str] = (-1, "")
    previous_prompt: int | None = None
    previous_model_key: str | None = None
    last_step: _Step | None = None
    total_input = total_read = total_write = misses = 0
    media_count = media_bytes = 0
    counter = 0

    def commit(wire: _Wire, tokens: int) -> None:
        nonlocal top, counter
        if tokens <= 0:
            return
        bucket = buckets.setdefault(wire.category, _Bucket())
        bucket.tokens += tokens
        if wire.code_mode and wire.direction == "in":
            bucket.in_tok += tokens
        if wire.code_mode and wire.direction == "out":
            bucket.out_tok += tokens
        hit = grouped.get(wire.group) if wire.group else None
        if hit is not None:
            hit.tokens += tokens
            hit.chars += wire.chars
            hit.in_tok += tokens if wire.direction == "in" else 0
            hit.out_tok += tokens if wire.direction == "out" else 0
        else:
            counter += 1
            item = _Item(
                id=wire.group or f"item:{counter}",
                label=wire.title,
                tokens=tokens,
                chars=wire.chars,
                ref=wire.ref,
                in_tok=tokens if wire.direction == "in" else 0,
                out_tok=tokens if wire.direction == "out" else 0,
            )
            bucket.count += 1
            bucket.items.append(item)
            if wire.group:
                grouped[wire.group] = item
        pending[wire.category] = pending.get(wire.category, 0) + tokens
        if tokens > top[0]:
            top = (tokens, wire.title)

    for entry in entries[: last_index + 1] if last_index >= 0 else entries:
        if isinstance(entry, _Wire):
            if entry.media_bytes is not None:
                media_count += 1
                media_bytes += entry.media_bytes
            if entry.tokens > 0:
                pending_wires.append(entry)
            continue
        model_changed = previous_model_key is not None and previous_model_key != entry.model_key
        first = previous_prompt is None or model_changed
        delta = entry.prompt if first or previous_prompt is None else entry.prompt - previous_prompt
        # A provider dropping earlier thinking on a new user turn shrinks the prompt sharply.
        if not first and delta < 0 and (reasoning := buckets.get("reasoning")) and reasoning.tokens:
            keep = max(0, reasoning.tokens + delta)
            scale = keep / reasoning.tokens
            reasoning.tokens = keep
            for item in reasoning.items:
                item.tokens = round(item.tokens * scale)
            reasoning.items = [item for item in reasoning.items if item.tokens > 0]
            reasoning.count = len(reasoning.items)
        estimated = sum(w.tokens for w in pending_wires)
        ratio = delta / estimated if not first and delta > 0 and estimated > 0 else 1.0
        calibrate = not first and delta > 0 and estimated > 0 and 0.3 <= ratio <= 3.0  # noqa: PLR2004
        remaining = delta
        for position, wire in enumerate(pending_wires):
            if not calibrate:
                tokens = wire.tokens
            elif position == len(pending_wires) - 1:
                tokens = max(0, remaining)
            else:
                tokens = round(wire.tokens * ratio)
            remaining -= tokens
            commit(wire, tokens)
        primary = max(pending, key=lambda k: pending[k]) if pending else None
        label = (top[1] or ("initial request" if first else "continuation"))[:64]
        steps.append(
            SessionContextUsageStep(
                seq=entry.seq,
                message_id=entry.message_id,
                prompt=entry.prompt,
                input=entry.input,
                output=entry.output,
                reasoning=entry.reasoning,
                cache_read=entry.cache_read,
                cache_write=entry.cache_write,
                delta=delta,
                primary=primary,
                label=label,
            )
        )
        total_input += entry.input
        total_read += entry.cache_read
        total_write += entry.cache_write
        if (
            len(steps) > 1
            and not model_changed
            and entry.prompt > 0
            and entry.cache_read / entry.prompt < 0.5  # noqa: PLR2004
        ):
            misses += 1
        previous_prompt = entry.prompt
        previous_model_key = entry.model_key
        last_step = entry
        pending.clear()
        pending_wires = []
        top = (-1, "")
    if last_index < 0:  # nothing measured yet: the estimates as they are
        for wire in pending_wires:
            commit(wire, wire.tokens)

    def code_mode(bucket_id: str, value: int) -> int | None:
        return value if bucket_id == "codemode" and value > 0 else None

    built = [
        SessionContextUsageBucket(
            id=bucket_id,
            tokens=bucket.tokens,
            count=bucket.count,
            in_tok=code_mode(bucket_id, bucket.in_tok),
            out_tok=code_mode(bucket_id, bucket.out_tok),
            items=[
                SessionContextUsageBucketItem(
                    id=item.id,
                    label=item.label,
                    tokens=item.tokens,
                    chars=item.chars,
                    ref=item.ref,
                    in_tok=code_mode(bucket_id, item.in_tok),
                    out_tok=code_mode(bucket_id, item.out_tok),
                )
                for item in sorted(bucket.items, key=lambda i: -i.tokens)[:top_items]
            ],
        )
        for bucket_id, bucket in buckets.items()
        if bucket.tokens > 0
    ]
    built.sort(key=lambda b: -b.tokens)
    last = SessionContextUsageCacheTokens(
        input=last_step.input if last_step else 0,
        cache_read=last_step.cache_read if last_step else 0,
        cache_write=last_step.cache_write if last_step else 0,
    )
    session = SessionContextUsageCacheTokens(
        input=total_input, cache_read=total_read, cache_write=total_write
    )
    return _Attribution(
        last_step=last_step,
        buckets=built,
        steps=steps[-MAX_STEPS:],
        media=SessionContextUsageMedia(count=media_count, bytes=media_bytes),
        cache=SessionContextUsageCache(last=last, session=session, misses=misses),
    )


def input_window(limit: ModelInfoLimit) -> int:
    """Input tokens a model accepts (OpenCode's ``inputWindow``)."""
    if limit.input and limit.context:
        return max(0, min(limit.input, limit.context))
    return max(0, limit.input or limit.context)


def context_usage(
    session_id: str,
    through_seq: int,
    messages: Sequence[SessionMessageInfo],
    events: Iterable[Any] = (),
    *,
    default_model: ModelRef | None = None,
    top_items: int = DEFAULT_TOP_ITEMS,
) -> SessionContextUsageInfo:
    """Context occupancy of the active epoch with its bucket breakdown.

    ``window.limit`` is 0 (unknown): the caller fills it from the model catalog.
    """
    epoch = project_epoch(messages, events, default_model)
    attribution = _attribute(epoch.entries, top_items)
    last_step = attribution.last_step
    window = SessionContextUsageWindow(
        measured=last_step.prompt if last_step else 0,
        limit=0,
        last_output=last_step.output if last_step else 0,
        last_reasoning=last_step.reasoning if last_step else 0,
        model=epoch.model,
    )
    return SessionContextUsageInfo(
        session_id=session_id,
        through_seq=through_seq,
        compacted=epoch.compaction_count > 0,
        compaction_count=epoch.compaction_count,
        estimated_total=sum(b.tokens for b in attribution.buckets),
        window=window,
        cache=attribution.cache,
        media=attribution.media,
        prompt=SessionContextUsagePrompt(source="estimated", system=[], tools=[]),
        buckets=attribution.buckets,
        steps=attribution.steps,
    )


def context_raw(
    session_id: str,
    through_seq: int,
    messages: Sequence[SessionMessageInfo],
    events: Iterable[Any] = (),
    *,
    default_model: ModelRef | None = None,
) -> SessionContextUsageRawInfo:
    """The estimated request parts of the active epoch, in request order."""
    epoch = project_epoch(messages, events, default_model)
    parts: list[SessionContextUsageRawPart] = []
    offset = 0
    last_prompt = 0
    for entry in epoch.entries:
        if isinstance(entry, _Step):
            last_prompt = entry.prompt
            continue
        parts.append(
            SessionContextUsageRawPart(
                index=len(parts),
                slot="messages",
                wire=entry.wire,
                role=entry.role,
                category=entry.category,
                title=entry.title,
                chars=entry.chars,
                tokens=entry.tokens,
                offset_tokens=offset,
                meta=entry.meta,
                ref=entry.ref,
            )
        )
        offset += entry.tokens
    return SessionContextUsageRawInfo(
        session_id=session_id,
        through_seq=through_seq,
        source="estimated",
        model=epoch.model,
        measured_prompt=last_prompt,
        parts=parts,
    )
