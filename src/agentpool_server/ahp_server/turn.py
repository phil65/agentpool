"""A turn as AHP shows it: an agent's events become actions of its chat.

The same converter makes the turns of stored conversations (``history.py``), so a chat looks
the same live and restored.
"""

import asyncio
import base64
from dataclasses import dataclass, field
import difflib
import json
import time
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic_ai import BinaryContent, FileUrl
from pydantic_ai.messages import (
    BaseToolCallPart,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPartDelta,
)

from agentpool.agents.events import (
    CommandCompleteEvent,
    CommandOutputEvent,
    CompactionEvent,
    DiffContentItem,
    FileContentItem,
    NoticeEvent,
    PatchContentItem,
    RetryEvent,
    RunErrorEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    TextContentItem,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)
from agentpool.utils.time_utils import ms_to_datetime, now_ms
from agentpool_server.ahp_server.models import (
    ChatActivityChangedAction,
    ChatDeltaAction,
    ChatErrorAction,
    ChatReasoningAction,
    ChatResponsePartAction,
    ChatToolCallCompleteAction,
    ChatToolCallContentChangedAction,
    ChatToolCallDeltaAction,
    ChatToolCallReadyAction,
    ChatToolCallStartAction,
    ChatTurnCancelledAction,
    ChatTurnCompleteAction,
    ChatTurnStartedAction,
    ChatUsageAction,
    ContentRef,
    ErrorInfo,
    ErrorResponsePart,
    FileEditDiffStats,
    FileEditSide,
    MarkdownResponsePart,
    ReasoningResponsePart,
    SystemNotificationResponsePart,
    ToolCallResult,
    ToolCallResultError,
    ToolResultEmbeddedResourceContent,
    ToolResultFileEditContent,
    ToolResultTextContent,
    UsageInfo,
)
from agentpool_server.ahp_server.wire import timestamp, tool_file_uri


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pydantic import BaseModel
    from pydantic_ai import RunUsage

    from agentpool.agents.events import StreamWithCommandsEvent
    from agentpool.messaging import ChatMessage
    from agentpool_server.ahp_server.content import ContentStore
    from agentpool_server.ahp_server.models import (
        ConfirmationOption,
        Message,
        ToolResultContent,
    )


PROGRESS_INTERVAL = 0.2
"""Seconds between two updates of a running tool's output (it is sent in full each time)."""

MAX_LIVE_OUTPUT = 20_000
"""Characters of a running tool's output that are shown: its end. The result has it all."""


@dataclass
class _OpenPart:
    """The response part that streamed text is added to."""

    kind: Literal["markdown", "reasoning"]
    part_id: str
    started: int


@dataclass
class _Tool:
    """A tool call of the turn."""

    name: str
    title: str
    state: Literal["streaming", "running", "asking", "ended"] = "streaming"
    streamed_input: bool = False
    output: str = ""
    diffs: dict[str, tuple[str | None, str]] = field(default_factory=dict)
    """The content of changed files before the call, and now."""
    patches: dict[str, str] = field(default_factory=dict)
    """Changes of files of which only the patch is known."""
    last_update: float = 0.0
    later: asyncio.TimerHandle | None = None
    """Shows the output that came right after an update."""


def _json(value: Any) -> str:
    try:
        return json.dumps(value, indent=2, default=str, ensure_ascii=False)
    except TypeError, ValueError:
        return str(value)


def _result_content(result: Any) -> list[ToolResultContent]:
    """What a tool returned, as content to show."""
    match result:
        case None | "":
            return []
        case str():
            return [ToolResultTextContent(text=result)]
        case BinaryContent(data=data, media_type=media_type):
            encoded = base64.b64encode(data).decode()
            return [ToolResultEmbeddedResourceContent(data=encoded, content_type=media_type)]
        case FileUrl(url=url):
            return [ToolResultTextContent(text=url)]
        case list() if any(isinstance(item, BinaryContent) for item in result):
            return [content for item in result for content in _result_content(item)]
        case _:
            return [ToolResultTextContent(text=_json(result))]


def _line_changes(before: str, after: str) -> FileEditDiffStats:
    lines = difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)
    changed = [line[0] for line in lines if line[:3] not in {"---", "+++"}]
    return FileEditDiffStats(added=changed.count("+"), removed=changed.count("-"))


class TurnConverter:
    """Turns one run of an agent into actions of its chat.

    A run can become several turns: AHP has no user message within a turn, so a message that
    steers it ends the turn, and what follows is a new one (:meth:`steered`).
    """

    def __init__(
        self,
        turn_id: str,
        emit: Callable[[BaseModel], None],
        contents: ContentStore,
        *,
        directory: str = "/",
        clock: Callable[[], int] = now_ms,
    ) -> None:
        """Start with a turn that is in the chat already (``chat/turnStarted``).

        Args:
            turn_id: The turn
            emit: Takes the actions
            contents: Where the content of edited files goes, for clients to read
            directory: Where the agent works: relative paths of its tools start there
            clock: Current time in milliseconds (another one when restoring history)
        """
        self.turn_id = turn_id
        self.errors: list[str] = []
        self._emit = emit
        self._contents = contents
        self._directory = directory
        self._clock = clock
        self._started = clock()
        self._part: _OpenPart | None = None
        self._tools: dict[str, _Tool] = {}
        self._streaming: dict[int, str] = {}
        """Tool calls whose arguments stream, by the index of their part."""
        self._steering: list[tuple[str, Message]] = []
        """Messages the run took in, which start their turn once no tool runs."""
        self._shown = False
        """Whether the agent's answer has been shown (some agents only send it at the end)."""
        self._waiting = False
        """Whether the chat says that a request is retried."""
        self._ended = False

    # --- lifecycle -----------------------------------------------------------------------

    def _duration(self) -> int:
        return max(self._clock() - self._started, 0)

    def _send(self, action: BaseModel) -> None:
        if not self._ended:
            self._emit(action)

    def complete(self) -> None:
        """The run ended normally."""
        self._settle()
        if self.errors:
            self.fail("; ".join(self.errors))
            return
        self._send(ChatTurnCompleteAction(turn_id=self.turn_id, duration=self._duration()))
        self._ended = True

    def cancel(self) -> None:
        """The run was stopped, but not by a client's ``chat/turnCancelled``."""
        self._settle()
        self._send(ChatTurnCancelledAction(turn_id=self.turn_id, duration=self._duration()))
        self._ended = True

    def fail(self, message: str, error_type: str = "error") -> None:
        """The run failed."""
        self._settle()
        part = ErrorResponsePart(error=ErrorInfo(error_type=error_type, message=message))
        action = ChatErrorAction(turn_id=self.turn_id, duration=self._duration(), part=part)
        self._send(action)
        self._ended = True

    def detach(self) -> None:
        """A client ended the turn: what the run still does isn't shown."""
        self._ended = True

    def _settle(self) -> None:
        """Nothing comes any more: messages the run took in needn't wait for its tools."""
        for tool in self._tools.values():
            tool.state = "ended"
        self._split()
        self._close()

    def _close(self) -> None:
        self._end_part()
        self._set_waiting(None)

    # --- steering ------------------------------------------------------------------------

    def steered(self, message_id: str, message: Message) -> None:
        """The run took in a message of the user: go on in a new turn, which it starts.

        Ending a turn cancels its running tools, so that waits for them.
        """
        self._steering.append((message_id, message))
        self._split()

    def _split(self) -> None:
        if any(tool.state != "ended" for tool in self._tools.values()):
            return
        steering, self._steering = self._steering, []
        for message_id, message in steering:
            self._close()
            self._send(ChatTurnCompleteAction(turn_id=self.turn_id, duration=self._duration()))
            self.turn_id = str(uuid4())
            self._started = self._clock()
            self._send(
                ChatTurnStartedAction(
                    turn_id=self.turn_id,
                    started_at=timestamp(),
                    message=message,
                    queued_message_id=message_id,
                )
            )

    # --- events --------------------------------------------------------------------------

    def handle(self, event: StreamWithCommandsEvent[Any]) -> None:
        """Show an event of the run."""
        match event:
            case PartStartEvent() | PartDeltaEvent():
                self._on_part(event)
            case ToolCallStartEvent():
                self._start_tool(event.tool_call_id, event.tool_name, event.title)
                self._call_tool(event.tool_call_id, event.raw_input, event.title)
            case ToolCallProgressEvent(tool_call_id=call_id) if call_id:
                self._on_progress(event)
            case ToolCallCompleteEvent():
                self._on_tool_end(event)
            case StreamCompleteEvent(message=message):
                self._on_message(message)
            case RunErrorEvent(message=message, agent_name=agent_name):
                self.errors.append(f"[{agent_name}] {message}" if agent_name else message)
            case CommandOutputEvent(output=output) if output:
                self._text("markdown", output if output.endswith("\n") else f"{output}\n")
            case CommandCompleteEvent(command=command, success=False):
                self.errors.append(f"Command /{command} failed")
            case CommandCompleteEvent():
                self._end_part()
                self._shown = True
            case NoticeEvent(title=title, description=description):
                self._notify(f"{title}: {description}" if description else title)
            case RetryEvent():
                self._set_waiting(event.format())
            case CompactionEvent(phase="completed"):
                self._notify("The conversation was compacted")
            case CompactionEvent(phase="failed", error=error):
                self._notify(f"Compacting the conversation failed: {error or 'unknown error'}")
            case SubAgentEvent(event=ToolCallCompleteEvent(tool_call_id=call_id) as ended):
                if call_id in self._tools:  # It was shown here to ask the user about it
                    self._on_tool_end(ended)
            case _:
                pass

    def _on_part(self, event: PartStartEvent | PartDeltaEvent) -> None:
        match event:
            case PartStartEvent(part=TextPart(content=content)):
                self._end_part("markdown")
                self._text("markdown", content)
            case PartDeltaEvent(delta=TextPartDelta(content_delta=content)):
                self._text("markdown", content)
            case PartStartEvent(part=ThinkingPart(content=content)):
                if content and self._part is not None and self._part.kind == "reasoning":
                    content = f"\n\n{content}"  # One run of reasoning is one part
                self._text("reasoning", content)
            case PartDeltaEvent(delta=ThinkingPartDelta(content_delta=content)):
                self._text("reasoning", content or "")
            case PartStartEvent(index=index, part=BaseToolCallPart() as call):
                self._start_tool(call.tool_call_id, call.tool_name)
                self._streaming[index] = call.tool_call_id
                self._stream_input(call.tool_call_id, call.args)
            case PartDeltaEvent(index=index, delta=ToolCallPartDelta(args_delta=args)):
                if (call_id := self._streaming.get(index)) is not None:
                    self._stream_input(call_id, args)
            case _:
                pass

    def _on_message(self, message: ChatMessage[Any]) -> None:
        """The final answer: its usage, and itself if nothing of it was streamed."""
        if not self._shown and message.content:
            content = message.content
            self._text("markdown", content if isinstance(content, str) else _json(content))
        self._report_usage(message.usage, message.model_name)

    def _report_usage(self, usage: RunUsage, model: str | None) -> None:
        if not usage.input_tokens and not usage.output_tokens:
            return
        info = UsageInfo(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens or None,
            model=model,
        )
        self._send(ChatUsageAction(turn_id=self.turn_id, usage=info))

    def _notify(self, text: str) -> None:
        self._end_part()
        part = SystemNotificationResponsePart(content=text)
        self._send(ChatResponsePartAction(turn_id=self.turn_id, part=part))

    def _set_waiting(self, activity: str | None) -> None:
        if activity is not None or self._waiting:
            self._waiting = activity is not None
            self._send(ChatActivityChangedAction(activity=activity))

    # --- text ----------------------------------------------------------------------------

    def _text(self, kind: Literal["markdown", "reasoning"], text: str) -> None:
        """Add streamed text to the open part, or to a new one."""
        if not text:
            return
        self._set_waiting(None)
        if self._part is None or self._part.kind != kind:
            self._end_part()
            self._part = _OpenPart(kind, str(uuid4()), self._clock())
            match kind:
                case "markdown":
                    self._shown = True
                    part = MarkdownResponsePart(id=self._part.part_id, content=text)
                case "reasoning":
                    part = ReasoningResponsePart(
                        id=self._part.part_id, content=text, started_at=self._time()
                    )
            self._send(ChatResponsePartAction(turn_id=self.turn_id, part=part))
            return
        action = ChatDeltaAction if kind == "markdown" else ChatReasoningAction
        self._send(action(turn_id=self.turn_id, part_id=self._part.part_id, content=text))

    def _time(self) -> str:
        return timestamp(ms_to_datetime(self._clock()))

    def _end_part(self, kind: Literal["markdown"] | None = None) -> None:
        """What comes next is another part (with ``kind``: only if one of it is open)."""
        part = self._part
        if part is None or (kind is not None and part.kind != kind):
            return
        self._part = None
        if part.kind == "reasoning":
            duration = max(self._clock() - part.started, 0)
            self._send(
                ChatReasoningAction(
                    turn_id=self.turn_id, part_id=part.part_id, content="", duration=duration
                )
            )

    # --- tool calls ----------------------------------------------------------------------

    def _start_tool(self, call_id: str, name: str, title: str = "") -> None:
        if call_id in self._tools:
            return
        self._set_waiting(None)
        self._end_part()
        self._tools[call_id] = _Tool(name=name, title=title or name)
        self._send(
            ChatToolCallStartAction(
                turn_id=self.turn_id, tool_call_id=call_id, tool_name=name, display_name=name
            )
        )

    def _stream_input(self, call_id: str, args: str | Mapping[str, Any] | None) -> None:
        if not args or self._tools[call_id].state != "streaming":
            return
        content = args if isinstance(args, str) else json.dumps(args)
        self._tools[call_id].streamed_input = True
        self._send(
            ChatToolCallDeltaAction(turn_id=self.turn_id, tool_call_id=call_id, content=content)
        )

    def _call_tool(self, call_id: str, args: dict[str, Any], title: str = "") -> None:
        """The arguments are complete and the tool runs, or a running one has a new title."""
        tool = self._tools[call_id]
        renamed = bool(title) and title != tool.title
        tool.title = title or tool.title
        # Saying it again resets what a running call has shown
        fresh = tool.state == "streaming" or (tool.state == "running" and not tool.last_update)
        if not fresh or (tool.state == "running" and not renamed):
            return
        tool.state = "running"
        self._send(
            ChatToolCallReadyAction(
                turn_id=self.turn_id,
                tool_call_id=call_id,
                invocation_message=tool.title,
                tool_input=_json(args) if args else None,
                confirmed="not-needed",
            )
        )

    def ask(
        self,
        call_id: str,
        name: str,
        args: dict[str, Any],
        *,
        question: str,
        options: list[ConfirmationOption],
    ) -> None:
        """Show that a tool call waits for the user's decision."""
        self._start_tool(call_id, name)  # Asked before its start was seen, or of a subagent
        self._tools[call_id].state = "asking"
        self._send(
            ChatToolCallReadyAction(
                turn_id=self.turn_id,
                tool_call_id=call_id,
                invocation_message=self._tools[call_id].title,
                tool_input=_json(args) if args else None,
                confirmation_title=question,
                options=options,
            )
        )

    def answered(self, call_id: str, *, approved: bool) -> None:
        """The user decided (their action has changed the chat already)."""
        if (tool := self._tools.get(call_id)) is not None and tool.state == "asking":
            tool.state = "running" if approved else "ended"
            tool.last_update = time.monotonic()  # Shown as confirmed from now on

    def _on_progress(self, event: ToolCallProgressEvent) -> None:
        call_id = event.tool_call_id
        if call_id not in self._tools:
            self._start_tool(call_id, event.tool_name or "tool", event.title or "")
        tool = self._tools[call_id]
        if tool.state in {"asking", "ended"}:
            return
        self._call_tool(call_id, event.tool_input or {}, event.title or "")
        texts: list[str] = []
        for item in event.items:
            match item:
                case TextContentItem(text=text) | FileContentItem(content=text):
                    texts.append(text)
                case DiffContentItem(path=path, old_text=old, new_text=new):
                    before = tool.diffs[path][0] if path in tool.diffs else old
                    tool.diffs[path] = (before, new)
                case PatchContentItem(path=path, patch=patch):
                    tool.patches[path] = patch
                case _:
                    pass
        process = event.process
        if process is not None and process.output is not None:
            tool.output = process.output if process.snapshot else tool.output + process.output
        elif event.replace_content and texts:
            tool.output = "".join(texts)
        elif process is None:
            tool.output += "".join(texts)
        self._show_output(call_id, tool)

    def _show_output(self, call_id: str, tool: _Tool) -> None:
        """Show what a running tool has done so far, or do so soon if that was just shown."""
        if tool.state != "running" or tool.later is not None:
            return
        wait = tool.last_update + PROGRESS_INTERVAL - time.monotonic()
        if wait > 0:

            def show() -> None:
                tool.later = None
                self._show_output(call_id, tool)

            tool.later = asyncio.get_running_loop().call_later(wait, show)
            return
        content = self._edits(call_id, tool)
        if tool.output:
            content.append(ToolResultTextContent(text=tool.output[-MAX_LIVE_OUTPUT:]))
        if not content:
            return
        tool.last_update = time.monotonic()
        self._send(
            ChatToolCallContentChangedAction(
                turn_id=self.turn_id, tool_call_id=call_id, content=content
            )
        )

    def _on_tool_end(self, event: ToolCallCompleteEvent) -> None:
        call_id = event.tool_call_id
        self._start_tool(call_id, event.tool_name)
        tool = self._tools[call_id]
        if tool.state == "ended":  # Denied: the chat has it as cancelled
            self._split()
            return
        self._call_tool(call_id, event.tool_input)
        tool.state = "ended"
        error = event.error
        match event.tool_result:
            case {"error": str(message)} if error is None and message:
                error = message
        content = self._edits(call_id, tool) + _result_content(event.tool_result)
        result = ToolCallResult(
            success=error is None,
            past_tense_message=tool.title,
            content=content or None,
            error=ToolCallResultError(message=error) if error is not None else None,
        )
        self._send(
            ChatToolCallCompleteAction(turn_id=self.turn_id, tool_call_id=call_id, result=result)
        )
        self._split()

    def _edits(self, call_id: str, tool: _Tool) -> list[ToolResultContent]:
        """The files a call changed: links to their content before and after, or patches."""
        content: list[ToolResultContent] = []
        for index, (path, (before, after)) in enumerate(tool.diffs.items()):
            uri = tool_file_uri(path, self._directory)

            def side(name: str, text: str, uri: str = uri, path: str = path) -> FileEditSide:
                key = f"{self.turn_id}/{call_id}/{index}/{name}"  # noqa: B023  # Called below
                ref = self._contents.add(key, path, text)
                return FileEditSide(uri=uri, content=ContentRef(uri=ref, size_hint=len(text)))

            content.append(
                ToolResultFileEditContent(
                    before=side("before", before) if before is not None else None,
                    after=side("after", after),
                    diff=_line_changes(before or "", after),
                )
            )
        content.extend(
            ToolResultTextContent(text=f"```diff\n{patch}\n```")
            for patch in tool.patches.values()
            if patch
        )
        return content
