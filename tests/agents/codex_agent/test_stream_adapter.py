"""Tests for the Codex stream adapter."""

from typing import TYPE_CHECKING, Any

from codexed.exceptions import TurnFailedError
from codexed.models import (
    ItemAgentMessageDeltaNotification,
    ItemCompletedEvent,
    ItemReasoningTextDeltaNotification,
    ItemStartedEvent,
    ThreadItemContextCompaction,
    ThreadTokenUsageUpdatedEvent,
)
from codexed.models.event_data import ItemCompletedData, ItemStartedData
from codexed.models.events import codex_event_adapter
from codexed.models.v2_protocol import (
    AgentMessageDeltaNotification,
    ReasoningTextDeltaNotification,
    ThreadTokenUsage,
    ThreadTokenUsageUpdatedNotification,
    TokenUsageBreakdown,
)
from pydantic_ai import PartDeltaEvent, PartEndEvent, PartStartEvent, TextPart, ThinkingPart

from agentpool.agents.codex_agent.stream_adapter import CodexStreamedResponse
from agentpool.agents.events import (
    CompactionEvent,
    DiffContentItem,
    NoticeEvent,
    PatchContentItem,
    StepCompletedEvent,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


async def _stream(*events: Any) -> list[Any]:
    async def source() -> AsyncIterator[Any]:
        for event in events:
            yield event

    response = CodexStreamedResponse(provider_name="codex", stream=source())
    return [event async for event in response._get_event_iterator()]


async def test_context_compaction_item_lifecycle() -> None:
    item = ThreadItemContextCompaction(id="c1")
    started = ItemStartedData(thread_id="t", turn_id="u", item=item, started_at_ms=1)
    completed = ItemCompletedData(thread_id="t", turn_id="u", item=item, completed_at_ms=2)
    events = await _stream(
        ItemStartedEvent(params=started),
        ItemCompletedEvent(params=completed),
    )
    assert events == [
        CompactionEvent(session_id="t", phase="starting"),
        CompactionEvent(session_id="t", phase="completed"),
    ]


def _text(delta: str) -> ItemAgentMessageDeltaNotification:
    data = AgentMessageDeltaNotification(delta=delta, item_id="m1", thread_id="t", turn_id="u")
    return ItemAgentMessageDeltaNotification(params=data)


def _thinking(delta: str) -> ItemReasoningTextDeltaNotification:
    data = ReasoningTextDeltaNotification(
        content_index=0, delta=delta, item_id="r1", thread_id="t", turn_id="u"
    )
    return ItemReasoningTextDeltaNotification(params=data)


async def test_text_and_thinking_parts_have_start_and_end() -> None:
    """Deltas are framed by PartStart/PartEnd events, as AG-UI needs (#28)."""
    events = await _stream(_thinking("hmm"), _text("P"), _text("ONG"))
    kinds = [(type(e).__name__, e.index) for e in events]
    assert kinds == [
        ("PartStartEvent", 0),
        ("PartDeltaEvent", 0),
        ("PartEndEvent", 0),
        ("PartStartEvent", 1),
        ("PartDeltaEvent", 1),
        ("PartDeltaEvent", 1),
        ("PartEndEvent", 1),
    ]
    assert isinstance(events[0], PartStartEvent)
    assert isinstance(events[0].part, ThinkingPart)
    assert isinstance(events[2], PartEndEvent)
    assert isinstance(events[2].part, ThinkingPart)
    assert isinstance(events[3], PartStartEvent)
    assert isinstance(events[3].part, TextPart)
    text = [e.delta.content_delta for e in events if isinstance(e, PartDeltaEvent) and e.index == 1]
    assert text == ["P", "ONG"]
    assert isinstance(events[-1], PartEndEvent)
    assert isinstance(events[-1].part, TextPart)


def _usage(last_input: int, last_output: int, total: int) -> ThreadTokenUsageUpdatedEvent:
    def breakdown(input_tokens: int, output_tokens: int) -> TokenUsageBreakdown:
        return TokenUsageBreakdown(
            cached_input_tokens=0,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_output_tokens=0,
            total_tokens=input_tokens + output_tokens,
        )

    usage = ThreadTokenUsage(last=breakdown(last_input, last_output), total=breakdown(total, 0))
    data = ThreadTokenUsageUpdatedNotification(thread_id="t", turn_id="u", token_usage=usage)
    return ThreadTokenUsageUpdatedEvent(params=data)


async def test_each_model_request_is_a_completed_step() -> None:
    """Codex reports each request's usage (``last``); a repeated update is no new step."""
    events = await _stream(_usage(100, 10, 110), _usage(100, 10, 110), _usage(150, 20, 280))
    steps = [e for e in events if isinstance(e, StepCompletedEvent)]
    assert [(s.usage.input_tokens, s.usage.output_tokens) for s in steps] == [
        (100, 10),
        (150, 20),
    ]
    assert len({s.step_id for s in steps}) == 2


def _event(method: str, **params: Any) -> Any:
    raw = {"method": method, "params": {"threadId": "t", "turnId": "u", **params}}
    return codex_event_adapter.validate_python(raw)


def _summary(delta: str, index: int, item: str = "r1") -> Any:
    return _event("item/reasoning/summaryTextDelta", itemId=item, delta=delta, summaryIndex=index)


def _raw_reasoning(delta: str, item: str = "r1") -> Any:
    return _event("item/reasoning/textDelta", itemId=item, delta=delta, contentIndex=0)


def _content(events: list[Any]) -> str:
    return "".join(e.delta.content_delta for e in events if isinstance(e, PartDeltaEvent))


async def test_reasoning_summaries_are_thinking() -> None:
    """OpenAI's models share their reasoning only as a summary, in sections."""
    events = await _stream(_summary("**Plan", 0), _summary("ning**", 0), _summary("**Doing**", 1))
    assert isinstance(events[0], PartStartEvent)
    assert isinstance(events[0].part, ThinkingPart)
    assert isinstance(events[-1], PartEndEvent)
    assert _content(events) == "**Planning**\n\n**Doing**"


async def test_raw_reasoning_with_a_summary_is_shown_once() -> None:
    events = await _stream(
        _raw_reasoning("long "),
        _summary("short", 0),
        _raw_reasoning("story"),
        _summary("!", 0, "r2"),
    )
    assert _content(events) == "long story!"


def _file_change(method: str, path: str, status: str) -> Any:
    diff = "@@ -1 +1 @@\n-old\n+new\n"
    change = {"path": path, "kind": {"type": "update", "move_path": None}, "diff": diff}
    item = {"type": "fileChange", "id": "f", "changes": [change], "status": status}
    time = {"startedAtMs": 1} if method == "item/started" else {"completedAtMs": 2}
    return _event(method, item=item, **time)


async def test_a_file_change_shows_the_patch_then_the_files(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes(b"new\n")  # Not write_text: on Windows its line ends differ from the diff's
    start, progress, complete = await _stream(
        _file_change("item/started", str(path), "inProgress"),
        _file_change("item/completed", str(path), "completed"),
    )
    assert isinstance(start, ToolCallStartEvent)
    assert start.kind == "edit"
    assert start.content == [PatchContentItem(path=str(path), patch="@@ -1 +1 @@\n-old\n+new\n")]
    assert [location.path for location in start.locations] == [str(path)]
    assert isinstance(progress, ToolCallProgressEvent)  # Recorded as the turn's file change
    assert progress.items == [DiffContentItem(path=str(path), old_text="old\n", new_text="new\n")]
    assert isinstance(complete, ToolCallCompleteEvent)
    assert complete.error is None


async def test_a_declined_file_change_changed_nothing() -> None:
    events = await _stream(_file_change("item/completed", "/a.txt", "declined"))
    assert [type(e) for e in events] == [ToolCallCompleteEvent]
    assert events[0].error == "File change was declined"


async def test_a_failed_turn_is_the_responses_error() -> None:
    """Codexed raises after the error that ended the turn: that one tells more."""
    error = {"message": "You've hit your usage limit.", "codexErrorInfo": "usageLimitExceeded"}

    async def source() -> AsyncIterator[Any]:
        yield _text("Let me")
        yield _event("error", error=error, willRetry=False)
        raise TurnFailedError("You've hit your usage limit.", turn_id="u")

    response = CodexStreamedResponse(provider_name="codex", stream=source())
    events = [event async for event in response._get_event_iterator()]
    assert isinstance(events[-1], PartEndEvent)
    assert response._turn_status == "failed"
    assert response.turn_error is not None
    assert response.turn_error.codex_error_info == "usageLimitExceeded"


async def test_warnings_are_notices() -> None:
    run = {
        "id": "h",
        "displayOrder": 0,
        "entries": [{"kind": "error", "text": "not allowed"}],
        "eventName": "preToolUse",
        "executionMode": "sync",
        "handlerType": "command",
        "scope": "turn",
        "source": "user",
        "sourcePath": "/hooks.json",
        "startedAt": 1,
        "status": "blocked",
    }
    events = await _stream(
        _event("error", error={"message": "Reconnecting... 1/5"}, willRetry=True),
        _event("model/rerouted", fromModel="a", toModel="b", reason="highRiskCyberActivity"),
        _event("hook/completed", run=run),
        _event("hook/completed", run=run | {"status": "completed"}),
    )
    assert events == [
        NoticeEvent(title="Reconnecting... 1/5", severity="warning"),
        NoticeEvent(
            title="Switched from a to b", severity="warning", description="highRiskCyberActivity"
        ),
        NoticeEvent(title="Hook preToolUse blocked", severity="warning", description="not allowed"),
    ]


async def test_a_web_search_is_titled_once_its_query_is_known() -> None:
    item = {"type": "webSearch", "id": "w", "query": ""}
    start, progress, complete = await _stream(
        _event("item/started", item=item, startedAtMs=1),
        _event("item/completed", item=item | {"query": "codex"}, completedAtMs=2),
    )
    assert (start.title, progress.title) == ("Search the web", "Search: codex")
    assert complete.tool_input == {"query": "codex"}


async def test_the_answer_is_the_last_message() -> None:
    """Structured output is parsed from it: commentary comes first, as messages of its own.

    Messages that come whole are shown too: a review's answer isn't streamed.
    """

    async def source() -> AsyncIterator[Any]:
        for text in ("Let me look.", '{"a": 1}'):
            item = {"type": "agentMessage", "id": text, "text": text}
            yield _event("item/started", item=item, startedAtMs=1)
            yield _event("item/completed", item=item, completedAtMs=1)

    response = CodexStreamedResponse(provider_name="codex", stream=source())
    events = [event async for event in response._get_event_iterator()]
    assert _content(events) == 'Let me look.\n\n{"a": 1}'  # A paragraph each
    assert response.final_response == '{"a": 1}'


async def test_a_review_can_be_interrupted_before_it_is_named() -> None:
    """Its stream has no ``turn/started``: the first item names the turn."""
    interrupted: list[str] = []

    async def interrupt(turn_id: str) -> None:
        interrupted.append(turn_id)

    async def source() -> AsyncIterator[Any]:
        await response.request_interrupt()
        item = {"type": "enteredReviewMode", "id": "r", "review": "current changes"}
        yield _event("item/started", item=item, startedAtMs=1)

    response = CodexStreamedResponse(provider_name="codex", stream=source(), interrupt=interrupt)
    assert [event async for event in response._get_event_iterator()] == []
    assert interrupted == ["u"]
