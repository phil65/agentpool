"""Tests for ACP v2 event converter.

These tests demonstrate how the converter pattern makes testing easy -
no mocks needed, just assert on the yielded ACP v2 session updates.
"""

from aclientp.schema import v2
from pydantic import MISSING
from pydantic_ai import (
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)
import pytest

from agentpool.agents.events import (
    AnswersContentItem,
    ProgramCallsContentItem,
    StatsContentItem,
    TextContentItem,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)
from agentpool_server.acp_server.event_converter import ACPEventConverter


async def collect_updates(converter: ACPEventConverter, event):
    """Helper to collect all updates from an event."""
    return [u async for u in converter.convert(event)]


class TestACPEventConverter:
    """Test the ACP v2 event converter."""

    @pytest.mark.anyio
    async def test_text_part_start_yields_agent_message_chunk(self):
        """PartStartEvent with TextPart yields AgentMessageChunk."""
        converter = ACPEventConverter()
        event = PartStartEvent(part=TextPart(content="Hello, world!"), index=0)

        updates = await collect_updates(converter, event)

        assert len(updates) == 1
        assert isinstance(updates[0], v2.AgentMessageChunk)

    @pytest.mark.anyio
    async def test_text_delta_yields_agent_message_chunk(self):
        """PartDeltaEvent with TextPartDelta yields AgentMessageChunk."""
        converter = ACPEventConverter()
        event = PartDeltaEvent(delta=TextPartDelta(content_delta="streaming..."), index=0)

        updates = await collect_updates(converter, event)

        assert len(updates) == 1
        assert isinstance(updates[0], v2.AgentMessageChunk)

    @pytest.mark.anyio
    async def test_multiple_events_yield_multiple_updates(self):
        """Multiple text events yield multiple updates with the same message ID."""
        converter = ACPEventConverter()

        events = [
            PartStartEvent(part=TextPart(content="Hello"), index=0),
            PartDeltaEvent(delta=TextPartDelta(content_delta=", "), index=0),
            PartDeltaEvent(delta=TextPartDelta(content_delta="world!"), index=0),
        ]

        all_updates = []
        for event in events:
            all_updates.extend(await collect_updates(converter, event))

        assert len(all_updates) == 3
        assert all(isinstance(u, v2.AgentMessageChunk) for u in all_updates)
        assert len({u.message_id for u in all_updates}) == 1

    @pytest.mark.anyio
    async def test_converter_reset_clears_state(self):
        """reset() clears internal state."""
        converter = ACPEventConverter()

        event = PartStartEvent(part=TextPart(content="test"), index=0)
        await collect_updates(converter, event)

        converter.reset()

        assert len(converter._tool_states) == 0

    @pytest.mark.anyio
    async def test_converter_is_stateless_for_text(self):
        """Text conversion doesn't accumulate state."""
        converter = ACPEventConverter()

        for _ in range(5):
            event = PartStartEvent(part=TextPart(content="text"), index=0)
            await collect_updates(converter, event)

        assert len(converter._tool_states) == 0

    @pytest.mark.anyio
    async def test_cancel_pending_tools_sends_cancellation_for_active_tools(self):
        """cancel_pending_tools() sends status='cancelled' for all pending tool calls."""
        converter = ACPEventConverter()

        tool_event_1 = ToolCallStartEvent(
            tool_call_id="tool-1",
            tool_name="test_tool",
            title="test_tool",
            raw_input={"arg": "value"},
        )
        tool_event_2 = ToolCallStartEvent(
            tool_call_id="tool-2", tool_name="another_tool", title="another_tool"
        )

        await collect_updates(converter, tool_event_1)
        await collect_updates(converter, tool_event_2)

        assert len(converter._tool_states) == 2

        cancellations = [u async for u in converter.cancel_pending_tools()]

        assert len(cancellations) == 2
        assert all(isinstance(u, v2.ToolCallSessionUpdate) for u in cancellations)
        assert all(u.status == "cancelled" for u in cancellations)
        tool_ids = {u.tool_call_id for u in cancellations}
        assert tool_ids == {"tool-1", "tool-2"}
        assert len(converter._tool_states) == 0

    @pytest.mark.anyio
    async def test_cancel_pending_tools_handles_empty_state(self):
        """cancel_pending_tools() works when no tools are active."""
        converter = ACPEventConverter()

        cancellations = [u async for u in converter.cancel_pending_tools()]

        assert len(cancellations) == 0
        assert len(converter._tool_states) == 0


@pytest.mark.anyio
async def test_empty_thinking_content_sends_nothing() -> None:
    """Claude sends signature-only thinking deltas; they must not emit empty chunks."""
    converter = ACPEventConverter()
    events = [
        PartStartEvent(part=ThinkingPart(content=""), index=0),
        PartDeltaEvent(delta=ThinkingPartDelta(content_delta=""), index=0),
        PartDeltaEvent(delta=ThinkingPartDelta(signature_delta="sig"), index=0),
        PartDeltaEvent(delta=ThinkingPartDelta(content_delta="Let me think"), index=0),
    ]
    updates = [u for event in events for u in await collect_updates(converter, event)]
    thoughts = [u for u in updates if isinstance(u, v2.AgentThoughtChunk)]
    assert [t.content.text for t in thoughts if isinstance(t.content, v2.TextContent)] == [
        "Let me think"
    ]


@pytest.mark.anyio
async def test_thoughts_and_text_are_messages_of_their_own() -> None:
    """A client (and the v1 adapter) may key messages by ID alone."""
    converter = ACPEventConverter()
    events = [
        PartStartEvent(part=ThinkingPart(content="hm"), index=0),
        PartStartEvent(part=TextPart(content="hello"), index=1),
    ]
    thought, text = [u for event in events for u in await collect_updates(converter, event)]
    assert isinstance(thought, v2.AgentThoughtChunk)
    assert isinstance(text, v2.AgentMessageChunk)
    assert thought.message_id != text.message_id


@pytest.mark.anyio
async def test_progress_with_final_input_sends_it_as_raw_input() -> None:
    """Streamed tool calls start with empty args; the final args come with a progress event."""
    converter = ACPEventConverter()
    start = ToolCallStartEvent(tool_call_id="t1", tool_name="Bash", title="Terminal", raw_input={})
    final = ToolCallProgressEvent(
        tool_call_id="t1", tool_name="Bash", title="`echo hi`", tool_input={"command": "echo hi"}
    )
    await collect_updates(converter, start)
    [update] = await collect_updates(converter, final)
    assert isinstance(update, v2.ToolCallSessionUpdate)
    assert update.raw_input == {"command": "echo hi"}
    assert update.title == "`echo hi`"


@pytest.mark.anyio
async def test_result_stats_are_not_shown_in_acp() -> None:
    """ACP has no place for counts: the stats item is skipped, the tool's text is kept.

    A stats-only progress adds no content, so the final result still fills the call.
    """
    converter = ACPEventConverter()
    start = ToolCallStartEvent(tool_call_id="t1", tool_name="grep", title="grep", raw_input={})
    found = ToolCallProgressEvent(
        tool_call_id="t1",
        items=[TextContentItem(text="Found 3 matches"), StatsContentItem(matches=3)],
    )
    stats_only = ToolCallProgressEvent(tool_call_id="t2", items=[StatsContentItem(files=2)])
    await collect_updates(converter, start)
    [update] = await collect_updates(converter, found)
    assert isinstance(update, v2.ToolCallSessionUpdate)
    assert update.content == [v2.Content(content=v2.TextContent(text="Found 3 matches"))]

    updates = await collect_updates(converter, stats_only)
    assert all(u.content is MISSING for u in updates if isinstance(u, v2.ToolCallSessionUpdate))
    assert not converter._tool_states["t2"].has_content


@pytest.mark.anyio
async def test_question_answers_are_not_shown_in_acp() -> None:
    """The question tool's text gives the answers: the answers item adds no ACP content."""
    converter = ACPEventConverter()
    start = ToolCallStartEvent(tool_call_id="q1", tool_name="question", title="q", raw_input={})
    answered = ToolCallProgressEvent(
        tool_call_id="q1", items=[AnswersContentItem(answers=[["MariaDB"]])]
    )
    await collect_updates(converter, start)
    updates = await collect_updates(converter, answered)
    assert all(u.content is MISSING for u in updates if isinstance(u, v2.ToolCallSessionUpdate))
    assert not converter._tool_states["q1"].has_content


@pytest.mark.anyio
async def test_calls_of_a_program_are_shown_once_in_acp() -> None:
    """They come as text too: the calls item adds no ACP content."""
    converter = ACPEventConverter()
    start = ToolCallStartEvent(tool_call_id="x1", tool_name="execute", title="x", raw_input={})
    calls = ProgramCallsContentItem(calls=[{"tool": "read", "status": "completed"}])
    progress = ToolCallProgressEvent(
        tool_call_id="x1", items=[calls, TextContentItem(text="- read")]
    )
    await collect_updates(converter, start)
    [update] = await collect_updates(converter, progress)
    assert isinstance(update, v2.ToolCallSessionUpdate)
    assert update.content == [v2.Content(content=v2.TextContent(text="- read"))]
