"""Backend usage follows pydantic-ai's convention (phil65/agentpool#82, finding 1).

pydantic-ai counts cache reads and writes inside ``input_tokens`` and reasoning inside
``output_tokens``; each reconstructed ``ModelResponse`` carries the usage of its request,
and ``RunUsage.requests`` counts the requests. ``context_tokens`` (the ACP
``usage_update.used``) relies on all three.
"""

from itertools import count
from typing import TYPE_CHECKING, Any

from clawd_code_sdk.models import message_adapter
from clawd_code_sdk.models.usage import Usage as ClaudeUsage
from codexed.models import ThreadTokenUsageUpdatedEvent
from codexed.models.v2_protocol import (
    ThreadTokenUsage,
    ThreadTokenUsageUpdatedNotification,
    TokenUsageBreakdown,
)
from pydantic_ai import ModelResponse, RequestUsage, RunUsage
import pytest

from agentpool.agents.claude_code_agent.converters import to_run_usage as claude_run_usage
from agentpool.agents.claude_code_agent.stream_adapter import ClaudeCodeStreamedResponse
from agentpool.agents.codex_agent.stream_adapter import CodexStreamedResponse
from agentpool.agents.events import (
    StepCompletedEvent,
    StepStartedEvent,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.agents.events.reconstructor import MessageReconstructor
from agentpool.agents.opencode_v2_agent.converters import to_run_usage as opencode_run_usage
from agentpool.agents.opencode_v2_agent.events import V2EventTracker
from agentpool.messaging import ChatMessage
from agentpool.messaging.message_utils import context_tokens
from agentpool.messaging.messages import TokenCost
from agentpool_server.opencode_v2_server.events import build_event
from agentpool_server.opencode_v2_server.run_converter import usage_to_tokens
from opencode_v2_sdk.models import (
    ModelRef,
    SessionExecutionSucceeded,
    SessionExecutionSucceededData,
    SessionStepEnded,
    SessionStepEndedData,
    SessionStepStarted,
    SessionStepStartedData,
    SessionTextDelta,
    SessionTextDeltaData,
    SessionToolCalled,
    SessionToolCalledData,
    SessionToolInputStarted,
    SessionToolInputStartedData,
    SessionToolSuccess,
    SessionToolSuccessData,
    TokenUsageInfo,
    TokenUsageInfoCache,
    ToolTextContent,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


# --- OpenCode V2 -------------------------------------------------------------------

_seq = count(1)


def _ev(cls: Any, data: Any) -> Any:
    return build_event(cls, data, aggregate_id="ses_1", seq=next(_seq))


def _step_started(msg_id: str) -> Any:
    data = SessionStepStartedData(
        session_id="ses_1",
        assistant_message_id=msg_id,
        agent="build",
        model=ModelRef(id="claude-sonnet-4-5", provider_id="anthropic"),
        started=1000,
    )
    return _ev(SessionStepStarted, data)


def _step_ended(msg_id: str, *, inp: int, out: int, cache_read: int, reasoning: int = 0) -> Any:
    tokens = TokenUsageInfo(
        input=inp,
        output=out,
        reasoning=reasoning,
        cache=TokenUsageInfoCache(read=cache_read, write=0),
    )
    data = SessionStepEndedData(
        session_id="ses_1",
        assistant_message_id=msg_id,
        finish="tool-calls",
        cost=0.0,
        tokens=tokens,
    )
    return _ev(SessionStepEnded, data)


def _tool(msg_id: str, call_id: str) -> list[Any]:
    started = SessionToolInputStartedData(
        session_id="ses_1", assistant_message_id=msg_id, id=call_id, name="bash"
    )
    called = SessionToolCalledData(
        session_id="ses_1",
        assistant_message_id=msg_id,
        id=call_id,
        input={"command": "ls"},
        executed=False,
    )
    success = SessionToolSuccessData(
        session_id="ses_1",
        assistant_message_id=msg_id,
        id=call_id,
        content=[ToolTextContent(text="ok")],
        executed=True,
    )
    return [
        _ev(SessionToolInputStarted, started),
        _ev(SessionToolCalled, called),
        _ev(SessionToolSuccess, success),
    ]


def test_opencode_multi_step_turn_reports_the_last_prompt_as_context() -> None:
    """Two steps, step 2's prompt is 500 uncached + 51_000 cache read, its output 200."""
    tracker = V2EventTracker(session_id="ses_1", agent_name="oc", message_id="m1")
    reconstructor = MessageReconstructor(initial_prompts=["hi"], provider_name="opencode_v2")
    text = SessionTextDeltaData(
        session_id="ses_1", assistant_message_id="msg_2", ordinal=0, delta="done"
    )
    events = [
        _step_started("msg_1"),
        *_tool("msg_1", "call_1"),
        _step_ended("msg_1", inp=1_000, out=100, cache_read=50_000),
        _step_started("msg_2"),
        _ev(SessionTextDelta, text),
        _step_ended("msg_2", inp=500, out=200, cache_read=51_000),
        _ev(SessionExecutionSucceeded, SessionExecutionSucceededData(session_id="ses_1")),
    ]
    for event in events:
        for native in tracker.handle(event):
            reconstructor.observe(native)
    reconstructor.flush(finish_reason=tracker.finish_reason)
    msg = ChatMessage[str](
        content="done",
        role="assistant",
        usage=tracker.total_usage,
        messages=reconstructor.model_messages,
    )
    responses = [m for m in msg.messages if isinstance(m, ModelResponse)]
    assert [(r.usage.input_tokens, r.usage.output_tokens) for r in responses] == [
        (51_000, 100),
        (51_500, 200),
    ]
    assert tracker.total_usage.requests == 2
    assert tracker.total_usage.input_tokens == 102_500
    assert tracker.total_usage.cache_read_tokens == 101_000
    assert context_tokens(msg) == 51_700


def test_opencode_tokens_are_normalized() -> None:
    tokens = TokenUsageInfo(
        input=100, output=40, reasoning=15, cache=TokenUsageInfoCache(read=30, write=10)
    )
    usage = opencode_run_usage(tokens)
    assert usage.input_tokens == 140  # Uncached + cache read + cache write
    assert usage.output_tokens == 55  # Visible + reasoning
    assert usage.output_reasoning_tokens == 15
    assert (usage.cache_read_tokens, usage.cache_write_tokens) == (30, 10)
    assert usage.requests == 1


# --- serve-opencode (reverse direction) --------------------------------------------


def test_usage_to_tokens_splits_cache_and_reasoning_back_out() -> None:
    """A native agent's usage reaches OpenCode clients with cache and reasoning once."""
    usage = RunUsage(
        input_tokens=1_000,
        cache_read_tokens=800,
        cache_write_tokens=100,
        output_tokens=300,
        output_reasoning_tokens=120,
        requests=1,
    )
    tokens = usage_to_tokens(usage)
    assert (tokens.input, tokens.output, tokens.reasoning) == (100, 180, 120)
    assert (tokens.cache.read, tokens.cache.write) == (800, 100)
    back = opencode_run_usage(tokens)
    assert (back.input_tokens, back.output_tokens, back.output_reasoning_tokens) == (
        1_000,
        300,
        120,
    )
    assert (back.cache_read_tokens, back.cache_write_tokens) == (800, 100)


def test_usage_to_tokens_reads_reasoning_from_details() -> None:
    """Some pydantic-ai providers only report reasoning in ``details``."""
    usage = RequestUsage(input_tokens=50, output_tokens=30, details={"reasoning_tokens": 10})
    tokens = usage_to_tokens(usage)
    assert (tokens.input, tokens.output, tokens.reasoning) == (50, 20, 10)


# --- Claude Code -------------------------------------------------------------------


def _frame(event: dict[str, Any]) -> Any:
    data = {"type": "stream_event", "parent_tool_use_id": None, "event": event}
    return message_adapter.validate_python({"session_id": "s", "uuid": "u", **data})


async def test_claude_code_step_usage_includes_cache() -> None:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 5,
            "cache_read_input_tokens": 50_000,
            "cache_creation_input_tokens": 100,
            "output_tokens": 1,
        },
    }
    delta = {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 300},
    }

    async def source() -> AsyncIterator[Any]:
        yield _frame({"type": "message_start", "message": message})
        yield _frame(delta)
        yield _frame({"type": "message_stop"})

    response = ClaudeCodeStreamedResponse(
        provider_name="claude_code", stream=source(), agent_name="claude", session_id="local"
    )
    events = [e async for e in response._get_event_iterator()]
    (step,) = [e for e in events if isinstance(e, StepCompletedEvent)]
    assert step.usage.input_tokens == 50_105
    assert (step.usage.cache_read_tokens, step.usage.cache_write_tokens) == (50_000, 100)
    assert step.usage.output_tokens == 300
    assert response.requests == 1


def test_claude_code_run_usage_includes_cache() -> None:
    usage = ClaudeUsage(
        input_tokens=10,
        output_tokens=100,
        cache_read_input_tokens=10_000,
        cache_creation_input_tokens=1_000,
    )
    run = claude_run_usage(usage)
    assert run.input_tokens == 11_010
    assert (run.cache_read_tokens, run.cache_write_tokens) == (10_000, 1_000)


async def test_cost_of_a_cached_turn_bills_cache_once() -> None:
    """genai-prices bills cache at its own price on top of ``input - cache``."""
    usage = claude_run_usage(
        ClaudeUsage(
            input_tokens=110,
            output_tokens=100,
            cache_read_input_tokens=10_000,
            cache_creation_input_tokens=1_000,
        )
    )
    usage.requests = 1
    cost = TokenCost.from_usage(usage, "claude-sonnet-4-5", provider="anthropic")
    assert cost is not None
    # Sonnet 4.5: $3 input, $0.30 cache read, $3.75 cache write, $15 output per MTok
    expected = (110 * 3 + 10_000 * 0.3 + 1_000 * 3.75 + 100 * 15) / 1_000_000
    assert float(cost.total_cost) == pytest.approx(expected)


# --- Codex -------------------------------------------------------------------------


def _codex_usage(last_input: int, cached: int, total: int) -> ThreadTokenUsageUpdatedEvent:
    def breakdown(input_tokens: int, cached_input: int, output: int) -> TokenUsageBreakdown:
        return TokenUsageBreakdown(
            cached_input_tokens=cached_input,
            input_tokens=input_tokens,
            output_tokens=output,
            reasoning_output_tokens=4,
            total_tokens=input_tokens + output,
        )

    usage = ThreadTokenUsage(last=breakdown(last_input, cached, 10), total=breakdown(total, 0, 0))
    data = ThreadTokenUsageUpdatedNotification(thread_id="t", turn_id="u", token_usage=usage)
    return ThreadTokenUsageUpdatedEvent(params=data)


async def test_codex_counts_one_request_per_step() -> None:
    async def source() -> AsyncIterator[Any]:
        yield _codex_usage(1_000, 900, 1_010)
        yield _codex_usage(1_200, 1_000, 2_220)

    response = CodexStreamedResponse(provider_name="codex", stream=source())
    events = [e async for e in response._get_event_iterator()]
    steps = [e for e in events if isinstance(e, StepCompletedEvent)]
    assert [s.usage.input_tokens for s in steps] == [1_000, 1_200]  # Already incl. cache
    assert steps[0].usage.cache_read_tokens == 900
    assert steps[0].usage.output_reasoning_tokens == 4
    assert response.turn_usage is not None
    assert response.turn_usage.requests == 2
    assert response.turn_usage.input_tokens == 2_200
    assert [usage.input_tokens for usage in response.request_usages] == [1_000, 1_200]


# --- Reconstructor -----------------------------------------------------------------


def _tool_done(call_id: str) -> ToolCallCompleteEvent:
    return ToolCallCompleteEvent(
        tool_name="bash",
        tool_call_id=call_id,
        tool_input={},
        tool_result="ok",
        agent_name="a",
        message_id="m",
    )


def test_reconstructor_attaches_step_usage_to_its_response() -> None:
    """Pending parts take the usage when flushed; a flushed response gets it afterwards."""
    reconstructor = MessageReconstructor(initial_prompts=["hi"])
    first = RequestUsage(input_tokens=100, output_tokens=5)
    second = RequestUsage(input_tokens=130, output_tokens=7)
    # Step 1: the usage arrives before the tool result flushes the response (Claude Code)
    reconstructor.observe(StepStartedEvent(step_id="s1"))
    reconstructor.observe(ToolCallStartEvent(tool_call_id="c1", tool_name="bash", title="bash"))
    reconstructor.observe(StepCompletedEvent(step_id="s1", usage=first))
    reconstructor.observe(_tool_done("c1"))
    # Step 2: text, then the usage
    reconstructor.observe(StepStartedEvent(step_id="s2"))
    reconstructor.observe(ToolCallStartEvent(tool_call_id="c2", tool_name="bash", title="bash"))
    reconstructor.observe(_tool_done("c2"))
    reconstructor.observe(StepCompletedEvent(step_id="s2", usage=second))
    reconstructor.flush()
    responses = [m for m in reconstructor.model_messages if isinstance(m, ModelResponse)]
    assert [r.usage for r in responses] == [first, second]


def test_reconstructor_keeps_usage_of_a_step_without_parts_off_older_responses() -> None:
    reconstructor = MessageReconstructor()
    reconstructor.observe(StepStartedEvent(step_id="s1"))
    reconstructor.observe(ToolCallStartEvent(tool_call_id="c1", tool_name="bash", title="bash"))
    reconstructor.observe(_tool_done("c1"))
    reconstructor.observe(StepStartedEvent(step_id="s2"))
    reconstructor.observe(
        StepCompletedEvent(step_id="s2", usage=RequestUsage(input_tokens=9, output_tokens=1))
    )
    reconstructor.flush()
    (response,) = [m for m in reconstructor.model_messages if isinstance(m, ModelResponse)]
    assert response.usage == RequestUsage()  # Step 1 never reported usage


async def test_claude_storage_round_trip_keeps_cache_inside_input(tmp_path: Path) -> None:
    """Claude Code's JSONL holds Anthropic's counts; loaded responses use pydantic-ai's."""
    from agentpool_config.storage import ClaudeStorageConfig
    from agentpool_storage.claude_provider import ClaudeStorageProvider
    from agentpool_storage.claude_provider.transcript import message_entries

    usage = RunUsage(
        input_tokens=11_010, output_tokens=100, cache_read_tokens=10_000, cache_write_tokens=1_000
    )
    message = ChatMessage[str](
        content="hi", role="assistant", usage=usage, model_name="m", session_id="s"
    )
    [entry] = message_entries(message, "s", "/work")
    assert entry.message.usage is not None
    assert entry.message.usage.input_tokens == 10
    provider = ClaudeStorageProvider(ClaudeStorageConfig(path=str(tmp_path)))
    await provider.log_message(message=message)
    [loaded] = await provider.get_session_messages("s")
    (response,) = loaded.messages
    assert isinstance(response, ModelResponse)
    assert response.usage.input_tokens == 11_010
    assert response.usage.cache_read_tokens == 10_000
    assert loaded.usage.input_tokens == 11_010
