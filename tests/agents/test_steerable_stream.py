"""Native steering of a running turn (``steer()``, ``SteerHandle``, ``SteerInsertedEvent``)."""

import asyncio
from contextvars import copy_context
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from codexed.exceptions import InvalidRequestError
from codexed.models import (
    ItemStartedData,
    ItemStartedEvent,
    TextUserInput,
    ThreadItemUserMessage,
)
from pydantic_ai import ModelRequest, PartStartEvent, TextPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from agentpool.agents import Agent, AntigravityAgent, CodexAgent, OpenCodeV2Agent
from agentpool.agents.codex_agent.stream_adapter import CodexStreamedResponse
from agentpool.agents.events import (
    SteerInsertedEvent,
    StepStartedEvent,
    ToolCallCompleteEvent,
)
from agentpool.agents.opencode_v2_agent.events import V2EventTracker
from agentpool.agents.opencode_v2_agent.session_state import V2Turn
from agentpool.tools.decisions import Deny
from agentpool.ui.mock_provider import MockInputProvider
from opencode_v2_sdk.models import (
    SessionInboxCancelled,
    SessionInboxCancelledData,
    SessionInboxCancelledDurable,
    SessionInboxDelivered,
    SessionInboxDeliveredData,
    SessionInboxDeliveredDurable,
    SessionInboxUser,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage

TIMEOUT = 5.0


def _empty_stream() -> AsyncIterator[Any]:
    async def _gen() -> AsyncIterator[Any]:
        return
        yield

    return _gen()


# --- Native agent ----------------------------------------------------------------


async def test_native_multiple_steers_drained_together_in_order_before_step() -> None:
    """Multiple steers during a tool call drain together in order before the next model step."""
    tool_started = asyncio.Event()
    release = asyncio.Event()
    requests: list[list[ModelMessage]] = []

    async def work() -> str:
        """Slow tool."""
        tool_started.set()
        await release.wait()
        return "done"

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        requests.append(list(messages))
        if len(requests) == 1:
            yield {0: DeltaToolCall(name="work", json_args="{}", tool_call_id="c1")}
        else:
            yield "handled both"

    agent = Agent(name="native", model=FunctionModel(stream_function=model), tools=[work])
    events: list[Any] = []

    async def run() -> None:
        events.extend([ev async for ev in agent.run_stream("start")])

    task = asyncio.create_task(run())
    await asyncio.wait_for(tool_started.wait(), TIMEOUT)

    h1 = await agent.steer("first steer", fallback_to_queue=False)
    h2 = await agent.steer("second steer", fallback_to_queue=False)
    assert not h1.done
    assert not h2.done

    release.set()
    await asyncio.wait_for(task, TIMEOUT)

    assert await h1.wait() == "inserted"
    assert await h2.wait() == "inserted"
    assert await h1.withdraw() is False  # Too late after insertion

    steer_events = [e for e in events if isinstance(e, SteerInsertedEvent)]
    assert [(e.steer_id, e.text) for e in steer_events] == [
        (h1.steer_id, "first steer"),
        (h2.steer_id, "second steer"),
    ]
    # Ordering: tool completes -> steer_inserted events -> second StepStartedEvent -> reply text
    tool_done_idx = next(i for i, e in enumerate(events) if isinstance(e, ToolCallCompleteEvent))
    first_steer_idx = next(i for i, e in enumerate(events) if isinstance(e, SteerInsertedEvent))
    second_steer_idx = next(
        i
        for i, e in enumerate(events)
        if isinstance(e, SteerInsertedEvent) and e.text == "second steer"
    )
    step_starts = [i for i, e in enumerate(events) if isinstance(e, StepStartedEvent)]
    reply_idx = next(
        i
        for i, e in enumerate(events)
        if isinstance(e, PartStartEvent) and isinstance(e.part, TextPart)
    )
    assert tool_done_idx < first_steer_idx < second_steer_idx < step_starts[1] < reply_idx

    # Both steers reached the second ModelRequest in order alongside the ToolReturnPart
    assert len(requests) == 2
    second_req = requests[1][-1]
    assert isinstance(second_req, ModelRequest)
    assert any(isinstance(p, ToolReturnPart) for p in second_req.parts)
    user_parts = [str(p.content) for p in second_req.parts if p.part_kind == "user-prompt"]
    assert len(user_parts) == 2
    assert "first steer" in user_parts[0]
    assert "second steer" in user_parts[1]


async def test_native_steer_after_parallel_tools_and_denied_tool() -> None:
    """Steers drain at ModelRequestNode even when a tool call is denied by the user."""
    denied_seen = asyncio.Event()
    requests: list[list[ModelMessage]] = []

    async def dangerous() -> str:
        """Tool requiring confirmation."""
        return "should not run"

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        requests.append(list(messages))
        if len(requests) == 1:
            yield {0: DeltaToolCall(name="dangerous", json_args="{}", tool_call_id="c1")}
        else:
            yield "ok, skipped"

    class _SteerOnConfirm(MockInputProvider):
        async def get_tool_confirmation(self, *args: Any, **kwargs: Any) -> Any:
            denied_seen.set()
            return "skip"

    provider = _SteerOnConfirm()
    agent = Agent(
        name="native-deny",
        model=FunctionModel(stream_function=model),
        tools=[dangerous],
        tool_confirmation_mode="always",
        input_provider=provider,
    )
    events: list[Any] = []
    handle_box: list[Any] = []

    async def run() -> None:
        events.extend([ev async for ev in agent.run_stream("go", input_provider=provider)])

    # Hold confirmation open briefly so steer arrives before the model's next step
    gate = asyncio.Event()

    async def gated_confirm(*args: Any, **kwargs: Any) -> Any:
        denied_seen.set()
        await gate.wait()
        return Deny()

    provider.get_tool_confirmation = gated_confirm  # type: ignore[method-assign]

    task = asyncio.create_task(run())
    await asyncio.wait_for(denied_seen.wait(), TIMEOUT)
    handle = await agent.steer("use the safe approach instead", fallback_to_queue=False)
    handle_box.append(handle)
    gate.set()
    await asyncio.wait_for(task, TIMEOUT)

    assert handle.outcome == "inserted"
    assert any(
        isinstance(e, SteerInsertedEvent) and e.text == "use the safe approach instead"
        for e in events
    )
    assert len(requests) == 2


async def test_native_steer_not_inserted_when_turn_ends_first_and_withdrawal() -> None:
    """With fallback_to_queue=False, unconsumed steers resolve to not_inserted."""
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        yield "done"

    agent = Agent(name="native-end", model=FunctionModel(stream_function=model))

    async def run() -> None:
        async for _ in agent.run_stream("first"):
            pass

    task = asyncio.create_task(run())
    await asyncio.wait_for(started.wait(), TIMEOUT)
    h_stay = await agent.steer("late steer", fallback_to_queue=False)
    h_drop = await agent.steer("withdraw me", fallback_to_queue=False)
    assert await h_drop.withdraw() is True
    assert h_drop.outcome == "withdrawn"

    release.set()
    await asyncio.wait_for(task, TIMEOUT)

    assert await h_stay.wait() == "not_inserted"
    assert calls == 1  # No hidden second turn inside run_stream


# --- Codex agent -----------------------------------------------------------------


async def test_codex_agent_native_steer() -> None:
    """CodexAgent.steer() delegates to turn_steer, tracks insertion, and handles rejection."""

    class _FakeSession:
        def __init__(self) -> None:
            self.steered: list[tuple[str, str]] = []
            self.interrupted: list[str] = []
            self.fail_next = False

        async def turn_steer(self, user_input: str, *, expected_turn_id: str) -> None:
            if self.fail_next:
                self.fail_next = False
                raise InvalidRequestError(-32600, "no active turn to steer")
            self.steered.append((user_input, expected_turn_id))

        async def turn_interrupt(self, turn_id: str) -> None:
            self.interrupted.append(turn_id)

    adapter = CodexStreamedResponse(provider_name="codex", stream=_empty_stream())
    adapter._current_turn_id = "turn_42"

    agent = CodexAgent(name="codex-steer", enable_logging=False)
    fake_session = _FakeSession()
    adapter.interrupt = fake_session.turn_interrupt
    agent._client = object()  # type: ignore[assignment]
    agent._sdk_session_id = "thread_1"
    agent._sessions["thread_1"] = fake_session  # type: ignore[assignment]
    agent._adapters["thread_1"] = adapter

    handle = await agent.steer("use pytest", fallback_to_queue=False)
    assert fake_session.steered == [("use pytest", "turn_42")]
    assert not handle.done
    assert await handle.withdraw() is False  # Codex has no turn/unsteer RPC
    assert not agent.has_queued_prompts()

    # Rejection from Codex (e.g. turn just ended) resolves to not_inserted without raising
    fake_session.fail_next = True
    rejected = await agent.steer("too late", fallback_to_queue=False)
    assert rejected.outcome == "not_inserted"

    # Interrupt + steer queues the message
    await agent.steer("stop and switch", interrupt=True)
    assert fake_session.interrupted == ["turn_42"]
    assert agent.has_queued_prompts()

    # Turn ending without observing ThreadItemUserMessage resolves pending handles
    adapter.finish_steers()
    assert handle.outcome == "not_inserted"


async def test_codex_stream_adapter_emits_steer_inserted_on_user_message_item() -> None:
    """Initial prompt UserMessage is skipped; subsequent ones emit SteerInsertedEvent."""
    initial = ItemStartedEvent(
        params=ItemStartedData(
            thread_id="t1",
            turn_id="turn_1",
            started_at_ms=1,
            item=ThreadItemUserMessage(id="u0", content=[TextUserInput(text="initial")]),
        )
    )
    steered_item = ItemStartedEvent(
        params=ItemStartedData(
            thread_id="t1",
            turn_id="turn_1",
            started_at_ms=2,
            item=ThreadItemUserMessage(id="u1", content=[TextUserInput(text="pivot now")]),
        )
    )

    async def events_gen() -> AsyncIterator[Any]:
        yield initial
        yield steered_item

    adapter = CodexStreamedResponse(provider_name="codex", stream=events_gen())
    handle = adapter.register_steer("pivot now")
    emitted = [e async for e in adapter._get_event_iterator()]

    assert handle.outcome == "inserted"
    assert emitted == [SteerInsertedEvent(steer_id=handle.steer_id, text="pivot now")]


# --- OpenCode V2 agent -----------------------------------------------------------


async def test_opencode_v2_steer_delivery_withdrawal_and_interrupt() -> None:
    """OpenCode V2 tracks SessionInboxDelivered, withdraws, and cancels on interrupt."""
    client = AsyncMock()
    delivered_id = "msg_1"
    withdrawn_id = "msg_2"
    interrupted_id = "msg_3"
    inbox_ids = iter([delivered_id, withdrawn_id, interrupted_id])

    async def fake_send_prompt(sid: str, body: Any) -> SessionInboxUser:
        return SessionInboxUser.model_validate({
            "id": next(inbox_ids),
            "sessionID": sid,
            "time": {"created": 1},
            "payload": {"text": body.text},
            "delivery": body.delivery,
        })

    client.send_prompt = AsyncMock(side_effect=fake_send_prompt)
    client.cancel_inbox = AsyncMock()
    client.interrupt_session = AsyncMock(return_value=True)

    agent = OpenCodeV2Agent(name="oc", client=client, enable_logging=False)
    tracker = V2EventTracker(session_id="ses_1", agent_name="oc", message_id="m1")
    agent._turns["ses_1"] = V2Turn("ses_1", tracker, None, copy_context())
    agent._own_sdk_session_id = "ses_1"

    h1 = await agent.steer("first", fallback_to_queue=False)
    h2 = await agent.steer("second", fallback_to_queue=False)
    h3 = await agent.steer("third", fallback_to_queue=False)

    # Withdraw h2 before delivery
    assert await h2.withdraw() is True
    assert h2.outcome == "withdrawn"
    client.cancel_inbox.assert_awaited_once_with("ses_1", withdrawn_id)

    # Deliver h1 via SSE SessionInboxDelivered
    delivered_ev = SessionInboxDelivered(
        id="evt_1",
        created=1,
        durable=SessionInboxDeliveredDurable(seq=1, aggregate_id="ses_1"),
        data=SessionInboxDeliveredData(session_id="ses_1", inbox_id=delivered_id),
    )
    out = list(tracker.handle(delivered_ev))
    assert h1.outcome == "inserted"
    assert await h1.withdraw() is False
    assert out == [SteerInsertedEvent(steer_id=delivered_id, text="first")]

    # Interrupt cancels remaining undelivered steer h3 in OpenCode's inbox
    client.cancel_inbox.reset_mock()
    await agent._interrupt()
    client.cancel_inbox.assert_awaited_once_with("ses_1", interrupted_id)
    client.interrupt_session.assert_awaited_once_with("ses_1")

    # Cancelled event or finish_steers resolves h3 to not_inserted
    cancelled_ev = SessionInboxCancelled(
        id="evt_2",
        created=2,
        durable=SessionInboxCancelledDurable(seq=2, aggregate_id="ses_1"),
        data=SessionInboxCancelledData(session_id="ses_1", inbox_id=interrupted_id),
    )
    assert list(tracker.handle(cancelled_ev)) == []
    assert h3.outcome == "not_inserted"


# --- Non-native-steer backends ---------------------------------------------------


async def test_non_native_steer_backend_returns_not_inserted_when_no_fallback() -> None:
    agent = AntigravityAgent(name="ag", enable_logging=False)
    handle = await agent.steer("steer me", fallback_to_queue=False)
    assert handle.outcome == "not_inserted"
    assert not agent.has_pending_injections()
