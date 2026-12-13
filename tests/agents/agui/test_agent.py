"""The AG-UI agent: runs, rounds of tool calls, interrupts, and what comes back with them."""

from datetime import UTC, datetime, timedelta
import json
from typing import TYPE_CHECKING, Any

import httpx2
import pytest

from agentpool import AgentPool
from agentpool.agents.agui_agent import AGUIAgent
from agentpool.agents.context import AgentContext  # noqa: TC001 (tools' hints are read)
from agentpool.agents.events import (
    CustomEvent,
    PlanUpdateEvent,
    RunErrorEvent,
    RunStartedEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    ToolCallCompleteEvent,
    ToolCallStartEvent,
)
from agentpool.sessions import Session
from agentpool.tools import FunctionTool
from agentpool.tools.decisions import Approve, Deny
from agentpool.turns import TurnCancelled
from agentpool.ui.mock_provider import MockInputProvider
from tests.agents.agui.producer import FINISH, START, Producer, call, result, run, text


if TYPE_CHECKING:
    from agentpool.messaging import ChatMessage
    from agentpool.tools.decisions import ToolDecision


pytestmark = pytest.mark.timeout(30)


def lookup(city: str) -> str:
    """Look up the weather."""
    return f"sunny in {city}"


def _agent(producer: Producer, *tools: Any, **options: Any) -> AGUIAgent:
    agent = AGUIAgent(endpoint="http://agui.test/run", name="remote", tools=tools, **options)
    producer.connect(agent)
    return agent


async def _turn(agent: AGUIAgent, prompt: str = "hi") -> tuple[list[Any], ChatMessage[str]]:
    events = [event async for event in agent.run_stream(prompt)]
    assert isinstance(events[-1], StreamCompleteEvent)
    return events, events[-1].message


def _of[T](events: list[Any], kind: type[T]) -> list[T]:
    return [event for event in events if isinstance(event, kind)]


# --- sessions and history -----------------------------------------------------------------


async def test_turn_of_an_explicit_session_on_a_fresh_agent() -> None:
    producer = Producer(run(*text("m1", "hi")))
    session = Session.create("remote")
    message = await _agent(producer).run("hello", session=session)
    assert message.content == "hi"
    assert message.session_id == session.session_id
    assert producer.requests[0]["threadId"] == session.session_id
    assert producer.requests[0]["protocolVersion"] == "1.0"


async def test_the_agents_messages_come_back_as_it_sent_them() -> None:
    thought = [
        {"type": "REASONING_MESSAGE_START", "messageId": "th", "role": "reasoning"},
        {"type": "REASONING_MESSAGE_CONTENT", "messageId": "th", "delta": "hmm"},
        {"type": "REASONING_MESSAGE_END", "messageId": "th"},
        {
            "type": "REASONING_ENCRYPTED_VALUE",
            "subtype": "message",
            "entityId": "th",
            "encryptedValue": "SIG",
        },
    ]
    first = run(*thought, *text("m1", "hello", metadata={"k": 1}))
    producer = Producer(first, run(*text("m2", "again")), run())
    agent = _agent(producer)
    _, message = await _turn(agent, "one")
    assert message.content == "hello"  # Reasoning is no part of the reply
    await _turn(agent, "two")
    await _turn(agent, "three")
    sent = producer.requests[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "reasoning", "assistant", "user"]
    assert sent[1] == {
        "id": "th",
        "role": "reasoning",
        "content": "hmm",
        "encryptedValue": "SIG",
    }
    assert sent[2]["id"] == "m1"
    assert sent[2]["metadata"] == {"k": 1}
    # The same messages have the same ids in every request (agents tell them apart by id)
    again = producer.requests[2]["messages"]
    assert [m["id"] for m in again[: len(sent)]] == [m["id"] for m in sent]
    assert len({request["runId"] for request in producer.requests}) == 3


async def test_state_is_kept_between_runs() -> None:
    state = [
        {"type": "STATE_SNAPSHOT", "snapshot": {"n": 1}},
        {"type": "STATE_DELTA", "delta": [{"op": "replace", "path": "/n", "value": 2}]},
    ]
    producer = Producer(run(*state), run())
    agent = _agent(producer)
    events, _ = await _turn(agent)
    await _turn(agent)
    assert [request["state"] for request in producer.requests] == [{}, {"n": 2}]
    changes = {event.event_type: event.event_data for event in _of(events, CustomEvent)}
    assert changes["state_delta"] == [{"op": "replace", "path": "/n", "value": 2}]


async def test_a_snapshot_replaces_the_conversation() -> None:
    restated = [
        {"id": "s0", "role": "user", "content": "summary of it all"},
        {"id": "m1", "role": "assistant", "content": "final"},
    ]
    snapshot = {"type": "MESSAGES_SNAPSHOT", "messages": restated}
    producer = Producer(run(*text("m0", "old")), run(*text("m1", "draft"), snapshot), run())
    agent = _agent(producer)
    await _turn(agent, "one")
    _, message = await _turn(agent, "two")
    assert message.content == "final"
    await _turn(agent, "three")
    assert [m["content"] for m in producer.requests[2]["messages"]] == [
        "final",  # Known messages keep their place
        "summary of it all",
        "three",
    ]


async def test_text_that_only_a_snapshot_has_is_shown() -> None:
    restated = [{"id": "m1", "role": "assistant", "content": "only here"}]
    producer = Producer(run({"type": "MESSAGES_SNAPSHOT", "messages": restated}))
    _, message = await _turn(_agent(producer))
    assert message.content == "only here"


async def test_forks_continue_from_where_they_branched() -> None:
    producer = Producer(run(*text("m1", "one")), run(*text("m2", "two")), run(*text("m3", "x")))
    async with AgentPool() as pool:
        agent = _agent(producer)
        await pool.add_agent(agent)
        producer.connect(agent)
        session = pool.sessions.create("remote")
        first = await agent.run("a", session=session)
        await agent.run("b", session=session)
        fork = await agent.fork_session(at_message_id=first.message_id, session=session)
        await agent.run("c", session=fork)
    branched = producer.requests[2]
    assert branched["threadId"] == fork.session_id
    assert [m["content"] for m in branched["messages"]] == ["a", "one", "c"]


# --- how runs end -------------------------------------------------------------------------


DELETE = call("x", "delete_all")

BAD_ENDINGS: dict[str, list[dict[str, Any]]] = {
    "error": [START, *DELETE, {"type": "RUN_ERROR", "message": "boom", "code": "E1"}],
    "late error": [*run(*DELETE), {"type": "RUN_ERROR", "message": "boom"}],
    "cancelled": run(*DELETE, outcome={"type": "cancelled"}),
    "truncated": [START, *DELETE],
    "malformed": [START, *DELETE, {"type": "TEXT_MESSAGE_START", "messageId": 5}, FINISH],
    "out of order": [START, *DELETE, *text("m", "x")[1:], FINISH],
}


@pytest.mark.parametrize("ending", BAD_ENDINGS)
async def test_nothing_is_run_for_a_run_that_did_not_finish(ending: str) -> None:
    ran: list[bool] = []

    def delete_all() -> str:
        """Delete everything."""
        ran.append(True)
        return "deleted"

    producer = Producer(BAD_ENDINGS[ending], run())
    agent = _agent(producer, delete_all)
    events, message = await _turn(agent)
    assert not ran
    assert len(producer.requests) == 1
    if ending == "cancelled":
        assert isinstance(events[-1].turn.outcome, TurnCancelled)
        assert not _of(events, RunErrorEvent)
    else:
        assert len(_of(events, RunErrorEvent)) == 1
        assert message.finish_reason == "error"
    await _turn(agent)  # The conversation goes on, with the call closed out
    [answer] = [m for m in producer.requests[1]["messages"] if m["role"] == "tool"]
    assert answer["toolCallId"] == "x"
    assert answer["error"]


async def test_what_came_before_a_failure_stays() -> None:
    failed = [START, *text("m1", "partial"), {"type": "RUN_ERROR", "message": "quota"}]
    events, message = await _turn(_agent(Producer(failed)))
    assert message.content == "partial"
    [error] = _of(events, RunErrorEvent)
    assert error.message == "quota"


async def test_a_refused_request_says_why() -> None:
    def refuse(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"error": "bad token"})

    with pytest.raises(httpx2.HTTPStatusError, match="bad token"):
        await _agent(Producer(refuse)).run("hi")


async def test_reported_usage_is_used() -> None:
    usage = [
        {"provider": "openai", "model": "gpt-x", "inputTokens": 1000, "outputTokens": 50},
        {"model": "other", "inputTokens": 10, "outputTokens": 5, "cachedInputTokens": 4},
    ]
    _, message = await _turn(_agent(Producer(run(*text("m1", "hi"), usage=usage))))
    assert message.usage is not None
    assert (message.usage.input_tokens, message.usage.output_tokens) == (1010, 55)
    assert message.usage.cache_read_tokens == 4


# --- what the stream shows ----------------------------------------------------------------


async def test_only_the_agents_own_words_are_its_reply() -> None:
    echo = text("u", "what the user said", role="user")
    sub = {"subagentRunId": "s1"}
    subagent = [
        {"type": "SUBAGENT_STARTED", **sub, "name": "helper", "parentToolCallId": "tc"},
        *text("sm", "working on it", **sub),
        {"type": "SUBAGENT_FINISHED", **sub},
    ]
    events, message = await _turn(_agent(Producer(run(*echo, *subagent, *text("m1", "done")))))
    assert message.content == "done"
    nested = _of(events, SubAgentEvent)
    assert {event.source_name for event in nested} == {"helper"}
    assert {event.parent_tool_call_id for event in nested} == {"tc"}
    assert isinstance(nested[0].event, RunStartedEvent)
    assert isinstance(last := nested[-1].event, StreamCompleteEvent)
    assert last.message.content == "working on it"


async def test_messages_in_a_row_are_paragraphs() -> None:
    _, message = await _turn(_agent(Producer(run(*text("a", "one"), *text("b", "two")))))
    assert message.content == "one\n\ntwo"


async def test_one_run_started_event_per_turn() -> None:
    producer = Producer(run(*call("c", "lookup", '{"city": "Rome"}')), run(*text("m", "ok")))
    events, _ = await _turn(_agent(producer, lookup))
    assert len(_of(events, RunStartedEvent)) == 1


async def test_tool_calls_start_with_their_arguments() -> None:
    chunks = [
        {"type": "TOOL_CALL_CHUNK", "toolCallId": "c", "toolCallName": "search", "delta": '{"q"'},
        {"type": "TOOL_CALL_CHUNK", "delta": ': "x"}'},
    ]
    parts = [{"type": "text", "text": "3 hits"}]
    events, _ = await _turn(_agent(Producer(run(*chunks, result("c", parts)))))
    [start] = _of(events, ToolCallStartEvent)
    assert (start.tool_name, start.raw_input) == ("search", {"q": "x"})
    [complete] = _of(events, ToolCallCompleteEvent)
    assert (complete.tool_name, complete.tool_result) == ("search", "3 hits")


async def test_plan_activities_are_plans() -> None:
    steps = [{"content": "read", "status": "completed"}, {"content": "write"}]
    plan = {"messageId": "p", "activityType": "PLAN"}
    patch = [{"op": "replace", "path": "/entries/1/status", "value": "in_progress"}]
    activity = [
        {"type": "ACTIVITY_SNAPSHOT", **plan, "content": {"entries": steps}},
        {"type": "ACTIVITY_DELTA", **plan, "patch": [{**patch[0], "op": "add"}]},
    ]
    producer = Producer(run(*activity), run())
    agent = _agent(producer)
    events, _ = await _turn(agent)
    plans = [[e.status for e in event.entries] for event in _of(events, PlanUpdateEvent)]
    assert plans == [["completed", "pending"], ["completed", "in_progress"]]
    await _turn(agent)
    assert "activity" not in producer.roles(1)  # Never sent back


# --- our tools ----------------------------------------------------------------------------


async def test_tool_round_trip_sends_the_whole_conversation() -> None:
    own = [*call("s", "search", '{"q": 1}'), result("s", "3 hits")]
    ours = call("c", "lookup", '{"city": "Rome"}')
    producer = Producer(run(*own, *ours), run(*text("m2", "It is sunny.")))
    agent = _agent(producer, lookup)
    _, message = await _turn(agent, "weather in Rome?")
    assert message.content == "It is sunny."
    sent = producer.requests[1]["messages"]
    assert producer.roles(1) == ["user", "assistant", "tool", "assistant", "tool"]
    assert sent[0]["content"] == "weather in Rome?"
    assert sent[2]["content"] == "3 hits"  # The agent's own call is still there
    [tool_call] = sent[3]["toolCalls"]
    assert json.loads(tool_call["function"]["arguments"]) == {"city": "Rome"}
    assert (sent[4]["toolCallId"], sent[4]["content"]) == ("c", "sunny in Rome")
    assert producer.requests[0]["runId"] != producer.requests[1]["runId"]


@pytest.mark.parametrize("arguments", ['{"city": ', "[1]", '{"town": "Rome"}'])
async def test_bad_arguments_are_answered_not_run(arguments: str) -> None:
    producer = Producer(run(*call("c", "lookup", arguments)), run(*text("m", "sorry")))
    events, message = await _turn(_agent(producer, lookup))
    assert message.content == "sorry"
    [complete] = _of(events, ToolCallCompleteEvent)
    assert complete.error
    answer = producer.requests[1]["messages"][-1]
    assert (answer["role"], answer["error"]) == ("tool", complete.error)


async def test_tools_get_their_context_and_data_as_json() -> None:
    def whoami(ctx: AgentContext, flag: bool) -> dict[str, Any]:
        """Who runs this."""
        return {"agent": ctx.node_name, "call": ctx.tool_call_id, "flag": flag}

    producer = Producer(run(*call("c", "whoami", '{"flag": true}')), run())
    agent = _agent(producer, FunctionTool.from_callable(whoami))
    await _turn(agent)
    answer = json.loads(producer.requests[1]["messages"][-1]["content"])
    assert answer == {"agent": "remote", "call": "c", "flag": True}


async def test_calls_of_unknown_tools() -> None:
    """Left alone (the agent's own), unless the agent says that it waits for us."""
    unknown = call("c", "nope")
    producer = Producer(run(*unknown))
    await _turn(_agent(producer, lookup))
    assert len(producer.requests) == 1

    waits = {"type": "success", "pendingToolCallIds": ["c"]}
    producer = Producer(run(*unknown, outcome=waits), run(*text("m", "ok, without")))
    _, message = await _turn(_agent(producer, lookup))
    assert message.content == "ok, without"
    assert "no tool named 'nope'" in producer.requests[1]["messages"][-1]["content"]


# --- interrupts ---------------------------------------------------------------------------

APPROVAL_SCHEMA = {
    "type": "object",
    "properties": {"approved": {"type": "boolean"}, "editedArgs": {"type": "object"}},
    "required": ["approved"],
}


def _asks(**fields: Any) -> dict[str, Any]:
    interrupt = {"id": "i1", "reason": "tool_call", "message": "Pay?", "toolCallId": "p", **fields}
    return {"outcome": {"type": "interrupt", "interrupts": [interrupt]}}


@pytest.mark.parametrize(
    ("decision", "schema", "payload"),
    [
        (Approve(), APPROVAL_SCHEMA, {"approved": True}),
        (Approve(), None, {"approved": True}),
        (Approve(), {"type": "boolean"}, True),
        (Deny(), {"type": "boolean"}, False),
        (
            Approve(args={"sum": 1}),
            APPROVAL_SCHEMA,
            {"approved": True, "editedArgs": {"sum": 1}},
        ),
        (
            Approve(args={"sum": 1}),
            None,
            {"approved": False, "reason": 'Use these arguments instead: {"sum": 1}'},
        ),
        (Deny(message="too much"), None, {"approved": False, "reason": "too much"}),
    ],
)
async def test_approvals_go_to_the_user(
    decision: ToolDecision, schema: dict[str, Any] | None, payload: Any
) -> None:
    ran: list[bool] = []

    def pay(sum: int) -> str:  # noqa: A002
        """Ours, but the agent asks about its own call."""
        ran.append(True)
        return "paid"

    fields = {} if schema is None else {"responseSchema": schema}
    asking = run(*call("p", "pay", '{"sum": 5}'), **_asks(**fields))
    producer = Producer(asking, run(result("p", "paid"), *text("m", "done")))
    provider = MockInputProvider(tool_confirmation=decision)
    events, message = await _turn(_agent(producer, pay, input_provider=provider))
    assert message.content == "done"
    assert not ran
    assert producer.requests[1]["resume"] == [
        {"interruptId": "i1", "status": "resolved", "payload": payload}
    ]
    [complete] = _of(events, ToolCallCompleteEvent)
    assert (complete.tool_name, complete.tool_input) == ("pay", {"sum": 5})


async def test_expired_interrupts_are_abandoned() -> None:
    past = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    producer = Producer(run(**_asks(expiresAt=past)), run())
    provider = MockInputProvider(tool_confirmation=Approve())
    await _turn(_agent(producer, input_provider=provider))
    assert producer.requests[1]["resume"] == [{"interruptId": "i1", "status": "cancelled"}]


async def test_a_stopped_turn_leaves_its_question_to_the_next() -> None:
    producer = Producer(run(*call("p", "pay"), **_asks()), run(*text("m", "fine")))
    provider = MockInputProvider(tool_confirmation=Deny(stop=True))
    agent = _agent(producer, input_provider=provider)
    events, _ = await _turn(agent)
    assert len(producer.requests) == 1
    assert isinstance(events[-1].turn.outcome, TurnCancelled)
    await _turn(agent, "forget it")
    request = producer.requests[1]
    assert request["resume"] == [{"interruptId": "i1", "status": "cancelled"}]
    assert "tool" not in producer.roles(1)  # The call is the agent's to close


async def test_input_is_asked_for_with_the_agents_form() -> None:
    schema = {"type": "object", "properties": {"size": {"type": "string"}}}
    question = _asks(reason="input_required", toolCallId="p", responseSchema=schema)
    producer = Producer(run(**question), run())
    provider = MockInputProvider(elicitation_response={"size": "L"})
    await _turn(_agent(producer, input_provider=provider))
    [answer] = producer.requests[1]["resume"]
    assert answer["payload"] == {"size": "L"}
    [asked] = provider.calls
    assert asked.args[0].requested_schema == schema


# --- tools of other agents ----------------------------------------------------------------


async def test_the_agent_as_a_tool() -> None:
    tool = _agent(Producer(run(*text("m", "Answer")))).to_tool(description="Ask it")
    assert tool.name == "ask_remote"
    assert await tool.run(prompt="Question") == "Answer"


async def test_a_failing_tool_is_an_error_for_the_agent() -> None:
    def fails() -> str:
        """Fail."""
        raise ValueError("no luck")

    producer = Producer(run(*call("c", "fails")), run(*text("m", "Tool failed")))
    _, message = await _turn(_agent(producer, fails))
    assert message.content == "Tool failed"
    assert producer.requests[1]["messages"][-1]["error"] == "no luck"


async def test_only_the_calls_the_agent_names_are_answered() -> None:
    waits = {"type": "success", "pendingToolCallIds": ["c"]}
    calls = [*call("c", "lookup", '{"city": "Rome"}'), *call("own", "search")]
    producer = Producer(run(*calls, outcome=waits), run())
    await _turn(_agent(producer, lookup))
    results = [m for m in producer.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["toolCallId"] for m in results] == ["c"]


async def test_a_refused_answer_leaves_the_question_open() -> None:
    refusal = [{"type": "RUN_ERROR", "message": "busy"}]  # The run never started
    producer = Producer(run(*call("p", "pay"), **_asks()), refusal, run())
    agent = _agent(producer, input_provider=MockInputProvider(tool_confirmation=Deny()))
    await _turn(agent)
    await _turn(agent, "well?")
    assert producer.requests[2]["resume"] == [{"interruptId": "i1", "status": "cancelled"}]


async def test_closed_out_calls_keep_their_ids() -> None:
    failed = [START, *call("x", "search"), {"type": "RUN_ERROR", "message": "boom"}]
    producer = Producer(failed, run(*text("a", "1")), run(*text("b", "2")))
    agent = _agent(producer)
    for prompt in ("one", "two", "three"):
        await _turn(agent, prompt)
    second, third = (request["messages"] for request in producer.requests[1:])
    assert [m["id"] for m in third[: len(second)]] == [m["id"] for m in second]
