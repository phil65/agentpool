"""Runs of the AG-UI server, seen by a client that holds it to the protocol."""

import asyncio
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
import json
from typing import TYPE_CHECKING, Any

from ag_ui.core import RunAgentInput, StateSnapshotEvent
import httpx2
from pydantic import BaseModel
from pydantic_ai import ModelRequest, ToolReturn, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import DeltaThinkingPart, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentPool
from agentpool.agents.agui_agent import AGUIAgent
from agentpool.agents.agui_agent.protocol import EventPipeline
from agentpool.agents.agui_agent.thread import Thread, dump_messages, load_messages
from agentpool.agents.context import AgentContext  # noqa: TC001 (tools' hints are read)
from agentpool.tools import FunctionTool
from agentpool_server.agui_server import AGUIServer
from agentpool_server.served_turns.conversations import Conversations
from agentpool_toolsets.builtin.subagent_tools import SubagentTools
from tests.agents.agui.producer import START, Producer, call, result, run, text


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from pydantic_ai import ModelMessage
    from pydantic_ai.models.function import AgentInfo


pytestmark = pytest.mark.timeout(30)


@dataclass
class Client:
    """An application: keeps its thread, and verifies every stream it gets."""

    http: httpx2.AsyncClient
    agent: str
    thread_id: str = "t1"
    version: str | None = "1.0"
    thread: Thread = field(default_factory=Thread)
    runs: int = 0

    def say(self, content: Any) -> None:
        """Add a message of the user."""
        message = {"id": f"u{len(self.thread.messages)}", "role": "user", "content": content}
        self.thread.messages += load_messages([message])

    def answer(self, call_id: str, content: Any, **fields: Any) -> None:
        """Add the result of a call of one of our tools."""
        message = {"id": f"r-{call_id}", "role": "tool", "toolCallId": call_id, **fields}
        self.thread.messages += load_messages([{**message, "content": content}])

    async def run(self, *prompt: str, **fields: Any) -> list[dict[str, Any]]:
        """Run the thread (after ``prompt``): the run's events."""
        for line in prompt:
            self.say(line)
        self.runs += 1
        body = {
            "threadId": self.thread_id,
            "runId": f"run-{self.runs}",
            "messages": dump_messages(self.thread.messages),
            "state": self.thread.state,
            **({"protocolVersion": self.version} if self.version else {}),
            **fields,
        }
        response = await self.http.post(f"/{self.agent}", json=body)
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        pipeline, events = EventPipeline(), []
        for line in response.text.splitlines():
            if line.startswith("data: "):
                for event in pipeline.feed(line.removeprefix("data: ")):
                    self.thread.apply(event)
                events.append(json.loads(line.removeprefix("data: ")))
        assert pipeline.verifier.status in ("finished", "errored")  # Every stream ends
        if events[0]["type"] == "RUN_STARTED":
            assert events[0]["runId"] == f"run-{self.runs}"
            assert events[0]["protocolVersion"] == "1.0"
        return events

    @property
    def reply(self) -> str:
        """The last message's text."""
        content = self.thread.messages[-1].content
        assert isinstance(content, str)
        return content


def _types(events: list[dict[str, Any]]) -> list[str]:
    return [event["type"] for event in events]


def _interrupts(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    assert events[-1]["type"] == "RUN_FINISHED"
    assert events[-1]["outcome"]["type"] == "interrupt"
    interrupts: list[dict[str, Any]] = events[-1]["outcome"]["interrupts"]
    return interrupts


def _resume(interrupt: dict[str, Any], payload: Any = None) -> list[dict[str, Any]]:
    status = "cancelled" if payload is None else "resolved"
    entry = {"interruptId": interrupt["id"], "status": status}
    return [entry if payload is None else {**entry, "payload": payload}]


@asynccontextmanager
async def serving(*agents: Any, **options: Any) -> AsyncGenerator[httpx2.AsyncClient]:
    """A server of ``agents``, reached in process."""
    async with AgentPool() as pool:
        for agent in agents:
            await pool.add_agent(agent)
        server = AGUIServer(pool, **options)
        transport = httpx2.ASGITransport(app=await server.create_app())
        try:
            async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
                yield http
        finally:
            await server.shutdown()


def _said(messages: list[ModelMessage]) -> list[str]:
    """What a model gets: its user's words, its own, and tool results."""
    said = []
    for message in messages:
        for part in message.parts:
            match part:
                case UserPromptPart(content=str(content)):
                    said.append(f"user: {content}")
                case UserPromptPart(content=items):
                    said += [
                        f"user: {i if isinstance(i, str) else type(i).__name__}" for i in items
                    ]
                case _ if part.part_kind == "text":
                    said.append(f"model: {part.content}")
                case ToolReturnPart(content=content):
                    said.append(f"tool: {content}")
                case _:
                    pass
    return said


def _results(messages: list[ModelMessage]) -> list[Any]:
    last = messages[-1]
    assert isinstance(last, ModelRequest)
    return [part.content for part in last.parts if isinstance(part, ToolReturnPart)]


class Recorder:
    """A model that answers "ok 1", "ok 2", ... and keeps what it was given."""

    def __init__(self) -> None:
        self.seen: list[list[str]] = []
        self.instructions: list[str] = []
        self.tools: list[list[str]] = []

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        self.seen.append(_said(messages))
        self.instructions.append(info.instructions or "")
        self.tools.append([tool.name for tool in info.function_tools])
        yield f"ok {len(self.seen)}"

    def agent(self, name: str = "bot") -> Agent[None, str]:
        """An agent with this model."""
        return Agent(name=name, model=FunctionModel(stream_function=self))


# --- threads ------------------------------------------------------------------------------


async def test_a_thread_is_a_conversation() -> None:
    model = Recorder()
    async with serving(model.agent()) as http:
        client = Client(http, "bot")
        await client.run("one")
        await client.run("two")
        other = Client(http, "bot", thread_id="t2")
        await other.run("hello")
    assert client.reply == "ok 2"
    assert model.seen[1] == ["user: one", "model: ok 1", "user: two"]
    assert model.seen[2] == ["user: hello"]  # Another thread's


async def test_going_back_branches_the_conversation() -> None:
    model = Recorder()
    async with serving(model.agent()) as http:
        client = Client(http, "bot")
        for line in ("one", "two", "three"):
            await client.run(line)
        del client.thread.messages[2:]
        await client.run("two, edited")
        await client.run("and on")
    assert model.seen[3] == ["user: one", "model: ok 1", "user: two, edited"]
    assert model.seen[4] == [*model.seen[3], "model: ok 4", "user: and on"]


async def test_a_conversation_from_elsewhere_is_taken_over() -> None:
    model = Recorder()
    history = [
        {"id": "s", "role": "system", "content": "Be brief."},
        {"id": "1", "role": "user", "content": "I'm Bob"},
        {"id": "2", "role": "assistant", "content": "Hi Bob", "toolCalls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "g", "arguments": "{}"}},
        ]},
        {"id": "3", "role": "tool", "toolCallId": "c1", "content": "res"},
        {"id": "4", "role": "assistant", "subagentRunId": "x", "content": "a subagent's"},
        {"id": "5", "role": "activity", "activityType": "PLAN", "content": {}},
    ]  # fmt: skip
    image = {"type": "data", "value": "iVBORw0KGgo=", "mimeType": "image/png"}
    async with serving(model.agent()) as http:
        client = Client(http, "bot", thread=Thread(messages=load_messages(history)))
        client.say([{"type": "text", "text": "Who am I?"}, {"type": "image", "source": image}])
        await client.run(context=[{"description": "Page", "value": "checkout"}], state={"n": 7})
        await client.run("more", state={})
    said = model.seen[0]
    assert said[:3] == ["user: I'm Bob", "model: Hi Bob", "tool: res"]
    assert said[3].startswith("tool: ")  # The call without a result is closed out
    assert said[4] == "user: Who am I?"
    assert said[5].startswith("user: Binary")
    # pydantic-ai >= 2.84 tells the model that it doesn't have the tool the history used
    assert ["no longer available: `f`" in line for line in said[6:]] == [True]
    for told in ("Be brief.", "Page:\ncheckout", '{"n": 7}'):
        assert told in model.instructions[0]
    assert "checkout" not in model.instructions[1]  # The next request had no context


async def test_agents_with_their_own_history_are_told_what_they_missed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E.g. after a turn that failed: the session goes on, the client's messages on top."""
    monkeypatch.setattr(Conversations, "keeps_history", False)
    model = Recorder()
    async with serving(model.agent()) as http:
        client = Client(http, "bot")
        await client.run("one")
        client.say("two")
        client.thread.messages += load_messages([
            {"id": "x", "role": "assistant", "content": "half an ans"}
        ])
        await client.run("three")
    said = model.seen[1]
    assert said[:2] == ["user: one", "model: ok 1"]
    assert said[2] == ("user: <conversation>\nuser: two\n\nassistant: half an ans\n</conversation>")
    assert said[3] == "user: three"


async def test_invalid_requests_are_refused() -> None:
    async with serving(Recorder().agent()) as http:
        assert (await http.post("/bot", json={"nope": 1})).status_code == 422
        assert (await http.post("/bot", content=b"{")).status_code == 422
        assert (await http.post("/nobody", json={})).status_code == 404
        client = Client(http, "bot")
        await client.run("one")
        [refused] = await client.run()  # Nothing new
        assert refused["type"] == "RUN_ERROR"
        # A role of a newer version is skipped
        message = [{"id": "1", "role": "hologram"}, {"id": "2", "role": "user", "content": "hi"}]
        body = {"threadId": "t9", "runId": "r", "messages": message}
        response = await http.post("/bot", json=body)
        assert "RUN_FINISHED" in response.text


# --- streams of different agents ----------------------------------------------------------


def weather(city: str) -> str:
    """Get the weather."""
    return f"sunny in {city}"


async def test_a_native_agents_stream() -> None:
    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if _results(messages):
            yield "It is sunny."
            return
        yield {0: DeltaThinkingPart(content="hmm")}
        yield "Let me look."
        yield {2: DeltaToolCall(name="weather", json_args='{"city":', tool_call_id="c1")}
        yield {2: DeltaToolCall(json_args=' "Rome"}')}

    agent = Agent(name="bot", model=FunctionModel(stream_function=model), tools=[weather])
    async with serving(agent) as http:
        client = Client(http, "bot")
        events = await client.run("weather?")
    assert _types(events) == [
        "RUN_STARTED",
        "REASONING_START",
        "REASONING_MESSAGE_START",
        "REASONING_MESSAGE_CONTENT",
        "REASONING_MESSAGE_END",
        "REASONING_END",
        "TEXT_MESSAGE_START",
        "TEXT_MESSAGE_CONTENT",
        "TEXT_MESSAGE_END",
        "TOOL_CALL_START",
        "TOOL_CALL_ARGS",
        "TOOL_CALL_ARGS",
        "TOOL_CALL_END",
        "TOOL_CALL_RESULT",
        "TEXT_MESSAGE_START",
        "TEXT_MESSAGE_CONTENT",
        "TEXT_MESSAGE_END",
        "RUN_FINISHED",
    ]
    thought, carrier, answer, reply = client.thread.messages[1:]
    assert thought.content == "hmm"
    assert carrier.role == "assistant"
    assert carrier.tool_calls is not None
    assert [c.function.arguments for c in carrier.tool_calls] == ['{"city": "Rome"}']
    assert (answer.content, reply.content) == ("sunny in Rome", "It is sunny.")
    [usage] = events[-1]["usage"]
    assert usage["totalTokens"] == usage["inputTokens"] + usage["outputTokens"]


async def test_a_remote_agents_stream() -> None:
    """Such agents announce no text, and report tool calls with events of ours."""
    plan = {"entries": [{"content": "read", "priority": "medium", "status": "pending"}]}
    first = run(
        *text("m1", "looking"),
        *call("s1", "search", '{"q": "x"}'),
        result("s1", "3 hits"),
        {"type": "STATE_SNAPSHOT", "snapshot": {"n": 1}},
        {"type": "STATE_DELTA", "delta": [{"op": "replace", "path": "/n", "value": 2}]},
        {
            "type": "ACTIVITY_SNAPSHOT",
            "messageId": "p",
            "activityType": "PLAN",
            "content": plan,
        },
        *text("m2", "found"),
    )
    failed = [START, *text("m3", "par"), {"type": "RUN_ERROR", "message": "quota", "code": "Q"}]
    producer = Producer(first, failed, run(*text("m4", "back")))
    agent = AGUIAgent(endpoint="http://agui.test", name="remote")
    async with serving(agent) as http:
        producer.connect(agent)
        client = Client(http, "remote")
        events = await client.run("go")
        assert client.reply == "found"
        assert client.thread.state == {"n": 2}
        [activity] = client.thread.activities.values()
        assert activity.content == plan
        [answer] = [event for event in events if event["type"] == "TOOL_CALL_RESULT"]
        assert answer["content"] == "3 hits"

        events = await client.run("again")
        assert events[-1] == {**events[-1], "type": "RUN_ERROR", "message": "quota", "code": "Q"}
        await client.run("and again")  # The session goes on after the failure
    sent = [m.get("content") for m in producer.requests[2]["messages"] if m["role"] == "user"]
    assert sent == ["go", "again", "and again"]
    assert len({request["threadId"] for request in producer.requests}) == 1


async def test_each_thread_has_its_session_with_the_remote_agent() -> None:
    producer = Producer(run(*text("m", "a")), run(*text("m", "b")))
    agent = AGUIAgent(endpoint="http://agui.test", name="remote")
    async with serving(agent) as http:
        producer.connect(agent)
        await Client(http, "remote", thread_id="alice").run("my secret")
        await Client(http, "remote", thread_id="bob").run("hi")
    alice, bob = producer.requests
    assert alice["threadId"] != bob["threadId"]
    assert [m["content"] for m in bob["messages"]] == ["hi"]


async def test_failures_end_the_run() -> None:
    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "partial"
        raise RuntimeError("exploded")

    async with serving(Agent(name="bot", model=FunctionModel(stream_function=model))) as http:
        events = await Client(http, "bot").run("go")
    assert _types(events)[-2:] == ["TEXT_MESSAGE_CONTENT", "RUN_ERROR"]
    assert "exploded" in events[-1]["message"]


async def test_structured_output_is_the_runs_result() -> None:
    class City(BaseModel):
        name: str

    agent = Agent(
        name="bot", model=TestModel(custom_output_args={"name": "Rome"}), output_type=City
    )
    async with serving(agent) as http:
        client = Client(http, "bot")
        events = await client.run("where?")
    assert events[-1]["result"] == {"name": "Rome"}
    assert json.loads(client.reply) == {"name": "Rome"}
    assert "TOOL_CALL_START" not in _types(events)


async def test_tools_can_send_events_along() -> None:
    def count() -> ToolReturn:
        """Count."""
        return ToolReturn("counted", metadata=[StateSnapshotEvent(snapshot={"count": 3})])

    agent = Agent(name="bot", model=TestModel(), tools=[count])
    async with serving(agent) as http:
        client = Client(http, "bot")
        await client.run("go")
    assert client.thread.state == {"count": 3}


async def test_a_client_that_goes_away_stops_the_turn() -> None:
    stopped = asyncio.Event()

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        try:
            yield "a"
            await asyncio.sleep(20)
        finally:
            stopped.set()

    async with AgentPool() as pool:
        agent = Agent(name="bot", model=FunctionModel(stream_function=model))
        await pool.add_agent(agent)
        server = AGUIServer(pool)
        message = {"id": "1", "role": "user", "content": "go"}
        body = {"threadId": "t", "runId": "r", "messages": [message]}
        async with aclosing(server.runs.run(agent, RunAgentInput.model_validate(body))) as events:
            async for event in events:
                if event.type == "TEXT_MESSAGE_CONTENT":
                    break
        await asyncio.wait_for(stopped.wait(), 5)


# --- the application's tools --------------------------------------------------------------


PICK = {"name": "pick", "description": "Let the user pick", "parameters": {"type": "object"}}


async def _picky(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Calls the application's tool and its own, then repeats the results."""
    if results := _results(messages):
        yield f"got {results}"
    elif _said(messages)[-1] == "user: pick":
        yield {0: DeltaToolCall(name="pick", json_args='{"of": 3}', tool_call_id="p")}
        yield {1: DeltaToolCall(name="weather", json_args='{"city": "Rome"}', tool_call_id="w")}
    else:
        yield f"heard {_said(messages)[-1]}"


def _picky_agent() -> Agent[None, str]:
    return Agent(name="bot", model=FunctionModel(stream_function=_picky), tools=[weather])


async def test_the_application_runs_its_tools() -> None:
    async with serving(_picky_agent()) as http:
        client = Client(http, "bot")
        events = await client.run("pick", tools=[PICK])
        # Our own tool's result is in; the application's call is its to answer
        assert events[-1]["outcome"] == {"type": "success", "pendingToolCallIds": ["p"]}
        assert [e["toolCallId"] for e in events if e["type"] == "TOOL_CALL_RESULT"] == ["w"]
        assert [c.id for c in client.thread.unanswered_calls()] == ["p"]
        client.answer("p", "the second")
        events = await client.run(tools=[PICK])
        assert client.reply == "got ['the second', 'sunny in Rome']"
        assert "TOOL_CALL_START" not in _types(events)
        await client.run("thanks", tools=[PICK])
        assert client.reply == "heard user: thanks"


async def test_results_can_be_errors_and_come_with_a_message() -> None:
    async with serving(_picky_agent()) as http:
        client = Client(http, "bot")
        await client.run("pick", tools=[PICK])
        client.answer("p", "", error="closed the dialog")
        await client.run("hello?", tools=[PICK])
        assert [m.content for m in client.thread.messages[-2:]] == [
            "got ['Error: closed the dialog', 'sunny in Rome']",
            "heard user: hello?",
        ]


async def test_a_call_the_application_never_answers() -> None:
    async with serving(_picky_agent()) as http:
        client = Client(http, "bot")
        await client.run("pick", tools=[PICK])
        await client.run("never mind", tools=[PICK])
        assert "gave no result" in client.thread.messages[-2].content
        assert client.reply == "heard user: never mind"


async def test_results_after_the_turn_was_given_up() -> None:
    """The history has the call and its result: the model goes on from there."""
    async with serving(_picky_agent(), wait_timeout=0.05) as http:
        client = Client(http, "bot")
        await client.run("pick", tools=[PICK])
        await asyncio.sleep(0.3)
        client.answer("p", "late")
        await client.run(tools=[PICK])
        assert client.reply == "got ['late', 'sunny in Rome']"
        await client.run("still there?", tools=[PICK])
        assert client.reply == "heard user: still there?"


async def test_older_clients_get_outcomes_they_know() -> None:
    async with serving(_picky_agent()) as http:
        client = Client(http, "bot", version=None)
        events = await client.run("pick", tools=[PICK])
        assert events[-1]["outcome"] == {"type": "success"}


# --- questions to the user ----------------------------------------------------------------


async def _remover(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    if results := _results(messages):
        yield f"{results}"
    else:
        call_id = f"rm{len(messages)}"
        yield {0: DeltaToolCall(name="remove", json_args='{"path": "/a"}', tool_call_id=call_id)}


def _remover_agent(name: str = "bot") -> tuple[Agent[None, str], list[str]]:
    removed: list[str] = []

    def remove(path: str) -> str:
        """Remove a file."""
        removed.append(path)
        return f"removed {path}"

    tool = FunctionTool.from_callable(remove, requires_confirmation=True)
    agent = Agent(name=name, model=FunctionModel(stream_function=_remover), tools=[tool])
    return agent, removed


async def test_approvals_are_interrupts() -> None:
    agent, removed = _remover_agent()
    async with serving(agent) as http:
        client = Client(http, "bot")
        events = await client.run("go")
        [interrupt] = _interrupts(events)
        assert (interrupt["reason"], interrupt["toolCallId"]) == ("tool_call", "rm1")
        assert "'remove'" in interrupt["message"]
        assert not removed
        payload = {"approved": True, "editedArgs": {"path": "/b"}}
        events = await client.run(resume=_resume(interrupt, payload))
        assert removed == ["/b"]
        assert client.reply == "['removed /b']"
        assert "TOOL_CALL_START" not in _types(events)  # Only its result is new

        [interrupt] = _interrupts(await client.run("again"))
        denied = {"approved": False, "reason": "not that one"}
        await client.run(resume=_resume(interrupt, denied))
        assert "not that one" in client.reply
        assert removed == ["/b"]

        [interrupt] = _interrupts(await client.run("and again"))
        await client.run(resume=_resume(interrupt, {"approved": True, "scope": "session"}))
        events = await client.run("once more")  # Decided for the session
        assert events[-1]["outcome"] == {"type": "success"}
        assert removed == ["/b", "/a", "/a"]


async def test_nothing_is_approved_by_accident() -> None:
    agent, removed = _remover_agent()
    async with serving(agent) as http:
        client = Client(http, "bot")
        [interrupt] = _interrupts(await client.run("go"))
        for bad in ({}, {"resume": _resume(interrupt, {"approved": "yes"})}):
            [refused] = await client.run(**bad)
            assert refused["type"] == "RUN_ERROR"
        client.say("just do it")
        [refused] = await client.run()
        assert interrupt["id"] in refused["message"]
        assert not removed
        # The question stays open, so it can still be answered; the message is heard after it
        await client.run(resume=_resume(interrupt))
        assert "declined" in client.reply or "declined" in client.thread.messages[-2].content
        assert not removed


async def test_answers_that_come_too_late() -> None:
    agent, removed = _remover_agent()
    async with serving(agent, wait_timeout=0.05) as http:
        client = Client(http, "bot")
        [interrupt] = _interrupts(await client.run("go"))
        await asyncio.sleep(0.3)
        [refused] = await client.run(resume=_resume(interrupt, {"approved": True}))
        assert refused["type"] == "RUN_ERROR"
        assert not removed


async def test_going_back_drops_the_question() -> None:
    agent, removed = _remover_agent()
    async with serving(agent) as http:
        client = Client(http, "bot")
        [first] = _interrupts(await client.run("go"))
        client.thread.messages.clear()
        [second] = _interrupts(await client.run("something else"))
        assert first["id"] != second["id"]
        assert not removed


async def test_a_subagents_question_is_attributed_to_it() -> None:
    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if results := _results(messages):
            yield f"helper says {results}"
        else:
            task = {"agent_or_team": "helper", "prompt": "go", "description": "x"}
            yield {0: DeltaToolCall(name="task", json_args=json.dumps(task), tool_call_id="t1")}

    helper, removed = _remover_agent("helper")
    boss = Agent(
        name="boss", model=FunctionModel(stream_function=model), toolsets=[SubagentTools()]
    )
    async with serving(helper, boss) as http:
        client = Client(http, "boss")
        events = await client.run("go")
        [interrupt] = _interrupts(events)
        [started] = [e for e in events if e["type"] == "SUBAGENT_STARTED"]
        assert (started["name"], started["parentToolCallId"]) == ("helper", "t1")
        assert interrupt["subagentRunId"] == started["subagentRunId"]
        [paused] = [e for e in events if e["type"] == "SUBAGENT_FINISHED"]
        assert paused["outcome"] == {"type": "suspended", "interruptIds": [interrupt["id"]]}

        events = await client.run(resume=_resume(interrupt, {"approved": True}))
        assert removed == ["/a"]
        assert client.reply.startswith("helper says")
        [again] = [e for e in events if e["type"] == "SUBAGENT_STARTED"]
        assert again["subagentRunId"] == started["subagentRunId"]
        await client.run("and?")  # The subagent's messages don't confuse the thread


async def test_input_is_asked_for() -> None:
    async def order(ctx: AgentContext) -> str:
        """Order a shirt."""
        from mcp.types import ElicitRequestFormParams, ElicitResult

        schema = {"type": "object", "properties": {"size": {"type": "string"}}}
        params = ElicitRequestFormParams(message="Which size?", requested_schema=schema)
        answer = await ctx.handle_elicitation(params)
        assert isinstance(answer, ElicitResult)
        return f"{answer.action} {answer.content}"

    agent = Agent(name="bot", model=TestModel(), tools=[order])
    async with serving(agent) as http:
        client = Client(http, "bot")
        [interrupt] = _interrupts(await client.run("go"))
        assert (interrupt["reason"], interrupt["message"]) == ("input_required", "Which size?")
        assert interrupt["responseSchema"]["properties"] == {"size": {"type": "string"}}
        await client.run(resume=_resume(interrupt, {"size": "L"}))
        assert "accept {'size': 'L'}" in client.reply


# --- ids ----------------------------------------------------------------------------------


async def test_model_servers_may_reuse_call_ids() -> None:
    """Some start over with ``call_0`` at every step: the client must not mix the calls up."""

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        steps = len([p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)])
        if steps % 2 == 0 and (results := _results(messages)):  # Two steps a turn
            yield f"{results}"
            return
        args = f'{{"city": "City {steps}"}}'
        yield {0: DeltaToolCall(name="weather", json_args=args, tool_call_id="call_0")}

    agent = Agent(name="bot", model=FunctionModel(stream_function=model), tools=[weather])
    async with serving(agent) as http:
        client = Client(http, "bot")
        for turn in (0, 2):
            await client.run("go")
            assert client.reply == f"['sunny in City {turn + 1}']"
    calls = [c for m in client.thread.messages if m.role == "assistant" for c in m.tool_calls or ()]
    assert [c.function.arguments for c in calls] == [f'{{"city": "City {n}"}}' for n in range(4)]
    assert len({c.id for c in calls}) == 4
    assert client.thread.unanswered_calls() == []


async def test_reused_ids_of_the_applications_calls() -> None:
    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if results := _results(messages):
            yield f"{results}"
        else:
            yield {0: DeltaToolCall(name="pick", json_args="{}", tool_call_id="call_0")}

    async with serving(Agent(name="bot", model=FunctionModel(stream_function=model))) as http:
        client = Client(http, "bot")
        for answer in ("one", "two"):
            events = await client.run("go", tools=[PICK])
            [pending] = events[-1]["outcome"]["pendingToolCallIds"]
            client.answer(pending, answer)
            await client.run(tools=[PICK])
            assert client.reply == f"['{answer}']"


# --- edges --------------------------------------------------------------------------------


async def test_a_client_gone_at_once_frees_the_agent() -> None:
    """Closed before the turn's task took its first step: what the turn holds is released."""
    model = Recorder()
    async with AgentPool() as pool:
        agent = model.agent()
        await pool.add_agent(agent)
        server = AGUIServer(pool)
        message = {"id": "1", "role": "user", "content": "go"}
        run_input = RunAgentInput.model_validate({
            "threadId": "t",
            "runId": "r",
            "messages": [message],
        })
        async with aclosing(server.runs.run(agent, run_input)) as events:
            assert (await anext(events)).type == "RUN_STARTED"
        await asyncio.sleep(0.05)
        assert server.runs._conversations["bot"]._busy == set()


async def test_only_web_urls_reach_the_model() -> None:
    """A provider would fetch ``s3://`` and the like with the server's credentials."""
    model = Recorder()
    async with serving(model.agent()) as http:
        client = Client(http, "bot")
        source = {"type": "url", "value": "s3://private/secret.png", "mimeType": "image/png"}
        client.say([{"type": "text", "text": "look"}, {"type": "image", "source": source}])
        await client.run()
    assert model.seen == [["user: look"]]


@pytest.mark.parametrize(("payload", "action"), [(False, "decline"), (True, "accept")])
async def test_opening_a_url_can_be_declined(payload: bool, action: str) -> None:
    async def login(ctx: AgentContext) -> str:
        """Log in."""
        from mcp.types import ElicitRequestURLParams, ElicitResult

        params = ElicitRequestURLParams(message="Log in", url="https://x.test", elicitation_id="e1")
        answer = await ctx.handle_elicitation(params)
        assert isinstance(answer, ElicitResult)
        return answer.action

    async with serving(Agent(name="bot", model=TestModel(), tools=[login])) as http:
        client = Client(http, "bot")
        [interrupt] = _interrupts(await client.run("go"))
        assert interrupt["metadata"]["url"] == "https://x.test"
        await client.run(resume=_resume(interrupt, {"approved": payload}))
        assert action in client.reply


async def test_turns_of_one_thread_at_once() -> None:
    """Only one can wait for the client: the other is stopped, not forgotten."""
    agent, removed = _remover_agent()
    async with AgentPool() as pool:
        await pool.add_agent(agent)
        server = AGUIServer(pool)
        transport = httpx2.ASGITransport(app=await server.create_app())
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
            clients = [Client(http, "bot"), Client(http, "bot")]
            await asyncio.gather(*(client.run("go") for client in clients))
        [waiting] = server.runs._waiting.values()
        await asyncio.sleep(0.05)
        turns = [t for t in asyncio.all_tasks() if t.get_name().startswith("turn-")]
        assert turns == [waiting.live._task]
        await server.shutdown()
        assert waiting.live.done
    assert not removed


async def test_contradicting_answers_are_refused() -> None:
    agent, removed = _remover_agent()
    async with serving(agent) as http:
        client = Client(http, "bot")
        [interrupt] = _interrupts(await client.run("go"))
        both = [*_resume(interrupt, {"approved": True}), *_resume(interrupt)]
        [refused] = await client.run(resume=both)
        assert refused["type"] == "RUN_ERROR"
        assert not removed


async def test_a_missed_turn_without_words() -> None:
    """The session lacks the given-up turn, though it has no text to show for it."""
    seen: list[list[ModelMessage]] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        seen.append(messages)
        if _said(messages) == ["user: hello"]:
            yield "hi"
        elif not _results(messages):
            yield {0: DeltaToolCall(name="pick", json_args="{}", tool_call_id="p")}
        else:
            yield f"got {_results(messages)}"

    agent = Agent(name="bot", model=FunctionModel(stream_function=model))
    async with serving(agent, wait_timeout=0.05) as http:
        client = Client(http, "bot")
        await client.run("hello", tools=[PICK])
        source = {"type": "url", "value": "https://x.test/a.png", "mimeType": "image/png"}
        client.say([{"type": "image", "source": source}])
        await client.run(tools=[PICK])
        await asyncio.sleep(0.3)
        client.answer("p", "late")
        await client.run(tools=[PICK])
        assert client.reply == "got ['late']"


async def test_a_failed_subagent_ends_once() -> None:
    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        if _results(messages):
            yield "it failed"
        else:
            task = {"agent_or_team": "remote", "prompt": "go", "description": "x"}
            yield {0: DeltaToolCall(name="task", json_args=json.dumps(task), tool_call_id="t1")}

    failed = [START, *text("m", "par"), {"type": "RUN_ERROR", "message": "quota"}]
    producer = Producer(failed)
    remote = AGUIAgent(endpoint="http://agui.test", name="remote")
    boss = Agent(
        name="boss", model=FunctionModel(stream_function=model), toolsets=[SubagentTools()]
    )
    async with serving(remote, boss) as http:
        producer.connect(remote)
        events = await Client(http, "boss").run("go")
    ends = [t for t in _types(events) if t.startswith("SUBAGENT_")]
    assert ends == ["SUBAGENT_STARTED", "SUBAGENT_ERROR"]
