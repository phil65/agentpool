"""Turns Codex starts on its own (a goal, what the user says in a call), and calls."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from codexed.client.realtime import RealtimeSession
from codexed.exceptions import TransportClosedError
from codexed.models import CommandExecutionRequestApprovalParams, ItemCompletedEvent, Turn
from codexed.models.events import codex_event_adapter
import pytest

from agentpool.agents.codex_agent import CodexAgent
from agentpool.agents.codex_agent.codex_converters import (
    to_sandbox_policy,
    turns_to_chat_messages,
)
from agentpool.agents.codex_agent.own_turns import spoken_request
from agentpool.agents.events import (
    PartDeltaEvent,
    RunStartedEvent,
    SteerInsertedEvent,
    StreamCompleteEvent,
    UserMessageEvent,
)
from agentpool.agents.realtime import RealtimeClosed, RealtimeFailure, RealtimeTranscript
from agentpool.sessions import Session
from agentpool.tools.decisions import Approve
from agentpool.turns import TurnCancelled, TurnCompleted
from agentpool.ui.mock_provider import MockInputProvider


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from agentpool.agents.base_agent import BaseAgent


SPOKEN = """<realtime_delegation>
  <input>Count &lt;files&gt; &amp; dirs</input>
  <transcript_delta>user: hi</transcript_delta>
</realtime_delegation>"""
TAIL = SPOKEN.replace("  <input>", "  <source>transcript_tail_flush</source>\n  <input>")


def _event(method: str, *, turn: str = "own", **params: Any) -> Any:
    raw = {"method": method, "params": {"threadId": "t", "turnId": turn, **params}}
    return codex_event_adapter.validate_python(raw)


def _started(turn: str = "own") -> Any:
    raw = {"id": turn, "items": [], "status": "inProgress"}
    return codex_event_adapter.validate_python({
        "method": "turn/started",
        "params": {"threadId": "t", "turn": raw},
    })


def _completed(turn: str = "own", status: str = "completed") -> Any:
    raw = {"id": turn, "items": [], "status": status}
    return codex_event_adapter.validate_python({
        "method": "turn/completed",
        "params": {"threadId": "t", "turn": raw},
    })


def _message(text: str, turn: str = "own") -> list[Any]:
    item = {"type": "agentMessage", "id": text, "text": text}
    return [
        _event("item/started", turn=turn, item=item | {"text": ""}, startedAtMs=1),
        _event("item/agentMessage/delta", turn=turn, itemId=text, delta=text),
        _event("item/completed", turn=turn, item=item, completedAtMs=2),
    ]


def _user(text: str, turn: str = "own") -> list[Any]:
    item = {"type": "userMessage", "id": "said", "content": [{"type": "text", "text": text}]}
    return [
        _event("item/started", turn=turn, item=item, startedAtMs=1),
        _event("item/completed", turn=turn, item=item, completedAtMs=1),
    ]


class _Thread:
    thread_id = "t"
    response = SimpleNamespace(
        model="gpt-6-luna",
        cwd="/work",
        thread=SimpleNamespace(ephemeral=False),
        collaboration_mode=None,
    )

    def __init__(self) -> None:
        self.interrupted: list[str] = []
        self.steered: list[tuple[str, str]] = []
        self.prompts: list[Any] = []
        self.turn_events: list[Any] = []
        self.client: Any = None

    async def turn_interrupt(self, turn_id: str) -> None:
        self.interrupted.append(turn_id)

    async def turn_steer(self, text: Any, *, expected_turn_id: str, **kwargs: Any) -> None:
        self.steered.append((text, expected_turn_id))

    async def turn_stream(self, prompt: Any, **kwargs: Any) -> AsyncIterator[Any]:
        self.prompts.append(prompt)
        for event in self.turn_events:
            yield event

    def realtime(self, modality: Any, **kwargs: Any) -> RealtimeSession:
        return RealtimeSession(self.client, "t", modality, **kwargs)


class _Codex:
    """An agent with an open thread ``t``, and what it reports as background events."""

    def __init__(self, session: Session | None = None) -> None:
        self.agent = CodexAgent(name="cx", enable_logging=False)
        self.session = session
        self.thread = _Thread()
        self.seen: list[BaseAgent.BackgroundEvent] = []
        self.settings: list[Any] = []
        self.dispatch = SimpleNamespace(closed_error=None, send_request=self._send_request)
        self.realtime_queues: dict[str, asyncio.Queue[Any]] = {}
        self.last_words = [_event("thread/realtime/closed", reason="requested")]
        """What Codex reports when the call is stopped."""
        self.arrived = asyncio.Event()
        self.agent.background_event.connect(self._collect)

    async def _send_request(self, method: str, params: Any) -> None:
        if method == "thread/realtime/start":
            sdp = f"answer to {params.transport.sdp}"
            self.say(_event("thread/realtime/started", version="v3", realtimeSessionId="r"))
            self.say(_event("thread/realtime/sdp", sdp=sdp))
        elif method == "thread/realtime/stop":
            for event in self.last_words:
                self.say(event)
        else:
            self.settings.append((method, params))

    def say(self, event: Any) -> None:
        """Report an event of the call."""
        self.realtime_queues["realtime:t"].put_nowait(event)

    async def _collect(self, event: BaseAgent.BackgroundEvent) -> None:
        self.seen.append(event)
        self.arrived.set()

    @property
    def events(self) -> list[Any]:
        return [background.event for background in self.seen]

    async def report(self, *events: Any) -> None:
        for event in events:
            await self.agent._on_codex_event(event)

    async def until(self, kind: type) -> Any:
        """The next event of a kind, once it was emitted."""
        async with asyncio.timeout(5):
            while not (found := [e for e in self.events if isinstance(e, kind)]):
                self.arrived.clear()
                await self.arrived.wait()
        return found[0]


@asynccontextmanager
async def _codex(session: Session | None = None) -> AsyncGenerator[_Codex]:
    codex = _Codex(session)
    agent = codex.agent
    client = SimpleNamespace(dispatch=codex.dispatch, _realtime_queues=codex.realtime_queues)
    codex.thread.client = client
    agent._client = client  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    with agent.use_session(session):
        agent._open_thread(codex.thread, {})  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    worker = agent._thread_events_task = asyncio.create_task(agent._handle_thread_events())
    try:
        yield codex
    finally:
        await agent._own_turns.clear()
        worker.cancel()
        agent._thread_events_task = None
        agent._client = None


@pytest.mark.parametrize("own_session", [False, True])
async def test_a_goals_turn_runs_as_the_sessions(own_session: bool) -> None:
    """It has no prompt: only the answer joins the history."""
    session = Session.create("cx") if own_session else None
    async with _codex(session) as codex:
        await codex.report(_started(), *_message("On it"), _completed())
        complete = await codex.until(StreamCompleteEvent)
        assert isinstance(codex.events[0], RunStartedEvent)
        assert complete.message.content == "On it"
        assert isinstance(complete.turn.outcome, TurnCompleted)
        session_id = session.session_id if session else codex.agent.session_id
        assert {(e.session_id, e.own_turn) for e in codex.seen} == {(session_id, True)}
        history = (session or codex.agent.session).history.get_history()
        assert [m.content for m in history if m.role == "assistant"] == ["On it"]
        assert codex.agent._own_turns.get("t") is None
        assert codex.thread.interrupted == []


async def test_what_the_user_says_is_the_prompt() -> None:
    async with _codex() as codex:
        await codex.report(_started(), *_user(SPOKEN), *_message("Four"), _completed())
        await codex.until(StreamCompleteEvent)
        [said] = [e for e in codex.events if isinstance(e, UserMessageEvent)]
        assert (said.message_id, said.text) == ("said", "Count <files> & dirs")
        history = codex.agent.session.history.get_history()
        assert [(m.role, m.content) for m in history] == [
            ("user", ["Count <files> & dirs"]),
            ("assistant", "Four"),
        ]


async def test_what_the_user_says_during_a_prompts_turn() -> None:
    """Codex takes it into the running turn, before or after what we steer."""
    async with _codex() as codex:
        codex.thread.turn_events = [
            _started("u"),
            *_user("go", "u"),
            *_message("a", "u"),
            *_user(SPOKEN, "u"),
            *_message("b", "u"),
            _completed("u"),
        ]
        events = [event async for event in codex.agent.run_stream("go")]
        said = [e.text for e in events if isinstance(e, UserMessageEvent)]
        assert said == ["Count <files> & dirs"]
        assert codex.seen == []


async def test_compacting_is_no_turn_to_show() -> None:
    item = {"type": "contextCompaction", "id": "c"}
    async with _codex() as codex:
        await codex.report(
            _started(),
            _event("item/started", item=item, startedAtMs=1),
            _event("item/completed", item=item, completedAtMs=1),
            _completed(),
        )
        await codex.agent._thread_events_handled()
        assert codex.agent._own_turns.get("t") is None
        assert not codex.agent.runtime(None).running
        assert not [e for e in codex.seen if e.own_turn]


@pytest.mark.parametrize("before_any_work", [False, True])
async def test_an_approval_asks_the_threads_user(before_any_work: bool) -> None:
    """Also one that comes before the turn is followed; the last prompt's user is asked."""
    async with _codex() as codex:
        provider = MockInputProvider(tool_confirmation=Approve())
        codex.thread.turn_events = [_started("u"), *_message("a", "u"), _completed("u")]
        async for _ in codex.agent.run_stream("go", input_provider=provider):
            pass
        item = {
            "type": "commandExecution",
            "id": "i",
            "command": "ls",
            "commandActions": [],
            "cwd": "/work",
            "status": "inProgress",
        }
        with codex.agent.use_session(None):  # Reopened: still the same user
            codex.agent._open_thread(codex.thread, {})  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await codex.report(_started())
        if not before_any_work:
            await codex.report(_event("item/started", item=item, startedAtMs=1))
        params = CommandExecutionRequestApprovalParams.model_validate({
            "threadId": "t",
            "turnId": "own",
            "itemId": "i",
            "startedAtMs": 1,
            "kind": "command",
            "command": "ls",
            "cwd": "/work",
        })
        async with asyncio.timeout(5):
            answer = await codex.agent._on_approval(params)
        assert answer.model_dump()["decision"] == "accept"
        assert len(provider.calls) == 1
        await codex.report(_completed())
        await codex.until(StreamCompleteEvent)


async def test_steering_and_interrupting() -> None:
    async with _codex() as codex:
        await codex.report(_started(), *_message("On it"))
        await codex.until(PartDeltaEvent)
        handle = await codex.agent.steer("faster")
        assert codex.thread.steered == [("faster", "own")]
        await codex.report(*_user("faster"))  # Its first user message, but no prompt
        inserted = await codex.until(SteerInsertedEvent)
        assert (inserted.steer_id, inserted.text) == (handle.steer_id, "faster")
        await codex.agent.interrupt()
        assert codex.thread.interrupted == ["own"]
        await codex.report(_completed(status="interrupted"))
        complete = await codex.until(StreamCompleteEvent)
        assert isinstance(complete.turn.outcome, TurnCancelled)


async def test_a_prompt_waits_for_it() -> None:
    async with _codex() as codex:
        await codex.report(_started(), *_message("On it"))
        await codex.until(RunStartedEvent)
        codex.thread.turn_events = [_started("u"), *_message("a", "u"), _completed("u")]
        prompt = asyncio.create_task(codex.agent.run("go"))
        await asyncio.sleep(0.05)
        assert codex.thread.prompts == []
        await codex.report(_completed())
        async with asyncio.timeout(5):
            assert (await prompt).content == "a"


async def test_a_prompt_codex_puts_into_it() -> None:
    """Codex starts a turn just as we do: one turn with one ID, shown as the prompt's."""
    async with _codex() as codex:
        agent = codex.agent

        async def merged(prompt: Any, **kwargs: Any) -> AsyncIterator[Any]:
            await codex.report(_started(), *_message("On it"))
            await agent._thread_events_handled()
            assert agent._own_turns.get("t") is not None
            for event in [*_user("go"), *_message("Sure"), _completed()]:
                yield event

        codex.thread.turn_stream = merged  # type: ignore[method-assign]  # ty:ignore[invalid-assignment]
        async with asyncio.timeout(5):
            events = [event async for event in agent.run_stream("go")]
        assert events[-1].message.content.split() == ["On", "it", "Sure"]
        assert codex.seen == []
        assert codex.thread.interrupted == []
        assert not agent.runtime(None).running


async def test_a_lost_connection_ends_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentpool.agents.codex_agent.own_turns.CONNECTION_CHECK_SECONDS", 0.02)
    async with _codex() as codex:
        await codex.report(_started(), *_message("On it"))
        await codex.until(RunStartedEvent)
        codex.dispatch.closed_error = TransportClosedError("gone")
        await codex.until(StreamCompleteEvent)
        assert not codex.agent.runtime(None).running


async def test_one_cut_off_still_ends() -> None:
    async with _codex() as codex:
        await codex.report(_started(), *_message("On it"))
        await codex.until(PartDeltaEvent)
        await codex.agent._own_turns.clear()
        assert isinstance(codex.events[-1], StreamCompleteEvent)
        assert not codex.agent.runtime(None).running


async def test_staged_content_waits_for_the_next_prompt() -> None:
    async with _codex() as codex:
        codex.agent.staged_content.add_text("for the prompt")
        await codex.report(_started(), *_message("On it"), _completed())
        await codex.until(StreamCompleteEvent)
        async with asyncio.timeout(5):
            while codex.agent.runtime(None).running:
                await asyncio.sleep(0.01)
        codex.thread.turn_events = [_started("u"), *_message("a", "u"), _completed("u")]
        await codex.agent.run("go")
        assert "for the prompt" in str(codex.thread.prompts)


async def test_settings_apply_to_its_turns() -> None:
    async with _codex() as codex:
        await codex.agent.set_mode("read-only", category_id="sandbox")
        method, params = codex.settings[-1]
        assert method == "thread/settings/update"
        assert params.sandbox_policy == to_sandbox_policy("read-only")
        assert params.approval_policy == codex.agent._approval_policy


async def test_a_call() -> None:
    async with _codex() as codex:
        call = await codex.agent.start_realtime("offer")
        assert call.answer == "answer to offer"
        assert codex.settings  # Turns started in the call follow the session's settings
        for method, params in [
            ("thread/realtime/transcript/delta", {"role": "user", "delta": "Hel"}),
            ("thread/realtime/transcript/done", {"role": "user", "text": "Hello"}),
            ("thread/realtime/error", {"message": "limit"}),
            ("thread/realtime/closed", {"reason": "done"}),
        ]:
            codex.say(_event(method, **params))
        assert [event async for event in call.events()] == [
            RealtimeTranscript(role="user", text="Hel"),
            RealtimeTranscript(role="user", text="Hello", final=True),
            RealtimeFailure(message="limit"),
            RealtimeClosed(reason="done"),
        ]
        await call.stop()
        assert codex.realtime_queues == {}


async def test_hanging_up() -> None:
    """At once, also while someone reads the events and Codex has more to say."""
    async with _codex() as codex:
        call = await codex.agent.start_realtime("offer")
        done = _event("thread/realtime/transcript/done", role="assistant", text="Bye")
        codex.last_words = [done, *codex.last_words]

        async def read() -> list[Any]:
            return [event async for event in call.events()]

        reader = asyncio.create_task(read())
        await asyncio.sleep(0)
        async with asyncio.timeout(5):  # Less than codexed waits for the confirmation
            await call.stop()
            assert await reader == [
                RealtimeTranscript(role="assistant", text="Bye", final=True),
                RealtimeClosed(reason="requested"),
            ]
        assert codex.realtime_queues == {}


async def test_a_call_that_ends_without_word() -> None:
    async with _codex() as codex:
        call = await codex.agent.start_realtime("offer")
        codex.say(None)  # The connection to the app-server ended
        assert [event async for event in call.events()] == [RealtimeClosed()]


async def test_the_rest_of_a_call_is_only_noted_down() -> None:
    """Codex keeps it for the model, as a turn without an answer."""
    async with _codex() as codex:
        await codex.report(_started(), *_user(TAIL), _completed())
        await codex.agent._thread_events_handled()
        assert not [e for e in codex.seen if e.own_turn]
        assert not codex.agent.runtime(None).running


def test_stored_turns() -> None:
    def turn(name: str, *events: Any) -> Turn:
        items = [e.params.item for e in events if isinstance(e, ItemCompletedEvent)]
        return Turn(id=name, items=items, status="completed")

    turns = [
        turn("goal", *_message("On it")),
        turn("spoken", *_user(SPOKEN), *_message("Four")),
        turn("tail", *_user(TAIL)),
    ]
    messages = turns_to_chat_messages(turns, "t")
    assert [(m.message_id, m.content) for m in messages] == [
        ("goal-assistant", "On it"),
        ("spoken-user", ["Count <files> & dirs"]),
        ("spoken-assistant", "Four"),
    ]


def test_spoken_requests() -> None:
    assert spoken_request(TAIL) == ""
    assert spoken_request(SPOKEN) == "Count <files> & dirs"
    assert spoken_request("<realtime_delegation> is a tag") is None
    assert spoken_request(f"Explain: {SPOKEN}") is None
