"""Turns Claude Code starts itself (after a background task), run as the session's."""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from clawd_code_sdk.models import Usage, message_adapter
import pytest

from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.agents.claude_code_agent.cli_process import CliProcess
from agentpool.agents.claude_code_agent.idle_watch import IdleWatcher
from agentpool.agents.events import RunStartedEvent, StreamCompleteEvent
from agentpool.hooks import AgentHooks
from agentpool.turns import TurnCancelled, TurnCompleted
from tests.agents.claude_code_agent.test_idle_watch import (
    NOTIFICATION,
    TIMEOUT,
    FakeClient,
    _frame,
    _state,
    _text,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable

    from clawd_code_sdk import Message

    from agentpool.agents.base_agent import BaseAgent


pytestmark = pytest.mark.timeout(30)

RUNNING, IDLE = _state("running"), _state("idle")


def _result(*answered: str) -> Message:
    message: Message = message_adapter.validate_python({
        "type": "result",
        "subtype": "success",
        "uuid": "r",
        "session_id": "s",
        "duration_ms": 1,
        "duration_api_ms": 1,
        "is_error": False,
        "num_turns": 1,
        "total_cost_usd": 0,
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "stop_reason": "end_turn",
        "result": "",
        "user_message_uuids": list(answered) or None,
    })
    return message


class _Client(FakeClient):
    """Also takes prompts, which it answers with their text."""

    def __init__(self) -> None:
        super().__init__()
        self.query_usage = Usage(input_tokens=100, output_tokens=100)  # Of the last query
        self.query_cost = 1.0
        self.prompts: list[str] = []
        self.steered: list[str] = []
        self.interrupt = AsyncMock()

    def say(self, *messages: Message) -> None:
        for message in messages:
            self.queue.put_nowait(message)

    async def receive_response(self) -> AsyncIterator[Message]:
        async for message in self.receive_messages():
            yield message
            if message is IDLE:
                return

    async def query(self, *prompts: Any, uuid: str) -> None:
        self.prompts.append(str(prompts))
        self.say(RUNNING, *_text("answer"), _result(uuid), IDLE)

    async def steer(self, message: str, *, priority: str) -> str:
        self.steered.append(message)
        return "steered"


class _Claude:
    def __init__(self, **options: Any) -> None:
        self.agent = ClaudeCodeAgent(name="cc", enable_logging=False, **options)
        self.client = _Client()
        self.watcher = IdleWatcher(self.agent)
        process = CliProcess("", idle_watch=self.watcher)
        process.client = self.client  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
        self.agent._processes[""] = process
        self.seen: list[BaseAgent.BackgroundEvent] = []
        self.agent.background_event.connect(self._on_background)

    async def _on_background(self, background: BaseAgent.BackgroundEvent) -> None:
        self.seen.append(background)

    def own(self, kind: type) -> list[Any]:
        """Events of this kind from turns that ran as the session's."""
        return [b.event for b in self.seen if b.own_turn and isinstance(b.event, kind)]

    def shown(self, kind: type) -> list[Any]:
        """Events of this kind from beside the session's turns."""
        return [b.event for b in self.seen if not b.own_turn and isinstance(b.event, kind)]


@asynccontextmanager
async def _claude(**options: Any) -> AsyncGenerator[_Claude]:
    claude = _Claude(**options)
    claude.watcher.start(claude.client)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    async with asyncio.timeout(TIMEOUT):
        yield claude
        await claude.watcher.cancel_own_turn()
        claude.watcher._set_idle()
        await claude.watcher.stop()


async def _until(condition: Callable[[], Any]) -> None:
    while not condition():
        await asyncio.sleep(0.005)


async def test_it_runs_as_a_turn_of_the_session() -> None:
    async with _claude() as claude:
        agent = claude.agent
        claude.client.say(NOTIFICATION, RUNNING, *_text("The build is done."))
        await _until(lambda: claude.own(RunStartedEvent))
        assert agent.runtime().running
        await _until(lambda: agent._tool_bridge.context() is not None)  # Approvals are asked
        claude.client.say(_result(), IDLE)
        await _until(lambda: claude.own(StreamCompleteEvent))
        [complete] = claude.own(StreamCompleteEvent)
        assert complete.message.content == "The build is done."
        assert isinstance(complete.turn.outcome, TurnCompleted)
        assert complete.message.usage.input_tokens < 100  # Not the last query's as well
        assert claude.shown(RunStartedEvent) == []
        await _until(lambda: not agent.runtime().running and not claude.watcher.busy)
        assert agent.conversation.chat_messages[-1].content == "The build is done."

        # The next one, and then a prompt
        claude.client.say(NOTIFICATION, RUNNING, *_text("Again."), _result(), IDLE)
        await _until(lambda: len(claude.own(StreamCompleteEvent)) == 2)
        assert (await agent.run("hi")).content == "answer"


async def test_a_message_goes_into_it() -> None:
    async with _claude() as claude:
        claude.client.say(NOTIFICATION, RUNNING, *_text("One. "))
        await _until(lambda: claude.agent._steering is not None)
        await claude.agent.steer("and two")
        assert claude.client.steered == ["and two"]
        claude.client.say(_result())  # Answers nobody: the message is still open
        await asyncio.sleep(0.05)
        assert claude.own(StreamCompleteEvent) == []
        claude.client.say(*_text("Two."), _result("steered"), IDLE)
        await _until(lambda: claude.own(StreamCompleteEvent))
        assert claude.own(StreamCompleteEvent)[0].message.content == "One. Two."


async def test_it_can_be_interrupted() -> None:
    async with _claude() as claude:
        claude.client.say(NOTIFICATION, RUNNING, *_text("Working"))
        await _until(lambda: claude.agent._steering is not None)
        await claude.agent.interrupt()
        claude.client.interrupt.assert_awaited()
        claude.client.say(_result(), IDLE)
        await _until(lambda: claude.own(StreamCompleteEvent))
        assert isinstance(claude.own(StreamCompleteEvent)[0].turn.outcome, TurnCancelled)


async def test_a_run_that_waits_answers_for_it() -> None:
    """The prompt came between the task's end and the turn."""
    async with _claude() as claude:
        claude.client.say(NOTIFICATION)
        await _until(lambda: claude.watcher.busy)
        run = asyncio.create_task(claude.agent.run("hi"))
        await _until(lambda: claude.agent._tool_bridge.context() is not None)
        claude.client.say(RUNNING, *_text("Done."))
        await _until(lambda: claude.shown(RunStartedEvent))
        assert claude.agent._tool_bridge.context() is not None
        assert claude.client.prompts == []
        claude.client.say(IDLE)
        assert (await run).content == "answer"
        assert claude.shown(StreamCompleteEvent)[0].message.content == "Done."
        assert claude.own(RunStartedEvent) == []


async def test_a_run_that_is_first_does_not_wait_for_its_run() -> None:
    """A run got the session just before, and waits for the CLI: the turn is only shown."""
    async with _claude() as claude:
        async with claude.agent.runtime().no_turn():
            claude.client.say(NOTIFICATION, RUNNING, *_text("Done."))
            await _until(lambda: claude.agent.runtime().waiting)
            stopping = asyncio.create_task(claude.watcher.stop())
            await _until(lambda: claude.shown(RunStartedEvent))
            claude.client.say(IDLE)
            await stopping
        await asyncio.sleep(0.05)
        assert claude.shown(StreamCompleteEvent)[0].message.content == "Done."
        assert [b for b in claude.seen if b.own_turn] == []  # And no empty turn afterwards
        assert not claude.agent.runtime().running


async def test_one_that_may_not_run_is_shown() -> None:
    hooks = AgentHooks()
    hooks.run_pre_run_hooks = AsyncMock(return_value={"decision": "deny"})  # type: ignore[method-assign]  # ty:ignore[invalid-assignment]
    hooks.pre_run = [AsyncMock()]
    async with _claude(hooks=hooks) as claude:
        claude.client.say(NOTIFICATION, RUNNING, *_text("Done."), _result(), IDLE)
        await _until(lambda: claude.shown(StreamCompleteEvent))
        assert claude.shown(StreamCompleteEvent)[0].message.content == "Done."
        assert not claude.watcher.busy


async def test_what_a_background_subagent_does_is_no_turn() -> None:
    async with _claude() as claude:
        message = {"role": "user", "content": "find it"}
        claude.client.say(
            RUNNING, _frame({"type": "user", "parent_tool_use_id": "agent", "message": message})
        )
        await asyncio.sleep(0.05)
        assert claude.own(RunStartedEvent) == []
        assert claude.shown(RunStartedEvent) == []
        assert claude.watcher.busy
