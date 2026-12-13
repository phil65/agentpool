"""Idle ACP sessions of tasks are closed beyond a limit, and resumed when continued."""

import asyncio
from contextlib import asynccontextmanager
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp.schema.v2 import (
    BackgroundTerminal,
    CloseSessionResponse,
    IdleStateSessionUpdate,
    NewSessionResponse,
    PromptResponse,
    ResumeSessionResponse,
    UpdateSessionNotification,
)
from anyio.abc import ByteReceiveStream
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentContext, AgentPool
from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.acp_agent.client_handler import ACPClientHandler
from agentpool.agents.acp_agent.session_closing import InitializeTap
from agentpool.models.acp_agents import ACPAgentConfig
from agentpool.tools.base import FunctionTool
from agentpool_config.workers import AgentWorkerConfig
from agentpool_toolsets.builtin.subagent_tools import SubagentTools
from agentpool_toolsets.builtin.workers import WorkersTools


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

pytestmark = pytest.mark.timeout(30)


class _Connection:
    """An ACP connection whose agent answers each prompt by going idle."""

    def __init__(self, agent: ACPAgent[Any]) -> None:
        self.handler = ACPClientHandler(agent)
        self.calls: list[tuple[str, str]] = []
        self.background: set[str] = set()
        """Sessions whose agent reports background work when it goes idle."""
        self.held: dict[str, asyncio.Event] = {}
        """Closing these sessions waits for the event."""
        self.resuming: asyncio.Event | None = None
        """Resuming a session waits for it."""
        self.answering: asyncio.Event | None = None
        """Turns end once it is set."""
        self._count = 0
        self._tasks: set[asyncio.Task[None]] = set()
        self.close = AsyncMock()

    def named(self, name: str) -> list[str]:
        return [session_id for call, session_id in self.calls if call == name]

    async def new_session(self, request: Any) -> NewSessionResponse:
        self._count += 1
        self.calls.append(("new", session_id := f"acp-{self._count}"))
        return NewSessionResponse(session_id=session_id)

    async def resume_session(self, request: Any) -> ResumeSessionResponse:
        self.calls.append(("resume", request.session_id))
        if self.resuming is not None:
            await self.resuming.wait()
        return ResumeSessionResponse()

    async def close_session(self, request: Any) -> CloseSessionResponse:
        self.calls.append(("close", request.session_id))
        if (event := self.held.get(request.session_id)) is not None:
            await event.wait()
            self.calls.append(("closed", request.session_id))
        return CloseSessionResponse()

    async def prompt(self, request: Any, **_: Any) -> PromptResponse:
        self.calls.append(("prompt", request.session_id))
        task = asyncio.create_task(self.idle(request.session_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return PromptResponse(message_id="u1")

    async def idle(self, session_id: str) -> None:
        if self.answering is not None:
            await self.answering.wait()
        work = [BackgroundTerminal(terminal_id="t")] if session_id in self.background else []
        update = IdleStateSessionUpdate(stop_reason="end_turn", background=work)
        await self.handler.session_update(
            UpdateSessionNotification(session_id=session_id, update=update)
        )


@asynccontextmanager
async def _pool(
    limit: int, *, reopens: bool = True
) -> AsyncGenerator[tuple[ACPAgent[Any], _Connection, AgentContext[Any]]]:
    async with AgentPool() as pool:
        agent = ACPAgent[Any](
            command="true", name="nested", agent_pool=pool, max_task_sessions=limit
        )
        connection = _Connection(agent)
        agent._connection = connection  # type: ignore[assignment]
        agent._reopens_sessions = reopens
        pool.register("nested", agent)
        boss = Agent(name="boss", model=TestModel())
        await pool.add_agent(boss)
        yield agent, connection, boss.get_context()
        await agent._cleanup()


async def _task(ctx: AgentContext[Any], session_id: str | None = None) -> str:
    """Run a task on the ACP agent; returns its session ID."""
    result = await SubagentTools().task(ctx, "nested", "do it", "Work", session_id=session_id)
    await asyncio.sleep(0.02)  # Sessions close in the background
    return result.split("Session ID: ")[1].split(" ")[0]


async def test_the_oldest_idle_task_sessions_close_and_resume_when_continued() -> None:
    async with _pool(2) as (agent, connection, ctx):
        first = await _task(ctx)
        await _task(ctx)
        assert connection.named("close") == []
        await _task(ctx)
        assert connection.named("close") == ["acp-1"]
        assert set(agent._states) == {"acp-2", "acp-3"}
        assert await _task(ctx, first) == first
        assert connection.named("resume") == ["acp-1"]
        assert connection.named("prompt")[-1] == "acp-1"
        assert connection.named("close") == ["acp-1", "acp-2"]  # Now the oldest
        assert len(connection.named("new")) == 3


async def test_sessions_that_are_not_a_tasks_stay_open() -> None:
    """The default one, and those a server runs for its client."""
    async with _pool(1) as (agent, connection, ctx):
        assert ctx.pool is not None
        await agent.run("default")
        await agent.run("client's", session=ctx.pool.sessions.create("nested"))
        await _task(ctx)
        await _task(ctx)
        assert connection.named("close") == ["acp-3"]


async def test_a_session_with_background_work_stays_open_until_it_is_done() -> None:
    async with _pool(1) as (_agent, connection, ctx):
        connection.background = {"acp-1"}
        await _task(ctx)
        await _task(ctx)
        assert connection.named("close") == ["acp-2"]  # Though acp-1 is older
        connection.background.clear()
        await connection.idle("acp-1")
        await _task(ctx)
        assert connection.named("close") == ["acp-2", "acp-1"]


async def test_agents_that_cannot_resume_keep_their_sessions() -> None:
    async with _pool(1, reopens=False) as (_agent, connection, ctx):
        session_id = await _task(ctx)
        await _task(ctx)
        await _task(ctx, session_id)
        assert connection.named("close") == connection.named("resume") == []


async def test_a_session_continued_while_it_closes_resumes_after_that() -> None:
    async with _pool(1) as (_agent, connection, ctx):
        connection.held["acp-1"] = closing = asyncio.Event()
        session_id = await _task(ctx)
        await _task(ctx)
        again = asyncio.create_task(_task(ctx, session_id))
        await asyncio.sleep(0.05)
        assert connection.named("resume") == []
        closing.set()
        await again
        calls = [call for call, session in connection.calls if session == "acp-1"]
        assert calls == ["new", "prompt", "close", "closed", "resume", "prompt"]


async def test_tasks_ending_together_leave_no_more_than_the_limit_open() -> None:
    """Each is still ending its run when the others' turns end."""
    async with _pool(2) as (agent, connection, ctx):
        connection.answering = asyncio.Event()
        tasks = [asyncio.create_task(_task(ctx)) for _ in range(6)]
        async with asyncio.timeout(5):
            while len(connection.named("prompt")) < 6:
                await asyncio.sleep(0.01)
        connection.answering.set()
        await asyncio.gather(*tasks)
        await asyncio.sleep(0.05)
        assert len(agent._states) == 2
        assert len(connection.named("close")) == 4


async def test_a_session_is_not_closed_while_it_is_loaded_outside_a_turn() -> None:
    """A server loads the session a client opens before its first prompt."""
    async with _pool(1) as (agent, connection, ctx):
        assert ctx.pool is not None
        session_id = await _task(ctx)
        await _task(ctx)
        assert connection.named("close") == ["acp-1"]
        connection.resuming = asyncio.Event()
        with agent.use_session(ctx.pool.sessions.get(session_id)):
            loading = asyncio.create_task(agent._load_acp_session("acp-1", replay=False))
        await asyncio.sleep(0.02)
        await _task(ctx)
        assert connection.named("close").count("acp-1") == 1  # Others, but not the one loading
        connection.resuming.set()
        await loading
        assert "acp-1" in agent._states


async def test_loading_a_session_outside_a_turn_waits_until_it_is_closed() -> None:
    async with _pool(1) as (agent, connection, ctx):
        assert ctx.pool is not None
        connection.held["acp-1"] = closing = asyncio.Event()
        session_id = await _task(ctx)
        await _task(ctx)
        with agent.use_session(ctx.pool.sessions.get(session_id)):
            loading = asyncio.create_task(agent._load_acp_session("acp-1", replay=False))
        await asyncio.sleep(0.02)
        assert connection.named("resume") == []
        closing.set()
        await loading
        assert connection.named("resume") == ["acp-1"]


async def test_a_session_under_two_ids_counts_once() -> None:
    """A turn without history runs in a fork, whose updates go to the session's state."""
    async with _pool(2) as (agent, connection, ctx):
        await _task(ctx)
        agent._states["acp-fork"] = agent._states["acp-1"]
        await _task(ctx)
        assert connection.named("close") == []


async def test_a_failed_close_is_not_the_tasks_problem() -> None:
    async with _pool(1) as (agent, connection, ctx):
        connection.close_session = AsyncMock(side_effect=RuntimeError("gone"))  # type: ignore[method-assign]
        session_id = await _task(ctx)
        await _task(ctx)
        connection.close_session.assert_awaited_once()
        assert await _task(ctx, session_id) == session_id
        assert agent._closing == {}


async def test_sessions_of_finished_worker_calls_close_whatever_the_limit() -> None:
    """Nothing continues them."""
    async with _pool(8) as (agent, connection, ctx):
        [tool] = await WorkersTools([AgentWorkerConfig(name="nested")]).get_tools()
        assert isinstance(tool, FunctionTool)
        for _ in range(3):
            await tool.fn(ctx, "do it")
            await asyncio.sleep(0.02)
        assert connection.named("close") == ["acp-1", "acp-2", "acp-3"]
        assert agent._states == {}


class _Chunks(ByteReceiveStream):
    def __init__(self, data: bytes, size: int) -> None:
        self.chunks = [data[i : i + size] for i in range(0, len(data), size)]

    async def receive(self, max_bytes: int = 65536) -> bytes:
        return self.chunks.pop(0)

    async def aclose(self) -> None: ...


_V2 = {"protocolVersion": 2, "info": {"name": "a", "version": "1"}}
_LOAD = {"loadSession": True}
_CLOSE = {"sessionCapabilities": {"close": {}}}
_FLAGS = {"sessionCapabilities": {"close": True, "resume": True}}


@pytest.mark.parametrize(
    ("result", "reopens"),
    [
        (_V2, True),  # Part of v2
        ({"protocolVersion": 1}, False),
        ({"protocolVersion": 1, "agentCapabilities": _LOAD}, False),
        ({"protocolVersion": 1, "agentCapabilities": _CLOSE}, False),
        ({"protocolVersion": 1, "agentCapabilities": _LOAD | _CLOSE}, True),
        ({"protocolVersion": 1, "agentCapabilities": _FLAGS}, True),
        (
            {
                "protocolVersion": 1,
                "agentCapabilities": {"sessionCapabilities": {"close": {}, "resume": {}}},
            },
            True,
        ),
    ],
)
@pytest.mark.parametrize("size", [7, 10_000])
async def test_whether_an_agent_reopens_sessions_is_read_from_its_initialize_result(
    result: dict[str, Any], reopens: bool, size: int
) -> None:
    reply = json.dumps({"jsonrpc": "2.0", "id": 0, "result": result}).encode()
    mcp = b'{"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-03-26"}}\n'
    data = b"starting up...\n" + mcp + reply + b"\n" + b'{"jsonrpc": "2.0", "method": "x"}\n'
    tap = InitializeTap(_Chunks(data, size))
    received = b""
    while len(received) < len(data):
        received += await tap.receive()
    assert received == data  # Passed on unchanged
    assert tap.reopens_sessions is reopens


def test_the_limit_is_configurable() -> None:
    config = ACPAgentConfig(name="a", command="true", max_task_sessions=3)
    assert config.get_agent()._max_task_sessions == 3
    assert ACPAgentConfig(name="a", command="true").max_task_sessions == 8
