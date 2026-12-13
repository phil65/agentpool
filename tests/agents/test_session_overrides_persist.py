"""Settings of a session survive a restart: picker values and its tool decisions.

Agents with ``concurrent_sessions`` keep a session's config option values on it
(``SessionOverrides``). They used to stay in memory only: nothing wrote them into the stored
session record, so a session restored from storage came back with the agent's defaults.
(The ACP node's are covered in ``acp_agent/test_config_defaults.py``.)
"""

from typing import TYPE_CHECKING, Any

from pydantic_ai import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
import pytest

from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.agents.codex_agent import CodexAgent
from agentpool.agents.native_agent import Agent
from agentpool.agents.t3_agent import T3Agent
from agentpool.sessions import SessionRegistry
from agentpool.storage import StorageManager
from agentpool.tools import FunctionTool
from agentpool.tools.decisions import Approve, Deny
from agentpool.ui.mock_provider import MockInputProvider
from agentpool_config.storage import SQLStorageConfig, StorageConfig


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.tools.decisions import ToolDecision


def _storage(db: Path) -> StorageManager:
    url = f"sqlite+aiosqlite:///{db}"
    return StorageManager(StorageConfig(providers=[SQLStorageConfig(url=url)]))


BACKENDS: list[Any] = [
    pytest.param(lambda: Agent(name="node", model="test"), {"mode": "never"}, id="native"),
    pytest.param(
        lambda: ClaudeCodeAgent(name="node"),
        {"mode": "plan", "thought_level": "xhigh"},
        id="claude_code",
    ),
    pytest.param(
        lambda: CodexAgent(name="node"),
        {"sandbox": "read-only", "thought_level": "high", "personality": "friendly"},
        id="codex",
    ),
    pytest.param(
        lambda: T3Agent(name="node", project="/work/proj"),
        {"mode": "approval-required", "interaction": "plan"},
        id="t3",
    ),
]


async def _current(agent: BaseAgent[Any, Any]) -> dict[str, str]:
    return {m.id: m.current_mode_id for m in await agent.get_modes()}


@pytest.mark.parametrize(("make", "picks"), BACKENDS)
async def test_picker_values_survive_a_restart(
    tmp_path: Path, make: Callable[[], BaseAgent[Any, Any]], picks: dict[str, str]
) -> None:
    db = tmp_path / "history.db"
    async with _storage(db) as storage:
        agent = make()
        agent._storage = storage  # Normally the pool's
        defaults = await _current(agent)
        assert all(defaults[k] != v for k, v in picks.items())  # A real change
        session = SessionRegistry(storage).create("node")
        await storage.save_session(session.data)  # As a server does when it opens one
        with agent.use_session(session):
            for category, value in picks.items():
                await agent.set_mode(value, category_id=category)
        session_id = session.session_id

    async with _storage(db) as storage:  # A restart: new storage, registry and agent
        agent = make()
        agent._storage = storage
        restored = await SessionRegistry(storage).open(session_id, "node")
        with agent.use_session(restored):
            current = await _current(agent)
        assert {k: current[k] for k in picks} == picks
        assert await _current(agent) == defaults  # The agent's own stay as they were


async def test_values_picked_before_the_first_turn_are_stored_with_it(tmp_path: Path) -> None:
    """A session not stored yet keeps them in memory; its first turn stores them."""
    db = tmp_path / "history.db"
    async with _storage(db) as storage:
        agent = Agent(name="node", model=TestModel(custom_output_text="ok"))
        agent._storage = storage
        session = SessionRegistry(storage).create("node")
        with agent.use_session(session):
            await agent.set_mode("never", category_id="mode")
        assert await storage.load_session(session.session_id) is None
        await agent.run("hi", session=session)
        session_id = session.session_id

    async with _storage(db) as storage:
        agent = Agent(name="node", model=TestModel(custom_output_text="ok"))
        restored = await SessionRegistry(storage).open(session_id, "node")
        assert restored.overrides.modes == {"mode": "never"}
        with agent.use_session(restored):
            assert agent.tool_confirmation_mode == "never"


def _new_prompt(messages: list[ModelMessage]) -> bool:
    last = messages[-1]
    return isinstance(last, ModelRequest) and any(isinstance(p, UserPromptPart) for p in last.parts)


def _asks_for_cleanup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Calls ``delete_files`` for each new user prompt, then answers."""
    if _new_prompt(messages):
        return ModelResponse(parts=[ToolCallPart("delete_files", {"pattern": "a"})])
    return ModelResponse(parts=[TextPart("done")])


async def _streams_cleanup(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    if _new_prompt(messages):
        yield {0: DeltaToolCall(name="delete_files", json_args='{"pattern": "a"}')}
    else:
        yield "done"


def _cleaner(decision: ToolDecision, calls: list[str]) -> tuple[Agent, MockInputProvider]:
    def delete_files(pattern: str) -> str:
        """Delete the files matching a pattern."""
        calls.append(pattern)
        return f"deleted {pattern}"

    provider = MockInputProvider(tool_confirmation=decision)
    agent = Agent(
        "node",
        model=FunctionModel(_asks_for_cleanup, stream_function=_streams_cleanup),
        input_provider=provider,
    )
    agent.tools.register_tool(FunctionTool.from_callable(delete_files, requires_confirmation=True))
    return agent, provider


async def test_tool_decisions_for_the_session_survive_a_restart(tmp_path: Path) -> None:
    db = tmp_path / "history.db"
    calls: list[str] = []
    async with _storage(db) as storage:
        agent, provider = _cleaner(Approve(scope="session"), calls)
        agent._storage = storage
        session = SessionRegistry(storage).create("node")
        await agent.run("clean up", session=session)
        assert len(provider.calls) == 1
        session_id = session.session_id

    async with _storage(db) as storage:  # A restart; this provider would deny
        agent, provider = _cleaner(Deny(), calls)
        agent._storage = storage
        restored = await SessionRegistry(storage).open(session_id, "node")
        assert restored.overrides.tool_decisions == {"delete_files": "approve"}
        await agent.run("and again", session=restored)
    assert provider.calls == []  # The session's decision answered
    assert calls == ["a", "a"]
