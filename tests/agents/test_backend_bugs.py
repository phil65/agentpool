"""External agent backends: Claude Code, ACP, Codex, AG-UI (#74)."""

from dataclasses import dataclass
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest

from agentpool import AgentPool, AgentsManifest
from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.agui_agent.helpers import sse_data
from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.agents.events import ToolCallProgressEvent
from agentpool.agents.events.infer_info import derive_rich_tool_info
from agentpool.agents.runtime import activate
from agentpool.sessions import Session
from agentpool_config.storage import SQLStorageConfig, StorageConfig


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@dataclass
class _Forked:
    session_id: str


async def test_a_claude_code_fork_is_linked_to_its_cli_session_in_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#74.1: the fork's CLI session goes to the pool's storage (load_session reads it)."""
    import clawd_code_sdk

    monkeypatch.setattr(clawd_code_sdk, "fork_session", lambda *a, **k: _Forked("cli-2"))
    storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        agent = ClaudeCodeAgent(name="cc", agent_pool=pool)
        agent._sdk_session_id = "cli-1"

        forked = await agent.fork_session()

        stored = await pool.storage.load_session(forked.session_id)
    assert stored is not None
    assert stored.sdk_session_id == "cli-2"


async def test_steering_with_interrupt_respects_the_sessions_open_prompts() -> None:
    """#74.2: a question open in the steered session keeps the interrupt to ``next``."""
    agent = ClaudeCodeAgent(name="cc")
    session = Session.create(agent.name)
    runtime = agent.runtime(session)
    steering = Mock(closed=False, send=AsyncMock())
    with activate(agent, runtime):
        agent._steering = steering
        agent._open_user_inputs = 1

    await agent.steer("stop", interrupt=True, session_id=session.session_id)

    steering.send.assert_awaited_once_with("stop", priority="next")


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("Grep", {"pattern": "foo", "path": None}),
        ("Task", {"prompt": "hi", "description": None}),
        ("mcp__srv__search", {"path": ["a", "b"]}),
        ("mcp__srv__read", {"path": "x", "limit": "10"}),
        ("Write", {"file_path": "a.py", "content": None}),
        ("NotebookEdit", {"notebook_path": 3}),
    ],
)
def test_odd_tool_arguments_still_give_tool_info(name: str, arguments: dict[str, Any]) -> None:
    """#74.3: arguments of unexpected types are ignored instead of failing an assert."""
    info = derive_rich_tool_info(name, arguments)
    assert info.title


async def test_a_failed_acp_load_keeps_the_session_it_had() -> None:
    """#74.4: the session acting stays on its ACP session after a failed load."""
    agent = ACPAgent(name="acp", command="true")
    agent._connection = AsyncMock()
    agent._connection.resume_session.side_effect = RuntimeError("Session not found")
    agent._open_state("ses_good")

    assert await agent.load_session("ses_bad") is None

    assert agent._sdk_session_id == "ses_good"
    assert "ses_bad" not in agent._states
    assert "ses_good" in agent._states


def test_acp_sessions_hold_back_their_own_tool_progress() -> None:
    """#74.5: one session ending its turn doesn't take another's held progress."""
    agent = ACPAgent(name="acp", command="true")
    first, second = agent._open_state("ses_1"), agent._open_state("ses_2")
    progress = ToolCallProgressEvent(tool_call_id="call_b", items=[])

    assert second.tool_event_order.feed(progress) == []
    assert first.tool_event_order.flush() == []
    assert second.tool_event_order.flush() == [progress]


async def test_codex_lists_the_threads_of_the_directory_asked_for() -> None:
    """#74.6: the cwd filter uses the cwd passed (and none without one)."""
    from codexed.models import Thread

    from agentpool.agents.codex_agent import CodexAgent

    agent = CodexAgent(name="codex", env="/mine")

    def thread(thread_id: str, cwd: str) -> Thread:
        return Thread.model_construct(id=thread_id, cwd=cwd, created_at=0, preview="")

    client = AsyncMock()
    client.thread_list.return_value = Mock(data=[thread("t1", "/other"), thread("t2", "/mine")])
    agent._client = client

    other = await agent.list_sessions(cwd="/other")
    every = await agent.list_sessions()

    assert [s.session_id for s in other] == ["t1"]
    assert [s.session_id for s in every] == ["t1", "t2"]


async def test_codex_sums_the_usage_of_a_turns_model_requests() -> None:
    """#74.7: a multi-step turn reports all its requests' tokens, not the last one's."""
    from codexed.models import ThreadTokenUsageUpdatedEvent

    from agentpool.agents.codex_agent.stream_adapter import CodexStreamedResponse

    def update(total: int, input_tokens: int, output_tokens: int) -> Any:
        last = {
            "inputTokens": input_tokens,
            "outputTokens": output_tokens,
            "cachedInputTokens": 0,
            "reasoningOutputTokens": 0,
            "totalTokens": input_tokens + output_tokens,
        }
        return ThreadTokenUsageUpdatedEvent.model_validate({
            "method": "thread/tokenUsage/updated",
            "params": {
                "threadId": "t",
                "turnId": "u",
                "tokenUsage": {"last": last, "total": {**last, "totalTokens": total}},
            },
        })

    async def stream() -> AsyncIterator[Any]:
        yield update(110, 100, 10)
        yield update(280, 150, 20)
        yield update(280, 150, 20)  # Repeated: no new request

    response = CodexStreamedResponse(provider_name="codex", stream=stream(), _model_name="gpt")
    [_ async for _ in response]

    assert response.turn_usage is not None
    assert (response.turn_usage.input_tokens, response.turn_usage.output_tokens) == (250, 30)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
async def test_agui_events_are_parsed_with_any_line_ending(newline: str) -> None:
    """#74.8: CRLF-framed SSE (sse-starlette, proxies) yields its events."""
    payload = f'data: {{"type":"RUN_STARTED","threadId":"t1","runId":"r1"}}{newline}{newline}'

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=payload.encode())

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        response = await client.get("http://agui.test/")
        events = [json.loads(data) async for data in sse_data(response)]

    assert [event["type"] for event in events] == ["RUN_STARTED"]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
async def test_sse_lines_split_across_chunks(newline: str) -> None:
    """A line ending split between chunks (CR | LF) ends one line, not two."""
    from agentpool.agents.agui_agent.helpers import _sse_lines

    text = f"data: a{newline}{newline}data: b{newline}"

    async def one_char_chunks() -> AsyncIterator[str]:
        for char in text:
            yield char

    assert [line async for line in _sse_lines(one_char_chunks())] == ["data: a", "", "data: b"]
