"""serve-mcp: optional `session` parameter starts or continues a node's session."""

import asyncio
import re
from typing import TYPE_CHECKING, Any, ClassVar

from fastmcp import Client
from fastmcp.exceptions import ToolError
from mcp import types
from pydantic import BaseModel, ConfigDict
from pydantic_ai import TextPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest, TeamRun
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.capabilities import AgentCapabilities
from agentpool.agents.events import StreamCompleteEvent
from agentpool.messaging import ChatMessage
from agentpool.sessions.models import SessionData
from agentpool.tools.base import FunctionTool
from agentpool_config.pool_server import MCPPoolServerConfig
from agentpool_config.storage import MemoryStorageConfig, StorageConfig
from agentpool_server.mcp_server.server import MCPServer


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastmcp.client.client import CallToolResult
    from pydantic_ai import ModelMessage, UserContent
    from tokonomics.model_discovery.model_info import ModelInfo

    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.messaging import MessageHistory
    from agentpool.ui.base import InputProvider


SESSION_LINE = re.compile(r"^session:\s*(\S+)$", re.MULTILINE)


def _all_text(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if isinstance(block, types.TextContent))


def _session_id(result: CallToolResult) -> str:
    match = SESSION_LINE.search(_all_text(result))
    assert match is not None, f"no session line in {_all_text(result)!r}"
    return match.group(1)


def _answer_text(result: CallToolResult) -> str:
    match result.content:
        case [types.TextContent(text=text), *_]:
            return text
        case _:
            raise AssertionError(f"no text content: {result}")


def _counting_model() -> FunctionModel:
    """Echo how many messages the model received, so history carry-over is visible."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield f"messages={len(messages)}"

    return FunctionModel(stream_function=stream)


class _StrictReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int


class _SerializedAgent(BaseAgent[None, str]):
    """Minimal non-concurrent agent (like AG-UI/OpenCode V2/Antigravity) for testing."""

    AGENT_TYPE: ClassVar = "native"
    CAPABILITIES: ClassVar[AgentCapabilities] = AgentCapabilities(concurrent_sessions=False)

    def __init__(self, name: str, *, delay: float = 0.0) -> None:
        super().__init__(name=name)
        self._delay = delay
        self._saved: dict[str, list[str]] = {}
        self._current_prompts: list[str] = []
        self.active = 0
        self.max_active = 0

    @property
    def model_name(self) -> str | None:
        return "serialized-test"

    async def set_model(self, model: str) -> None:
        pass

    async def _interrupt(self) -> None:
        pass

    async def get_available_models(self) -> list[ModelInfo] | None:
        return None

    async def start_new_session(self) -> None:
        await super().start_new_session()
        self._current_prompts = []

    async def list_sessions(
        self, *, cwd: str | None = None, limit: int | None = None
    ) -> list[SessionData]:
        return [SessionData(session_id=sid, agent_name=self.name) for sid in self._saved]

    async def load_session(self, session_id: str) -> SessionData | None:
        if session_id not in self._saved:
            return None
        self._current_prompts = list(self._saved[session_id])
        return SessionData(session_id=session_id, agent_name=self.name)

    async def _stream_events(
        self,
        prompts: list[UserContent],
        *,
        user_msg: ChatMessage[Any],
        message_history: MessageHistory,
        effective_parent_id: str | None,
        message_id: str | None = None,
        session_id: str | None = None,
        parent_id: str | None = None,
        input_provider: InputProvider | None = None,
        deps: None = None,
        store_history: bool = True,
    ) -> AsyncIterator[RichAgentStreamEvent[str]]:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self._delay:
                await asyncio.sleep(self._delay)
            text = " ".join(str(p) for p in prompts)
            self._current_prompts.append(text)
            sid = session_id or self.session_id or self.session.session_id
            self._saved[sid] = list(self._current_prompts)
            reply = "|".join(self._current_prompts)
            yield StreamCompleteEvent(
                message=ChatMessage(content=reply, role="assistant", name=self.name, session_id=sid)
            )
        finally:
            self.active -= 1


async def test_tool_schema_and_description_document_session() -> None:
    async with AgentPool() as pool:
        await pool.add_agent(Agent("helper", model=TestModel(custom_output_text="ok")))
        server = MCPServer(pool, MCPPoolServerConfig())
        await server._register_pool_tools()
        async with Client(server.fastmcp) as client:
            [tool] = await client.list_tools()

    assert tool.name == "ask_helper"
    assert tool.description is not None
    assert "session" in tool.description.lower()
    props = tool.input_schema["properties"]
    assert "prompt" in props
    assert "session" in props
    assert tool.input_schema["required"] == ["prompt"]
    assert "description" in props["session"]


async def test_session_starts_fresh_continues_and_resets_without_session() -> None:
    async with AgentPool() as pool:
        agent = Agent("helper", model=_counting_model())
        await pool.add_agent(agent)
        server = MCPServer(pool, MCPPoolServerConfig())
        await server._register_pool_tools()
        async with Client(server.fastmcp) as client:
            first = await client.call_tool("ask_helper", {"prompt": "first"})
            sid1 = _session_id(first)
            second = await client.call_tool("ask_helper", {"prompt": "second", "session": sid1})
            third = await client.call_tool("ask_helper", {"prompt": "fresh"})
            sid2 = _session_id(third)

        session1 = pool.sessions.get(sid1)
        session2 = pool.sessions.get(sid2)
        assert session1 is not None
        assert session2 is not None
        history1_len = len(session1.history.chat_messages)
        history2_len = len(session2.history.chat_messages)
        default_len = len(agent.conversation.chat_messages)

    assert _answer_text(first) == "messages=1"
    assert _answer_text(second) == "messages=3"
    assert _session_id(second) == sid1
    assert _answer_text(third) == "messages=1"
    assert sid2 != sid1
    assert history1_len == 4  # 2 user + 2 assistant
    assert history2_len == 2  # 1 user + 1 assistant
    assert default_len == 0  # Default session untouched


async def test_two_sessions_of_same_agent_do_not_share_history() -> None:
    async def echo_history(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        parts: list[str] = []
        for message in messages:
            for part in message.parts:
                if isinstance(part, TextPart):
                    parts.append(part.content)
                elif isinstance(part, UserPromptPart):
                    if isinstance(part.content, str):
                        parts.append(part.content)
                    else:
                        parts.extend(str(item) for item in part.content)
        yield ",".join(parts)

    async with AgentPool() as pool:
        await pool.add_agent(Agent("helper", model=FunctionModel(stream_function=echo_history)))
        server = MCPServer(pool, MCPPoolServerConfig())
        await server._register_pool_tools()
        async with Client(server.fastmcp) as client:
            a1 = await client.call_tool("ask_helper", {"prompt": "alpha-1"})
            b1 = await client.call_tool("ask_helper", {"prompt": "beta-1"})
            sid_a, sid_b = _session_id(a1), _session_id(b1)
            a2, b2 = await asyncio.gather(
                client.call_tool("ask_helper", {"prompt": "alpha-2", "session": sid_a}),
                client.call_tool("ask_helper", {"prompt": "beta-2", "session": sid_b}),
            )

    assert sid_a != sid_b
    assert "alpha-1" in _answer_text(a2)
    assert "alpha-2" in _answer_text(a2)
    assert "beta" not in _answer_text(a2)
    assert "beta-1" in _answer_text(b2)
    assert "beta-2" in _answer_text(b2)
    assert "alpha" not in _answer_text(b2)


async def test_unknown_or_other_agents_session_is_a_tool_error() -> None:
    async with AgentPool() as pool:
        await pool.add_agent(Agent("alpha", model=TestModel(custom_output_text="a")))
        await pool.add_agent(Agent("beta", model=TestModel(custom_output_text="b")))
        server = MCPServer(pool, MCPPoolServerConfig())
        await server._register_pool_tools()
        async with Client(server.fastmcp) as client:
            alpha_res = await client.call_tool("ask_alpha", {"prompt": "hi"})
            alpha_sid = _session_id(alpha_res)

            with pytest.raises(ToolError, match="no-such-session"):
                await client.call_tool("ask_alpha", {"prompt": "hi", "session": "no-such-session"})

            with pytest.raises(ToolError, match="Unknown session"):
                await client.call_tool("ask_alpha", {"prompt": "hi", "session": ""})

            with pytest.raises(ToolError, match=re.escape(alpha_sid)):
                await client.call_tool("ask_beta", {"prompt": "hi", "session": alpha_sid})


async def test_structured_output_keeps_schema_and_reports_session() -> None:
    async with AgentPool() as pool:
        await pool.add_agent(
            Agent(
                "typed",
                model=TestModel(custom_output_args={"count": 7}),
                output_type=_StrictReply,
            )
        )
        server = MCPServer(pool, MCPPoolServerConfig())
        await server._register_pool_tools()
        async with Client(server.fastmcp) as client:
            first = await client.call_tool("ask_typed", {"prompt": "count"})
            sid = _session_id(first)
            second = await client.call_tool("ask_typed", {"prompt": "again", "session": sid})

    assert first.structured_content == {"count": 7}
    assert (first.meta or {}).get("session") == sid
    assert _session_id(second) == sid
    assert second.structured_content == {"count": 7}


async def test_deferred_run_with_session_resumes_and_isolates_decisions() -> None:
    calls: list[str] = []
    asked: list[str] = []

    async def delete_files() -> str:
        """Delete files."""
        calls.append("deleted")
        return "deleted"

    async def handler(
        message: str, response_type: Any, params: types.ElicitRequestParams, context: Any
    ) -> types.ElicitResult:
        asked.append(message)
        return types.ElicitResult(action="accept", content={"decision": "allow_session"})

    async def call_tool_each_turn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if any(isinstance(p, ToolReturnPart) for p in messages[-1].parts):
            yield "done"
        else:
            yield {0: DeltaToolCall(name="delete_files", json_args="{}")}

    tool = FunctionTool.from_callable(delete_files, requires_confirmation=True)
    model = FunctionModel(stream_function=call_tool_each_turn)
    async with AgentPool() as pool:
        await pool.add_agent(Agent("cleaner", model=model, tools=[tool]))
        server = MCPServer(pool, MCPPoolServerConfig())
        await server._register_pool_tools()
        async with Client(server.fastmcp, mode="auto", elicitation_handler=handler) as client:
            first = await client.call_tool("ask_cleaner", {"prompt": "first"})
            sid1 = _session_id(first)
            # Continuing the same session reuses allow_session (does not ask again)
            second = await client.call_tool("ask_cleaner", {"prompt": "second", "session": sid1})
            # A new session asks again
            third = await client.call_tool("ask_cleaner", {"prompt": "fresh"})
            sid2 = _session_id(third)

    assert _answer_text(first) == "done"
    assert _answer_text(second) == "done"
    assert _session_id(second) == sid1
    assert sid2 != sid1
    assert calls == ["deleted", "deleted", "deleted"]
    assert len(asked) == 2


async def test_session_restored_from_storage_after_registry_eviction() -> None:
    manifest = AgentsManifest(storage=StorageConfig(providers=[MemoryStorageConfig()]))
    async with AgentPool(manifest) as pool:
        await pool.add_agent(Agent("helper", model=_counting_model()))
        server = MCPServer(pool, MCPPoolServerConfig())
        await server._register_pool_tools()
        async with Client(server.fastmcp) as client:
            first = await client.call_tool("ask_helper", {"prompt": "remember me"})
            sid = _session_id(first)
            # Simulate LRU eviction from the in-memory registry
            pool.sessions.remove(sid)
            assert pool.sessions.get(sid) is None
            second = await client.call_tool(
                "ask_helper", {"prompt": "still there?", "session": sid}
            )

    assert _answer_text(first) == "messages=1"
    assert _answer_text(second) == "messages=3"
    assert _session_id(second) == sid


async def test_serialized_agent_handles_sequential_and_parallel_sessions() -> None:
    agent = _SerializedAgent("serial", delay=0.05)
    async with AgentPool() as pool:
        await pool.add_agent(agent)
        server = MCPServer(pool, MCPPoolServerConfig())
        await server._register_pool_tools()
        async with Client(server.fastmcp) as client:
            r1 = await client.call_tool("ask_serial", {"prompt": "a1"})
            s1 = _session_id(r1)
            r2 = await client.call_tool("ask_serial", {"prompt": "a2", "session": s1})
            r3 = await client.call_tool("ask_serial", {"prompt": "b1"})
            s2 = _session_id(r3)
            # Switching back to s1 loads its saved state
            r4 = await client.call_tool("ask_serial", {"prompt": "a3", "session": s1})

            with pytest.raises(ToolError, match="ghost"):
                await client.call_tool("ask_serial", {"prompt": "hi", "session": "ghost"})

            # Parallel calls on two sessions serialize cleanly via session_turn()
            p1, p2 = await asyncio.gather(
                client.call_tool("ask_serial", {"prompt": "a4", "session": s1}),
                client.call_tool("ask_serial", {"prompt": "b2", "session": s2}),
            )

    assert _answer_text(r1) == "a1"
    assert _answer_text(r2) == "a1|a2"
    assert _answer_text(r3) == "b1"
    assert s2 != s1
    assert _answer_text(r4) == "a1|a2|a3"
    assert _answer_text(p1) == "a1|a2|a3|a4"
    assert _answer_text(p2) == "b1|b2"
    assert agent.max_active == 1


async def test_team_sessions_isolate_and_continue_member_histories() -> None:
    async with AgentPool() as pool:
        a = Agent("step1", model=_counting_model())
        b = Agent("step2", model=_counting_model())
        await pool.add_agent(a)
        await pool.add_agent(b)
        team = TeamRun([a, b], name="pipeline", agent_pool=pool)
        pool.register("pipeline", team)
        server = MCPServer(pool, MCPPoolServerConfig(serve_nodes=["pipeline"]))
        await server._register_pool_tools()
        async with Client(server.fastmcp) as client:
            first = await client.call_tool("ask_pipeline", {"prompt": "go"})
            sid1 = _session_id(first)
            second = await client.call_tool("ask_pipeline", {"prompt": "next", "session": sid1})
            third = await client.call_tool("ask_pipeline", {"prompt": "fresh"})
            sid2 = _session_id(third)

            with pytest.raises(ToolError, match="missing-team-session"):
                await client.call_tool(
                    "ask_pipeline", {"prompt": "x", "session": "missing-team-session"}
                )

    assert _answer_text(first) == "messages=1"
    assert _answer_text(second) == "messages=3"
    assert _session_id(second) == sid1
    assert _answer_text(third) == "messages=1"
    assert sid2 != sid1
