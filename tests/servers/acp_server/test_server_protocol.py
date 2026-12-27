"""Protocol behaviour of the ACP v2 server: errors, session loading, cancellation, usage."""

import asyncio
from decimal import Decimal
import time
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

from aclientp import RequestError
from aclientp.schema import v2
from pydantic_ai import ModelRequest, ModelResponse, RequestUsage, RunUsage, UsageLimitExceeded
from pydantic_ai.messages import TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent, AgentContext, AgentPool, AgentsManifest
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.events import NoticeEvent, StreamCompleteEvent
from agentpool.messaging import ChatMessage
from agentpool.messaging.messages import TokenCost
from agentpool.sessions import SessionData
from agentpool.tools.decisions import Approve, Deny, PermissionRule
from agentpool_config.storage import SQLStorageConfig, StorageConfig
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from agentpool_server.acp_server.converters import TokenTotals
from agentpool_server.acp_server.event_converter import ACPEventConverter
from agentpool_server.acp_server.input_provider import ACPInputProvider


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai import ModelMessage

    from agentpool.tools.decisions import ToolDecision


RESOURCE_NOT_FOUND = -32002
INVALID_PARAMS = -32602
METHOD_NOT_FOUND = -32601
TIMEOUT = 5


async def _stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    for _ in range(300):
        yield "x"


class _FakeConn:
    """In-process fake V2AgentSideConnection capturing session updates and idle events."""

    def __init__(self) -> None:
        self.notifications: list[v2.UpdateSessionNotification] = []
        self._idle_events: dict[str, asyncio.Event] = {}
        self._last_idle: dict[str, v2.IdleStateSessionUpdate] = {}
        self.on_update: Any = None

    async def session_update(self, params: v2.UpdateSessionNotification) -> None:
        self.notifications.append(params)
        if self.on_update is not None:
            await self.on_update(params)
        if isinstance(params.update, v2.IdleStateSessionUpdate):
            self._last_idle[params.session_id] = params.update
            ev = self._idle_events.setdefault(params.session_id, asyncio.Event())
            ev.set()

    def clear_idle(self, session_id: str) -> None:
        self._idle_events.setdefault(session_id, asyncio.Event()).clear()

    async def wait_idle(self, session_id: str) -> v2.IdleStateSessionUpdate:
        ev = self._idle_events.setdefault(session_id, asyncio.Event())
        await asyncio.wait_for(ev.wait(), TIMEOUT)
        ev.clear()
        return self._last_idle[session_id]


def _init_req() -> v2.InitializeRequest:
    return v2.InitializeRequest(
        protocol_version=2, info=v2.Implementation(name="test-client", version="1")
    )


@pytest.fixture
async def server() -> AsyncIterator[AgentPoolACPAgent]:
    storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        agent = Agent(name="a", model=FunctionModel(stream_function=_stream), agent_pool=pool)
        pool.register("a", agent)
        conn = _FakeConn()
        acp_agent = AgentPoolACPAgent(conn=conn, default_agent=agent)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await acp_agent.initialize(_init_req())
        yield acp_agent
        await acp_agent.aclose()


def _conn(server: AgentPoolACPAgent) -> _FakeConn:
    assert isinstance(server.conn, _FakeConn)
    return server.conn


def _user_message_ids(server: AgentPoolACPAgent) -> list[str]:
    updates = [n.update for n in _conn(server).notifications]
    return [update.message_id for update in updates if isinstance(update, v2.UserMessage)]


def _user_texts(server: AgentPoolACPAgent) -> list[str]:
    """Texts of the user messages sent to the client."""
    return [
        block.text
        for n in _conn(server).notifications
        if isinstance(n.update, v2.UserMessage) and v2.is_set(n.update.content)
        for block in n.update.content or ()
        if isinstance(block, v2.TextContent)
    ]


async def _new_session(server: AgentPoolACPAgent) -> str:
    response = await server.new_session(v2.NewSessionRequest(cwd="/tmp", mcp_servers=[]))
    return response.session_id


def _prompt(session_id: str, text: str = "hi") -> v2.PromptRequest:
    return v2.PromptRequest(session_id=session_id, prompt=[v2.TextContent(text=text)])


async def _run_prompt(
    server: AgentPoolACPAgent, request: v2.PromptRequest
) -> v2.IdleStateSessionUpdate:
    conn = _conn(server)
    conn.clear_idle(request.session_id)
    await server.prompt(request)
    return await conn.wait_idle(request.session_id)


# --- errors ------------------------------------------------------------------


async def test_requests_before_initialize_are_rejected() -> None:
    acp_agent = AgentPoolACPAgent(conn=Mock(), default_agent=Mock())
    with pytest.raises(RequestError, match="Invalid request"):
        await acp_agent.new_session(v2.NewSessionRequest(cwd="/tmp", mcp_servers=[]))


async def test_unknown_extension_method_is_method_not_found(server: AgentPoolACPAgent) -> None:
    with pytest.raises(RequestError) as exc_info:
        await server.ext_method("_vendor/thing", {})
    assert exc_info.value.code == METHOD_NOT_FOUND
    assert exc_info.value.data == {"method": "_vendor/thing"}


async def test_set_config_option_on_unknown_session(server: AgentPoolACPAgent) -> None:
    request = v2.SetConfigOptionIdRequest(session_id="nope", config_id="mode", value="never")
    with pytest.raises(RequestError) as exc_info:
        await server.set_session_config_option(request)
    assert exc_info.value.code == RESOURCE_NOT_FOUND


async def test_set_unknown_mode_is_invalid_params(server: AgentPoolACPAgent) -> None:
    session_id = await _new_session(server)
    request = v2.SetConfigOptionIdRequest(session_id=session_id, config_id="mode", value="nope")
    with pytest.raises(RequestError) as exc_info:
        await server.set_session_config_option(request)
    assert exc_info.value.code == INVALID_PARAMS


async def test_set_unknown_config_option_is_invalid_params(server: AgentPoolACPAgent) -> None:
    session_id = await _new_session(server)
    request = v2.SetConfigOptionIdRequest(session_id=session_id, config_id="nope", value="x")
    with pytest.raises(RequestError) as exc_info:
        await server.set_session_config_option(request)
    assert exc_info.value.code == INVALID_PARAMS


# --- loading / resuming sessions ---------------------------------------------


@pytest.mark.parametrize("replay", [True, False])
async def test_loading_unknown_session_fails_without_storing_it(
    server: AgentPoolACPAgent, replay: bool
) -> None:
    request = v2.ResumeSessionRequest(
        session_id="does-not-exist",
        cwd="/tmp",
        mcp_servers=[],
        replay_from=v2.ReplayFromStart() if replay else None,
    )
    with pytest.raises(RequestError) as exc_info:
        await server.resume_session(request)
    assert exc_info.value.code == RESOURCE_NOT_FOUND
    assert await server.session_manager.storage.load_session("does-not-exist") is None
    assert server.session_manager.get_session("does-not-exist") is None


async def test_loading_keeps_stored_session_record(server: AgentPoolACPAgent) -> None:
    storage = server.session_manager.storage
    session_id = await _new_session(server)
    await _run_prompt(server, _prompt(session_id))
    await storage.update_session_title(session_id, "My title")
    stored = await storage.load_session(session_id)
    assert stored is not None
    await storage.save_session(stored.model_copy(update={"sdk_session_id": "sdk-1"}))
    await server.session_manager.close_session(session_id)  # E.g. the editor restarted
    _conn(server).notifications.clear()

    request = v2.ResumeSessionRequest(
        session_id=session_id, cwd="/tmp", mcp_servers=[], replay_from=v2.ReplayFromStart()
    )
    await server.resume_session(request)

    loaded = await storage.load_session(session_id)
    assert loaded is not None
    assert loaded.title == "My title"
    assert loaded.sdk_session_id == "sdk-1"
    assert loaded.created_at == stored.created_at
    # The history was replayed, ending with replay_complete, with the user prompt once
    assert _user_texts(server) == ["hi"]
    assert any(isinstance(n.update, v2.ReplayComplete) for n in _conn(server).notifications)


async def test_loading_restores_into_the_sessions_own_history(server: AgentPoolACPAgent) -> None:
    """The native agent runs sessions concurrently: a load leaves its own session alone."""
    agent = server.default_agent
    pool = agent.agent_pool
    assert pool is not None
    session_id = await _new_session(server)
    await _run_prompt(server, _prompt(session_id))
    await server.session_manager.close_session(session_id)
    pool.sessions.remove(session_id)  # E.g. the server restarted
    sent = _user_message_ids(server)
    _conn(server).notifications.clear()

    await server.resume_session(
        v2.ResumeSessionRequest(
            session_id=session_id, cwd="/tmp", mcp_servers=[], replay_from=v2.ReplayFromStart()
        )
    )

    restored = pool.sessions.get(session_id)
    assert restored is not None
    assert restored.history.get_history()  # Loaded into the session's own history
    assert not agent.conversation.get_history()  # Not into the agent's default session
    assert _user_texts(server) == ["hi"]  # Replayed from it
    assert _user_message_ids(server) == sent


@pytest.mark.parametrize("action", ["load", "resume", "prompt"])
async def test_a_reattached_session_keeps_its_switched_agent(
    server: AgentPoolACPAgent, action: str
) -> None:
    pool = server.default_agent.agent_pool
    assert pool is not None
    pool.register(
        "b", Agent(name="b", model=FunctionModel(stream_function=_stream), agent_pool=pool)
    )
    session_id = await _new_session(server)
    session = server.session_manager.get_session(session_id)
    assert session is not None
    await session.switch_active_agent("b")
    await server.session_manager.close_session(session_id)  # E.g. the editor restarted

    match action:
        case "load":
            request = v2.ResumeSessionRequest(
                session_id=session_id,
                cwd="/tmp",
                mcp_servers=[],
                replay_from=v2.ReplayFromStart(),
            )
            response = await server.resume_session(request)
            assert v2.is_set(response.config_options)
        case "resume":
            await server.resume_session(v2.ResumeSessionRequest(session_id=session_id, cwd="/tmp"))
        case _:
            await _run_prompt(server, _prompt(session_id))

    reattached = server.session_manager.get_session(session_id)
    assert reattached is not None
    assert reattached.agent.name == "b"
    stored = await server.session_manager.storage.load_session(session_id)
    assert stored is not None
    assert stored.agent_name == "b"


async def test_prompt_for_stored_inactive_session_recreates_it(server: AgentPoolACPAgent) -> None:
    await server.session_manager.storage.save_session(
        SessionData(session_id="stored", agent_name="a", cwd="/tmp")
    )
    idle = await _run_prompt(server, _prompt("stored"))
    assert idle.stop_reason == "end_turn"


async def test_prompt_for_closed_session_fails_until_resumed(
    server: AgentPoolACPAgent,
) -> None:
    session_id = await _new_session(server)
    await server.close_session(v2.CloseSessionRequest(session_id=session_id))

    with pytest.raises(RequestError) as exc_info:
        await server.prompt(_prompt(session_id))
    assert exc_info.value.code == RESOURCE_NOT_FOUND
    assert server.session_manager.get_session(session_id) is None

    await server.resume_session(v2.ResumeSessionRequest(session_id=session_id, cwd="/tmp"))
    idle = await _run_prompt(server, _prompt(session_id))
    assert idle.stop_reason == "end_turn"


async def test_prompt_for_unknown_session_fails(server: AgentPoolACPAgent) -> None:
    with pytest.raises(RequestError) as exc_info:
        await server.prompt(_prompt("does-not-exist"))
    assert exc_info.value.code == RESOURCE_NOT_FOUND


# --- prompt turns ------------------------------------------------------------


async def test_streaming_is_not_throttled(server: AgentPoolACPAgent) -> None:
    session_id = await _new_session(server)
    start = time.perf_counter()
    await _run_prompt(server, _prompt(session_id))
    # 300 text events; a per-event sleep of 10 ms alone took 3 s (slow CI machines: 1.8 s)
    assert time.perf_counter() - start < 2.5


async def test_cancel_reports_cancelled_when_stream_ends_quietly(
    server: AgentPoolACPAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = await _new_session(server)
    session = server.session_manager.get_session(session_id)
    assert session is not None
    started = asyncio.Event()
    interrupted = asyncio.Event()

    async def run_stream(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        started.set()
        await interrupted.wait()
        return  # Like agents that end their stream without a final event
        yield

    async def interrupt(session_id: str | None = None) -> None:
        interrupted.set()

    monkeypatch.setattr(session.agent, "run_stream", run_stream)
    monkeypatch.setattr(session.agent, "interrupt", interrupt)
    _conn(server).clear_idle(session_id)
    await server.prompt(_prompt(session_id))
    await asyncio.wait_for(started.wait(), 2)
    await server.cancel(v2.CancelSessionNotification(session_id=session_id))
    idle = await _conn(server).wait_idle(session_id)
    assert idle.stop_reason == "cancelled"


async def test_agent_error_is_reported_once_by_the_idle(
    server: AgentPoolACPAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = await _new_session(server)
    session = server.session_manager.get_session(session_id)
    assert session is not None

    async def run_stream(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        raise RuntimeError("model exploded")
        yield

    monkeypatch.setattr(session.agent, "run_stream", run_stream)
    idle = await _run_prompt(server, _prompt(session_id))
    assert idle.stop_reason == "error"
    assert isinstance(idle.error, v2.Error)
    assert "model exploded" in idle.error.message
    notices = [n.update for n in _conn(server).notifications if isinstance(n.update, v2.Notice)]
    assert not notices  # No notice repeats the idle's error


async def test_usage_limit_ends_the_turn_with_its_stop_reason(
    server: AgentPoolACPAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = await _new_session(server)
    session = server.session_manager.get_session(session_id)
    assert session is not None

    async def run_stream(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        raise UsageLimitExceeded("The next request would exceed the request_limit of 3")
        yield

    monkeypatch.setattr(session.agent, "run_stream", run_stream)
    idle = await _run_prompt(server, _prompt(session_id))
    assert idle.stop_reason == "max_turn_requests"


async def test_empty_prompt_is_refused(server: AgentPoolACPAgent) -> None:
    from agentpool.turns import TurnRefused

    session_id = await _new_session(server)
    session = server.session_manager.get_session(session_id)
    assert session is not None
    outcome = await session.run_turn([], session.output.turn())
    assert isinstance(outcome, TurnRefused)


async def test_prompt_of_only_commands_ends_without_running_the_agent(
    server: AgentPoolACPAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = await _new_session(server)
    session = server.session_manager.get_session(session_id)
    assert session is not None
    ran: list[object] = []

    async def run_stream(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        ran.append(args)
        return
        yield

    monkeypatch.setattr(session.agent, "run_stream", run_stream)
    prompt = v2.PromptRequest(session_id=session_id, prompt=[v2.TextContent(text="/help")])
    idle = await _run_prompt(server, prompt)
    assert idle.stop_reason == "end_turn"
    assert ran == []


async def test_cancelled_permission_request_stops_the_turn() -> None:
    session = Mock(session_id="s")
    session.request_permission = AsyncMock(
        return_value=v2.RequestPermissionResponse(outcome=v2.CancelledPermissionOutcome())
    )
    provider = ACPInputProvider(session)
    context = Mock(
        tool_name="bash",
        tool_input={"command": "ls"},
        tool_call_id="tc1",
        rules=(),
        once_only=False,
    )
    assert await provider.get_tool_confirmation(context) == Deny(stop=True)


@pytest.mark.parametrize(
    ("option_id", "decision"),
    [
        ("allow_once", Approve()),
        ("allow_always", Approve(scope="session")),
        ("deny_once", Deny()),
        ("deny_always", Deny(scope="session")),
        ("something_else", Deny()),
    ],
)
async def test_selected_permission_options_are_decisions(
    option_id: str, decision: ToolDecision
) -> None:
    session = Mock(session_id="s")
    session.request_permission = AsyncMock(
        return_value=v2.RequestPermissionResponse(
            outcome=v2.SelectedPermissionOutcome(option_id=option_id)
        )
    )
    provider = ACPInputProvider(session)
    context = Mock(
        tool_name="bash",
        tool_input={"command": "ls"},
        tool_call_id="tc1",
        rules=(),
        once_only=False,
    )
    assert await provider.get_tool_confirmation(context) == decision


async def test_proposed_rules_are_options_that_say_what_they_cover() -> None:
    in_session = PermissionRule(subject="commands starting with `ls`", lifetime="session")
    for_good = PermissionRule(
        subject="commands starting with `ls`", lifetime="always", where="in this project"
    )
    session = Mock(session_id="s")
    session.request_permission = AsyncMock(
        return_value=v2.RequestPermissionResponse(
            outcome=v2.SelectedPermissionOutcome(option_id="rule_1")
        )
    )
    provider = ACPInputProvider(session)
    context = Mock(
        tool_name="bash",
        tool_input={"command": "ls"},
        tool_call_id="tc1",
        rules=(in_session, for_good),
        once_only=False,
    )
    assert await provider.get_tool_confirmation(context) == Approve(rule=for_good)
    request: v2.RequestPermissionRequest = session.request_permission.await_args.args[0]
    # A rule for the session stands in for allowing the whole tool for it
    assert [(o.option_id, o.name, o.kind) for o in request.options] == [
        ("allow_once", "Allow once", "allow_once"),
        ("deny_once", "Deny once", "reject_once"),
        ("rule_0", "Allow commands starting with `ls` for this session", "allow_always"),
        ("rule_1", "Always allow commands starting with `ls` in this project", "allow_always"),
        ("deny_always", "Deny every `bash` call for this session", "reject_always"),
    ]


# --- usage -------------------------------------------------------------------


def _completed_run(cost: str | None) -> StreamCompleteEvent[Any]:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="q")]),
        ModelResponse(parts=[TextPart(content="t")], usage=RequestUsage(input_tokens=100)),
        ModelRequest(parts=[UserPromptPart(content="tool result")]),
        ModelResponse(
            parts=[TextPart(content="a")], usage=RequestUsage(input_tokens=150, output_tokens=20)
        ),
    ]
    message = ChatMessage(
        content="a",
        role="assistant",
        messages=messages,
        usage=RunUsage(requests=2, input_tokens=250, output_tokens=20),
        cost_info=TokenCost(total_cost=Decimal(cost)) if cost else None,
    )
    return StreamCompleteEvent(message=message)


async def test_usage_update_reports_context_fill_and_session_cost() -> None:
    converter = ACPEventConverter(context_window=1000, session_cost=Decimal("0.5"))
    match [u async for u in converter.convert(_completed_run("0.25"))]:
        case [
            v2.TokenUsage(usage=run_usage),
            v2.UsageUpdate(used=used, size=size, cost=v2.Cost(amount=amount)) as update,
        ]:
            assert run_usage.total_tokens == 270  # The run's model calls, before it ends
            assert used == 170  # The last request only, not the summed run usage
            assert size == 1000
            assert amount == 0.75  # Cumulative over the session
            assert update.cumulative_usage == v2.CumulativeUsage(
                total_tokens=270, input_tokens=250, output_tokens=20
            )
        case other:
            pytest.fail(f"Expected the run's token usage and one usage update, got {other}")
    assert converter.session_cost == Decimal("0.75")
    assert converter.last_usage is not None
    assert converter.last_usage.total_tokens == 270


async def test_cost_and_token_total_are_reported_without_known_context_window() -> None:
    """A fill level would be made up, the other patch fields of ``usage_update`` not."""
    converter = ACPEventConverter()
    match [u async for u in converter.convert(_completed_run("0.25"))]:
        case [v2.TokenUsage(), v2.UsageUpdate(cost=v2.Cost(amount=amount)) as update]:
            assert amount == 0.25
            assert not v2.is_set(update.used)
            assert not v2.is_set(update.size)
            assert v2.is_set(update.cumulative_usage)
        case other:
            pytest.fail(f"Expected the run's token usage and one usage update, got {other}")
    assert converter.session_cost == Decimal("0.25")


async def test_run_without_usage_or_cost_reports_nothing() -> None:
    message = ChatMessage(content="a", role="assistant", messages=[])
    converter = ACPEventConverter()
    assert [u async for u in converter.convert(StreamCompleteEvent(message=message))] == []


async def test_token_total_adds_up_over_runs_and_splits_by_model() -> None:
    """``cumulativeUsage`` is the session's total; ``token_usage`` only the new calls."""
    totals = TokenTotals()  # The session's: every run's converter gets the same one
    reported: list[v2.SessionUpdate] = []
    for model, tokens in (("big", 100), ("small", 10), ("big", 5), (None, 1)):
        usage = RunUsage(requests=1, input_tokens=tokens)
        message = ChatMessage(
            content="a", role="assistant", messages=[], usage=usage, model_name=model
        )
        converter = ACPEventConverter(token_totals=totals)
        reported += [u async for u in converter.convert(StreamCompleteEvent(message=message))]
    calls = [u for u in reported if isinstance(u, v2.TokenUsage)]
    assert [(c.usage.total_tokens, c.model if v2.is_set(c.model) else None) for c in calls] == [
        (100, "big"),
        (10, "small"),
        (5, "big"),
        (1, None),
    ]
    last = reported[-1]
    assert isinstance(last, v2.UsageUpdate)
    assert last.cumulative_usage == v2.CumulativeUsage(
        total_tokens=116,
        input_tokens=116,
        output_tokens=0,
        models=[
            v2.ModelUsage(
                model="big", usage=v2.Usage(total_tokens=105, input_tokens=105, output_tokens=0)
            ),
            v2.ModelUsage(
                model="small", usage=v2.Usage(total_tokens=10, input_tokens=10, output_tokens=0)
            ),
        ],
    )


async def test_background_events_are_sent_to_their_session(server: AgentPoolACPAgent) -> None:
    session_id = await _new_session(server)
    session = server.session_manager.get_session(session_id)
    assert session is not None
    agent = session.agent
    await session.tasks.complete_tasks()
    await session.flushed(server)  # The session setup's updates are out
    _conn(server).notifications.clear()
    notice = NoticeEvent(title="Background task finished", description="3 files")
    background = BaseAgent.BackgroundEvent(
        agent_name=agent.name, session_id=session_id, event=notice
    )
    await agent.background_event.emit(background)
    other = BaseAgent.BackgroundEvent(agent_name=agent.name, session_id="other", event=notice)
    await agent.background_event.emit(other)
    await session.flushed(server)
    notifications = _conn(server).notifications
    assert [n.session_id for n in notifications] == [session_id]
    assert "Background task finished" in str(notifications[0].update)


# --- rules (AGENTS.md / CLAUDE.md) --------------------------------------------


async def test_rules_go_into_the_first_prompt_even_when_slow_to_load() -> None:
    """The first turn waits for the rules; loading a session does not stage them again."""
    prompts: list[str] = []

    async def record(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        prompts.append(
            "".join(str(p.content) for p in request.parts if isinstance(p, UserPromptPart))
        )
        yield "ok"

    storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        agent = Agent(name="a", model=FunctionModel(stream_function=record), agent_pool=pool)
        pool.register("a", agent)
        loads: list[str | None] = []

        async def slow_rules(project_dir: str | None = None) -> str:
            loads.append(project_dir)
            await asyncio.sleep(0.05)
            return "RULES"

        agent.read_rules = slow_rules  # type: ignore[method-assign]
        conn = _FakeConn()
        server = AgentPoolACPAgent(conn=conn, default_agent=agent)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
        await server.initialize(_init_req())
        session_id = await _new_session(server)
        await _run_prompt(server, _prompt(session_id, "first"))
        await _run_prompt(server, _prompt(session_id, "second"))
        await server.session_manager.close_session(session_id)
        await server.resume_session(
            v2.ResumeSessionRequest(
                session_id=session_id, cwd="/tmp", replay_from=v2.ReplayFromStart()
            )
        )
        await _run_prompt(server, _prompt(session_id, "third"))
        await server.aclose()
    assert loads == ["/tmp"], "rules are loaded once, for the new session"
    assert "first" in prompts[0]
    assert "RULES" in prompts[0]
    assert [p for p in prompts[1:] if "RULES" in p] == []


async def test_turns_on_a_shared_external_agent_are_serialized(server: AgentPoolACPAgent) -> None:
    """Agents with one native session per instance serialize turns; others need no lock."""
    from contextlib import nullcontext

    from agentpool.agents import AGUIAgent, ClaudeCodeAgent
    from agentpool.agents.capabilities import AgentCapabilities

    class OneSessionAgent(AGUIAgent):
        CAPABILITIES = AgentCapabilities()

    external = OneSessionAgent(endpoint="http://agui.test", name="agui")
    assert not external.capabilities.concurrent_sessions
    holding, release = asyncio.Event(), asyncio.Event()

    async def turn() -> None:
        async with external.session_turn(), external.session_turn():  # Also from within
            holding.set()
            await release.wait()

    running = asyncio.create_task(turn())
    await holding.wait()
    with pytest.raises(TimeoutError):  # Another session's waits
        async with asyncio.timeout(0.05), external.session_turn():
            pass
    release.set()
    await running
    async with asyncio.timeout(5), external.session_turn():
        pass
    assert isinstance(server.default_agent.session_turn(), nullcontext)
    assert isinstance(ClaudeCodeAgent(name="claude").session_turn(), nullcontext)  # A process each
    remote = AGUIAgent(endpoint="http://agui.test", name="remote")
    assert isinstance(remote.session_turn(), nullcontext)  # A thread each


async def test_config_options_of_a_native_agent_are_per_acp_session(
    server: AgentPoolACPAgent,
) -> None:
    """Two ACP sessions share the pool's native agent; a mode set in one stays in it."""
    first, second = await _new_session(server), await _new_session(server)
    request = v2.SetConfigOptionIdRequest(session_id=first, config_id="mode", value="always")
    await server.set_session_config_option(request)

    values: list[str] = []
    for session_id in (first, second):
        session = server.session_manager.get_session(session_id)
        assert session is not None
        mode = next(
            o
            for o in await session.config_options()
            if isinstance(o, v2.SelectSessionConfigOption) and o.config_id == "mode"
        )
        values.append(str(mode.current_value))
    assert values == ["always", "per_tool"]
    agent = server.default_agent
    assert isinstance(agent, Agent)
    assert agent.tool_confirmation_mode == "per_tool"  # The shared agent's own value


async def test_a_sessions_config_change_is_reported_to_its_own_client_only(
    server: AgentPoolACPAgent,
) -> None:
    """The change of one session's option is that session's: others don't hear of it."""
    first, second = await _new_session(server), await _new_session(server)
    _conn(server).notifications.clear()
    request = v2.SetConfigOptionIdRequest(session_id=first, config_id="mode", value="always")
    await server.set_session_config_option(request)

    updates = [
        n for n in _conn(server).notifications if isinstance(n.update, v2.ConfigOptionUpdate)
    ]
    assert {n.session_id for n in updates} == {first}
    [update] = updates
    assert isinstance(update.update, v2.ConfigOptionUpdate)
    mode = next(
        o
        for o in update.update.config_options
        if isinstance(o, v2.SelectSessionConfigOption) and o.config_id == "mode"
    )
    assert mode.current_value == "always"  # As the session sees it, not the agent's own
    assert second not in {n.session_id for n in updates}


async def test_native_agents_see_the_instructions_of_their_session() -> None:
    """Each session's working directory reaches its own turns, not the other's."""
    seen: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        seen.append(request.instructions or "")
        yield "ok"

    storage = StorageConfig(providers=[SQLStorageConfig(url="sqlite+aiosqlite:///:memory:")])
    async with AgentPool(AgentsManifest(storage=storage)) as pool:
        agent = Agent(name="a", model=FunctionModel(stream_function=stream), agent_pool=pool)
        pool.register("a", agent)
        async with agent:
            conn = _FakeConn()
            server = AgentPoolACPAgent(conn=conn, default_agent=agent)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
            await server.initialize(_init_req())
            first = await server.new_session(v2.NewSessionRequest(cwd="/srv/one", mcp_servers=[]))
            second = await server.new_session(v2.NewSessionRequest(cwd="/srv/two", mcp_servers=[]))
            await _run_prompt(server, _prompt(first.session_id))
            await _run_prompt(server, _prompt(second.session_id))
            await server.aclose()
    assert "/srv/one" in seen[0]
    assert "/srv/two" not in seen[0]
    assert "/srv/two" in seen[1]
    assert "/srv/one" not in seen[1]


async def test_tools_run_in_the_environment_of_their_session(tmp_path: Path) -> None:
    """Sessions share the pool's agent; each turn's tools run where its session is."""
    from pydantic_ai import ToolReturnPart
    from pydantic_ai.models.function import DeltaToolCall, DeltaToolCalls

    ran_in: list[str | None] = []

    async def where(ctx: AgentContext) -> str:
        """Report the working directory."""
        ran_in.append(ctx.agent.env.cwd)
        return "ok"

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        if any(isinstance(part, ToolReturnPart) for part in request.parts):
            yield "done"
        else:
            yield {0: DeltaToolCall(name="where", json_args="{}")}

    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    async with AgentPool(AgentsManifest()) as pool:
        model = FunctionModel(stream_function=stream)
        agent = Agent(name="a", model=model, agent_pool=pool, tools=[where])
        pool.register("a", agent)
        async with agent:
            conn = _FakeConn()
            server = AgentPoolACPAgent(conn=conn, default_agent=agent)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
            await server.initialize(_init_req())
            first = await server.new_session(v2.NewSessionRequest(cwd=str(one), mcp_servers=[]))
            second = await server.new_session(v2.NewSessionRequest(cwd=str(two), mcp_servers=[]))
            await _run_prompt(server, _prompt(first.session_id))
            await _run_prompt(server, _prompt(second.session_id))
            own_cwd = agent.env.cwd
            await server.aclose()
    assert ran_in == [str(one), str(two)]
    assert own_cwd not in (str(one), str(two))  # The shared agent keeps its own


async def test_acp_sessions_record_the_definition_version(server: AgentPoolACPAgent) -> None:
    """The server stores a session before its first turn: the version is added to it."""
    from agentpool.agents.definition import AgentDefinition
    from agentpool.models.agents import NativeAgentConfig

    agent = server.default_agent
    agent.definition = AgentDefinition.from_config(NativeAgentConfig(name="a", model="test"))
    session_id = await _new_session(server)
    await _run_prompt(server, _prompt(session_id))
    stored = await server.session_manager.storage.load_session(session_id)
    assert stored is not None
    assert stored.definition_version == agent.definition.version
    assert stored.metadata.get("protocol") == "acp"  # The server's record is kept


async def test_fork_is_only_advertised_by_a_capable_default_agent(
    server: AgentPoolACPAgent,
) -> None:
    """An ACP agent cannot fork the remote conversation."""
    from agentpool.agents.acp_agent.acp_agent import ACPAgent

    native = await server.initialize(_init_req())
    assert isinstance(native.capabilities, v2.AgentCapabilities)
    assert isinstance(native.capabilities.session, v2.SessionCapabilities)
    assert v2.is_set(native.capabilities.session.fork)

    server.default_agent = ACPAgent(name="remote", command="true", agent_pool=server.agent_pool)
    remote = await server.initialize(_init_req())
    assert isinstance(remote.capabilities, v2.AgentCapabilities)
    assert isinstance(remote.capabilities.session, v2.SessionCapabilities)
    assert not v2.is_set(remote.capabilities.session.fork)


@pytest.mark.parametrize("closed", [False, True])
async def test_fork_rejects_a_source_without_native_fork(
    server: AgentPoolACPAgent, closed: bool
) -> None:
    """The default may support forks even when the source's agent cannot."""
    from agentpool.agents.acp_agent.acp_agent import ACPAgent

    pool = server.agent_pool
    pool.register("remote", ACPAgent(name="remote", command="true", agent_pool=pool))
    sid = await _new_session(server)
    source = server.session_manager.get_session(sid)
    assert source is not None
    await source.switch_active_agent("remote")
    if closed:
        await server.close_session(v2.CloseSessionRequest(session_id=sid))

    with pytest.raises(RequestError) as exc_info:
        await server.fork_session(v2.ForkSessionRequest(session_id=sid, cwd="/tmp"))

    assert exc_info.value.code == -32600
    assert "remote" in str(exc_info.value.data)
    assert await server.session_manager.list_sessions() == [sid]


async def test_failed_backend_fork_does_not_create_a_blank_session(
    server: AgentPoolACPAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = await _new_session(server)
    monkeypatch.setattr(server.default_agent, "_fork_backend", AsyncMock(side_effect=ValueError))

    with pytest.raises(RequestError) as exc_info:
        await server.fork_session(v2.ForkSessionRequest(session_id=sid, cwd="/tmp"))

    assert exc_info.value.code == -32600
    assert await server.session_manager.list_sessions() == [sid]


async def test_fork_session_rejects_unissued_cursor_id(server: AgentPoolACPAgent) -> None:
    """Forking with a cursorId the server never issued must fail with -32602."""
    session_id = await _new_session(server)
    with pytest.raises(RequestError) as exc_info:
        await server.fork_session(
            v2.ForkSessionRequest(
                session_id=session_id,
                cursor_id="unissued-cursor-id",
                cwd=".",
                mcp_servers=[],
            )
        )
    assert exc_info.value.code == INVALID_PARAMS


async def test_cancel_mid_stream_closes_generator_in_same_task(tmp_path: Path) -> None:
    """Cancelling while yielding must close the stream in the prompt task, not via GC."""
    first_chunk_sent = asyncio.Event()

    async def slow_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "chunk-1 "
        await asyncio.sleep(10)
        yield "chunk-2"

    async with AgentPool(AgentsManifest()) as pool:
        agent = Agent(name="a", model=FunctionModel(stream_function=slow_stream), agent_pool=pool)
        pool.register("a", agent)
        async with agent:
            conn = _FakeConn()

            async def on_update(notification: v2.UpdateSessionNotification) -> None:
                if isinstance(notification.update, v2.AgentMessageChunk):
                    first_chunk_sent.set()
                    # Give session/cancel a chance to cancel while inside output.event()
                    await asyncio.sleep(0.05)

            conn.on_update = on_update
            server = AgentPoolACPAgent(conn=conn, default_agent=agent, load_skills=False)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
            await server.initialize(_init_req())
            sess = await server.new_session(v2.NewSessionRequest(cwd=str(tmp_path), mcp_servers=[]))
            conn.clear_idle(sess.session_id)
            await server.prompt(_prompt(sess.session_id))
            await asyncio.wait_for(first_chunk_sent.wait(), 2)
            await server.cancel(v2.CancelSessionNotification(session_id=sess.session_id))
            idle = await conn.wait_idle(sess.session_id)
            assert idle.stop_reason == "cancelled"
            await server.aclose()
