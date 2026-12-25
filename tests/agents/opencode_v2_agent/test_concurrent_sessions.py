"""Sessions of one OpenCode V2 agent don't share a session on the server (#84.3).

The agent used to keep one OpenCode session: after a thread was resumed, a new one's
prompts, model changes and cancels went to the resumed thread's session.
"""

import asyncio
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp.schema import v2
from exxec import LocalExecutionEnvironment
from fastmcp import Client
import httpx2
import pytest

from agentpool import AgentContext, AgentPool
from agentpool.agents.events import StreamCompleteEvent
from agentpool.agents.opencode_v2_agent import OpenCodeV2Agent
from agentpool.agents.opencode_v2_agent.opencode_v2_agent import SESSION_META_KEY
from agentpool.agents.runtime import active_runtime
from agentpool.resource_providers import StaticResourceProvider
from agentpool.sessions import Session
from agentpool.sessions.environment import SessionEnvironment, use_session_environment
from agentpool.tools import FunctionTool
from agentpool.tools.decisions import Approve, Deny
from agentpool.ui.mock_provider import MockInputProvider
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent
from opencode_v2_sdk.client import OpenCodeV2Client
from tests.agents.opencode_v2_agent.test_opencode_v2_agent import _FakeV2Server


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.storage.manager import SessionMetadataGeneratedEvent


pytestmark = pytest.mark.timeout(30)

SONNET = "anthropic/claude-sonnet-4-5"


class _Server(_FakeV2Server):
    """Holds several sessions: ``ses_1`` (with history), and the created ``ses_11``, ..."""

    def __init__(self) -> None:
        super().__init__()
        self.session_counter = 10
        self.parents: dict[str, str] = {}
        self.mcp_calls: list[tuple[str, str, str | None]] = []
        """Method, path and directory of each change of the MCP servers."""
        self.fail_put_of: str | None = None
        self._seq = 0

    def _handle_session(self, method: str, path: str, body: Any) -> httpx2.Response | None:
        sid = path.rsplit("/", 1)[-1]
        if method == "GET" and sid in self.parents:
            info = {
                "id": sid,
                "parentID": self.parents[sid],
                "projectID": "proj_1",
                "cost": 0,
                "tokens": {
                    "input": 0,
                    "output": 0,
                    "reasoning": 0,
                    "cache": {"read": 0, "write": 0},
                },
                "time": {"created": 1000, "updated": 1000},
                "location": {"directory": "/work"},
            }
            return httpx2.Response(200, json={"data": info})
        if path.endswith("/fork") and method == "POST":
            model = {"id": "claude-sonnet-4-5", "providerID": "anthropic"}
            return super()._handle_session("POST", "/api/session", {"model": model})
        if path.endswith("/message") and method == "GET" and path.split("/")[3] in self.parents:
            return httpx2.Response(200, json={"data": [], "cursor": {}})
        if path.endswith("/compact") and method == "POST":
            item = {
                "id": "msg_c",
                "sessionID": path.split("/")[3],
                "time": {"created": 1000},
                "type": "compaction",
                "payload": {},
                "delivery": "steer",
            }
            return httpx2.Response(200, json={"data": item})
        return super()._handle_session(method, path, body)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if "/mcp/" in request.url.path:
            directory = request.url.params.get("location[directory]")
            self.mcp_calls.append((request.method, request.url.path, directory))
            if request.method == "PUT" and request.url.path.endswith(f"/{self.fail_put_of}"):
                raise httpx2.ConnectError("gone")
            if request.url.path.endswith("/disconnect"):
                return httpx2.Response(204)
        return super().handle(request)

    def push(self, sid: str, kind: str, **data: Any) -> None:
        self._seq += 1
        durable = not kind.endswith("delta") and kind != "permission.asked"
        self.push_event({
            "id": f"evt_{self._seq}",
            "created": 1000 + self._seq,
            "type": kind,
            "data": {"sessionID": sid, **data},
            **(
                {"durable": {"aggregateID": sid, "seq": self._seq}}
                if durable
                else {"location": {"directory": "/work"}}
            ),
        })

    def start(self, sid: str) -> None:
        self.push(sid, "session.execution.started")

    def say(self, sid: str, text: str) -> None:
        msg = f"msg_{sid}"
        self.push(sid, "session.text.delta", assistantMessageID=msg, ordinal=0, delta=text)

    def end(self, sid: str) -> None:
        self.push(sid, "session.execution.succeeded")

    def posts(self, action: str) -> list[tuple[str, Any]]:
        """Session and body of each ``POST /api/session/{id}/{action}``."""
        return [
            (path.split("/")[3], body)
            for method, path, body in self.calls
            if method == "POST" and path.endswith(f"/{action}")
        ]

    def prompts(self) -> list[tuple[str, str]]:
        return [(sid, body["text"]) for sid, body in self.posts("prompt")]

    async def wait_for_prompts(self, count: int) -> None:
        async with asyncio.timeout(5):
            while len(self.prompts()) < count:
                await asyncio.sleep(0.01)


@asynccontextmanager
async def _connected(**kwargs: Any) -> AsyncGenerator[tuple[_Server, OpenCodeV2Agent]]:
    server = _Server()
    transport = httpx2.MockTransport(server.handle)
    http = httpx2.AsyncClient(base_url="http://v2.test", transport=transport)
    client = OpenCodeV2Client("http://v2.test", http_client=http)
    agent = OpenCodeV2Agent(name="oc", client=client, **kwargs)
    async with http, agent:
        yield server, agent


async def _run(agent: OpenCodeV2Agent, session: Session, prompt: str, **kwargs: Any) -> str:
    [*_, last] = [e async for e in agent.run_stream(prompt, session=session, **kwargs)]
    assert isinstance(last, StreamCompleteEvent)
    assert last.message.session_id == session.session_id
    return last.message.content


async def test_a_new_acp_session_after_a_resume_gets_its_own_server_session() -> None:
    """The reported case: B's prompt and model must not reach resumed thread A."""
    pool = AgentPool()
    async with pool, _connected(agent_pool=pool) as (server, agent):
        pool.register("oc", agent)
        await pool.storage.log_session(session_id="pool_a", node_name="oc")
        await pool.storage.update_sdk_session_id("pool_a", "ses_1")
        acp = AgentPoolACPAgent(conn=AsyncMock(), default_agent=agent)
        info = v2.Implementation(name="t", version="1")
        await acp.initialize(v2.InitializeRequest(protocol_version=2, info=info))
        await acp.resume_session(v2.ResumeSessionRequest(session_id="pool_a", cwd="/work"))
        new = await acp.new_session(v2.NewSessionRequest(cwd="/work"))
        session = acp.session_manager.get_session(new.session_id)
        assert session is not None
        pool_session = await session.pool_session()
        assert pool_session is not None
        assert pool_session.history.chat_messages == []  # Not A's

        for sid, text in [(new.session_id, "for B"), ("pool_a", "for A")]:
            block = v2.TextContent(text=text)
            prompt = v2.PromptRequest(session_id=sid, prompt=[block])
            task = asyncio.create_task(acp.prompt(prompt))
            await server.wait_for_prompts(1 if text == "for B" else 2)
            v2_id = server.prompts()[-1][0]
            server.start(v2_id)
            server.end(v2_id)
            await task
            async with asyncio.timeout(5):  # The prompt is answered before its turn ends
                while agent._turns:
                    await asyncio.sleep(0.01)

        # (The first prompt of a session has the global rules after its text)
        sent = [(sid, text.split("\n", 1)[0]) for sid, text in server.prompts()]
        assert sent == [("ses_11", "for B"), ("ses_1", "for A")]
        stored = await pool.storage.load_session(new.session_id)
        assert stored is not None
        assert stored.sdk_session_id == "ses_11"


async def test_turns_of_two_sessions_run_at_once_with_their_own_events() -> None:
    async with _connected(enable_logging=False) as (server, agent):
        a, b = Session.create("oc"), Session.create("oc")
        first = asyncio.create_task(_run(agent, a, "to A"))
        await server.wait_for_prompts(1)
        second = asyncio.create_task(_run(agent, b, "to B"))
        await server.wait_for_prompts(2)
        assert server.prompts() == [("ses_11", "to A"), ("ses_12", "to B")]
        server.start("ses_11")
        server.start("ses_12")
        server.say("ses_12", "I am B")
        server.say("ses_11", "I am A")
        server.end("ses_12")
        assert await second == "I am B"
        assert not first.done()  # B's end isn't A's
        server.end("ses_11")
        assert await first == "I am A"
        assert agent._turns == {}


async def test_interrupt_and_steer_reach_the_session_they_are_for() -> None:
    async with _connected(enable_logging=False) as (server, agent):
        a, b = Session.create("oc"), Session.create("oc")
        tasks = [asyncio.create_task(_run(agent, a, "to A"))]
        await server.wait_for_prompts(1)
        tasks.append(asyncio.create_task(_run(agent, b, "to B")))
        await server.wait_for_prompts(2)
        await agent.steer("only A", session_id=a.session_id)
        assert server.prompts()[2:] == [("ses_11", "only A")]
        await agent.interrupt(b.session_id)
        assert {sid for sid, _ in server.posts("interrupt")} == {"ses_12"}
        for sid in ("ses_11", "ses_12"):
            server.end(sid)
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_permission_requests_go_to_the_provider_of_their_turn() -> None:
    async with _connected(enable_logging=False, permission_mode="ask") as (server, agent):
        a, b = Session.create("oc"), Session.create("oc")
        yes = MockInputProvider(tool_confirmation=Approve())
        no = MockInputProvider(tool_confirmation=Deny())
        tasks = [asyncio.create_task(_run(agent, a, "to A", input_provider=yes))]
        await server.wait_for_prompts(1)
        tasks.append(asyncio.create_task(_run(agent, b, "to B", input_provider=no)))
        await server.wait_for_prompts(2)
        for sid, request in [("ses_11", "perm_a"), ("ses_12", "perm_b"), ("ses_x", "perm_x")]:
            server.push(sid, "permission.asked", id=request, action="bash", resources=["ls"])
        async with asyncio.timeout(5):
            while len(server.permission_replies) < 2:
                await asyncio.sleep(0.01)
        decisions = {request: body["decision"] for request, body in server.permission_replies}
        assert decisions == {"perm_a": "once", "perm_b": "reject"}  # Not our session: untouched
        context = yes.calls[0].args[0]
        assert context.runtime.session is a  # Decisions are remembered for this session
        for sid in ("ses_11", "ses_12"):
            server.end(sid)
        await asyncio.gather(*tasks)


async def test_a_subagents_requests_are_answered_for_the_turn_it_works_in() -> None:
    """They name the subagent's session: unanswered, the turn waited forever."""
    async with _connected(enable_logging=False, permission_mode="ask") as (server, agent):
        session = Session.create("oc")
        provider = MockInputProvider(tool_confirmation=Approve())
        task = asyncio.create_task(_run(agent, session, "go", input_provider=provider))
        await server.wait_for_prompts(1)
        server.parents = {"ses_child": "ses_sub", "ses_sub": "ses_11", "ses_x": "ses_y"}
        for sid, request in [("ses_x", "perm_x"), ("ses_child", "perm_child")]:
            server.push(sid, "permission.asked", id=request, action="bash", resources=["ls"])
        async with asyncio.timeout(5):
            while not server.permission_replies:
                await asyncio.sleep(0.01)
        assert provider.calls[0].args[0].runtime.session is session
        server.end("ses_11")
        await task
        assert server.permission_replies == [("perm_child", {"decision": "once"})]


async def test_a_background_subagents_requests_are_answered_after_the_turn() -> None:
    """OpenCode runs subagents in the background: the turn that started one may be over."""
    async with _connected(enable_logging=False, permission_mode="ask") as (server, agent):
        session = Session.create("oc")
        provider = MockInputProvider(tool_confirmation=Approve())
        task = asyncio.create_task(_run(agent, session, "go", input_provider=provider))
        await server.wait_for_prompts(1)
        for child, parent in [("ses_c", "ses_11"), ("ses_cc", "ses_c"), ("ses_y", "ses_x")]:
            server.push(
                child,
                "session.created",
                parentID=parent,
                projectID="proj_1",
                slug="s",
                version="2.6.0",
                location={"directory": "/work"},
            )
        server.end("ses_11")
        await task
        for sid, request in [("ses_y", "perm_y"), ("ses_cc", "perm_cc")]:
            server.push(sid, "permission.asked", id=request, action="bash", resources=["ls"])
        async with asyncio.timeout(5):
            while not server.permission_replies:
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert server.permission_replies == [("perm_cc", {"decision": "once"})]
        assert provider.calls[0].args[0].runtime.session is session


async def test_a_subagent_is_known_after_one_lookup_until_its_session_closes() -> None:
    """Its announcement can be missed (the event stream reconnects)."""
    pool = AgentPool()
    async with pool, _connected(agent_pool=pool, permission_mode="ask") as (server, agent):
        pool.register("oc", agent)
        session = pool.sessions.create("oc")
        provider = MockInputProvider(tool_confirmation=Approve())

        async def asked(sid: str, request: str, replies: int) -> None:
            server.push(sid, "permission.asked", id=request, action="bash", resources=["ls"])
            with suppress(TimeoutError):
                async with asyncio.timeout(1):
                    while len(server.permission_replies) <= replies:
                        await asyncio.sleep(0.01)

        task = asyncio.create_task(_run(agent, session, "go", input_provider=provider))
        await server.wait_for_prompts(1)
        server.parents = {"ses_c": "ses_11", "ses_cc": "ses_c"}  # Not announced
        await asked("ses_c", "perm_1", 0)
        server.end("ses_11")
        await task
        await asked("ses_c", "perm_2", 1)
        await asked("ses_cc", "perm_3", 2)  # Its own subagent, found through it
        answered = [request for request, _ in server.permission_replies]
        assert answered == ["perm_1", "perm_2", "perm_3"]
        pool.sessions.remove(session.session_id)
        await asked("ses_c", "perm_4", 3)
        assert len(server.permission_replies) == 3


@pytest.mark.parametrize("mode", ["allow", "ask"])
async def test_requests_of_another_clients_turn_are_left_to_it(mode: Any) -> None:
    """On a session of ours too: its user is there to answer, ours may not be looking."""
    provider = MockInputProvider(tool_confirmation=Deny())
    async with _connected(enable_logging=False, permission_mode=mode, input_provider=provider) as (
        server,
        agent,
    ):
        session, busy = Session.create("oc"), Session.create("oc")
        with agent.use_session(session):
            assert await agent.load_session("ses_1") is not None
        task = asyncio.create_task(_run(agent, busy, "work"))
        await server.wait_for_prompts(1)
        server.start("ses_1")
        for sid, request in [("ses_1", "perm_theirs"), ("ses_11", "perm_ours")]:
            server.push(sid, "permission.asked", id=request, action="bash", resources=["ls"])
        async with asyncio.timeout(5):
            while not server.permission_replies:
                await asyncio.sleep(0.01)
        server.end("ses_11")
        await task
        assert [request for request, _ in server.permission_replies] == ["perm_ours"]


async def test_a_session_in_another_directory_gets_the_tools_there() -> None:
    """The server runs MCP servers per directory: they were registered for the agent's."""
    tools = StaticResourceProvider(name="t")
    async with _connected(enable_logging=False, toolsets=[tools], env="/work") as (server, agent):

        def registered(method: str = "PUT") -> list[str]:
            return [d for m, p, d in server.mcp_calls if m == method and "/connect" not in p]

        assert registered() == ["/work"]
        here, there, also = (Session.create("oc") for _ in range(3))

        async def turn(session: Session, sid: str, count: int) -> None:
            task = asyncio.create_task(_run(agent, session, "go"))
            await server.wait_for_prompts(count)
            server.end(sid)
            await task

        await turn(here, "ses_11", 1)
        assert registered() == ["/work"]
        elsewhere = SessionEnvironment(env=LocalExecutionEnvironment(cwd="/other"))
        with use_session_environment(elsewhere):
            await turn(there, "ses_12", 2)
            await turn(also, "ses_13", 3)
        assert registered() == ["/work", "/other"]  # Once
        await turn(there, "ses_12", 4)  # Known from its session, not the environment
        assert registered() == ["/work", "/other"]
    assert registered("DELETE") == ["/work", "/other"]


async def test_mcp_servers_of_another_directory_before_the_first_turn() -> None:
    tools = StaticResourceProvider(name="t")
    async with _connected(enable_logging=False, toolsets=[tools], env="/work") as (server, agent):
        elsewhere = SessionEnvironment(env=LocalExecutionEnvironment(cwd="/other"))
        with use_session_environment(elsewhere), agent.use_session(Session.create("oc")):
            [name] = await agent.get_mcp_server_info()
            await agent.set_mcp_server_enabled(name, False)
        assert server.mcp_calls[-1][1].endswith("/disconnect")
        assert server.mcp_calls[-1][2] == "/other"


async def test_a_registration_that_fails_midway_is_cleaned_up_and_continued() -> None:
    tools = StaticResourceProvider(name="t")
    servers = ["uvx first-server", "uvx second-server"]
    async with _connected(
        enable_logging=False, toolsets=[tools], env="/work", mcp_servers=servers
    ) as (server, agent):
        client = agent._require_client()
        names = [name for name, _ in agent._mcp_configs]
        assert len(names) == 3
        server.fail_put_of = names[1]
        with pytest.raises(httpx2.ConnectError):
            await agent._register_mcp_servers(client, "/other")
        assert agent._mcp_registered["/other"] == names[:1]
        server.fail_put_of = None
        await agent._register_mcp_servers(client, "/other")
        assert agent._mcp_registered["/other"] == names


async def test_settings_of_a_session_are_its_own() -> None:
    async with _connected(enable_logging=False, model=SONNET) as (server, agent):
        a, b = Session.create("oc"), Session.create("oc")
        with agent.use_session(b):
            await agent.set_model("openai/gpt-5")
            await agent.set_mode("deny", "mode")
            await agent.set_mode("plan", "agent")
            assert agent.model_name == "openai/gpt-5"
        with agent.use_session(a):
            assert agent.model_name == SONNET
        assert agent.model_name == SONNET
        for session, sid in ((a, "ses_11"), (b, "ses_12")):
            task = asyncio.create_task(_run(agent, session, "go"))
            async with asyncio.timeout(5):
                while sid not in agent._turns:
                    await asyncio.sleep(0.01)
            server.end(sid)
            await task
        created_a, created_b = [
            body
            for method, path, body in server.calls
            if (method, path) == ("POST", "/api/session")
        ]
        assert created_a["model"] == {"id": "claude-sonnet-4-5", "providerID": "anthropic"}
        assert created_b["model"] == {"id": "gpt-5", "providerID": "openai"}
        assert [r["effect"] for r in created_a["permissions"]] == ["allow"]
        assert [r["effect"] for r in created_b["permissions"]] == ["deny"]
        assert (created_a.get("agent"), created_b["agent"]) == (None, "plan")

        with agent.use_session(a):  # Switching A's model leaves B's session alone
            await agent.set_model("openai/gpt-5")
        assert [sid for sid, _ in server.posts("model")] == ["ses_11"]


async def test_a_model_set_on_the_session_between_turns_is_applied_once() -> None:
    """Servers set ``overrides.model`` directly (AgentPool's OpenCode server does)."""
    async with _connected(enable_logging=False, model=SONNET) as (server, agent):
        session = Session.create("oc")

        async def turn(count: int) -> None:
            task = asyncio.create_task(_run(agent, session, "go"))
            await server.wait_for_prompts(count)
            server.end("ses_11")
            await task

        await turn(1)
        assert server.posts("model") == []  # Created with it
        session.overrides = session.overrides.model_copy(update={"model": "openai/gpt-5"})
        await turn(2)
        await turn(3)
        [(sid, body)] = server.posts("model")
        assert sid == "ses_11"
        assert body["model"] == {"id": "gpt-5", "providerID": "openai"}


async def test_a_resumed_session_keeps_the_servers_model() -> None:
    """Another client may have switched it: the next turn doesn't switch it back."""
    async with _connected(enable_logging=False, model="openai/gpt-5") as (server, agent):
        session = Session.create("oc")
        with agent.use_session(session):
            assert await agent.load_session("ses_1") is not None
            assert agent.model_name == SONNET
            assert agent._variant == "high"
        assert agent.model_name == "openai/gpt-5"
        assert agent.conversation.chat_messages == []  # Restored into the session only
        assert len(session.history.chat_messages) == 2
        task = asyncio.create_task(_run(agent, session, "go"))
        await server.wait_for_prompts(1)
        server.end("ses_1")
        await task
        assert server.posts("model") == []


async def test_a_turn_another_client_drives_streams_while_another_session_runs() -> None:
    """Idle forwarding used to look at one session, and stopped while any turn ran."""
    async with _connected(enable_logging=False) as (server, agent):
        idle, busy = Session.create("oc"), Session.create("oc")
        background: list[BaseAgent.BackgroundEvent] = []
        agent.background_event.connect(background.append)
        with agent.use_session(idle):
            assert await agent.load_session("ses_1") is not None
        task = asyncio.create_task(_run(agent, busy, "work"))
        await server.wait_for_prompts(1)
        for sid in ("ses_1", "ses_other"):  # The second isn't ours
            server.start(sid)
            server.say(sid, f"external {sid}")
            server.end(sid)
        async with asyncio.timeout(5):
            while not any(isinstance(b.event, StreamCompleteEvent) for b in background):
                await asyncio.sleep(0.01)
        assert {b.session_id for b in background} == {idle.session_id}
        [done] = [b.event for b in background if isinstance(b.event, StreamCompleteEvent)]
        assert done.message.content == "external ses_1"
        server.say("ses_11", "mine")
        server.end("ses_11")
        assert await task == "mine"


async def test_bridge_tool_calls_run_for_the_session_opencode_names() -> None:
    """One MCP connection serves all sessions: the request's ``_meta`` names the caller."""

    async def whoami(ctx: AgentContext) -> str:
        """Name the session whose turn this call belongs to."""
        return ctx.runtime.session.session_id if ctx.runtime is not None else "none"

    tools = StaticResourceProvider(tools=[FunctionTool.from_callable(whoami)])
    async with _connected(enable_logging=False, toolsets=[tools]) as (server, agent):
        a, b = Session.create("oc"), Session.create("oc")
        bridge = agent._tool_bridge

        async def call(meta: dict[str, Any] | None) -> str:
            async with Client(bridge.url, auth=bridge.token) as client:
                result = await client.call_tool("whoami", {}, meta=meta)
            return "".join(block.text for block in result.content if block.type == "text")

        tasks = [asyncio.create_task(_run(agent, a, "to A"))]
        await server.wait_for_prompts(1)
        assert await call(None) == a.session_id  # Not named, but only one turn runs
        tasks.append(asyncio.create_task(_run(agent, b, "to B")))
        await server.wait_for_prompts(2)
        server.parents = {"ses_child": "ses_sub", "ses_sub": "ses_12"}

        assert await call({SESSION_META_KEY: "ses_11"}) == a.session_id
        assert await call({SESSION_META_KEY: "ses_12"}) == b.session_id
        assert await call({SESSION_META_KEY: "ses_child"}) == b.session_id  # B's subagent's
        assert await call({SESSION_META_KEY: "ses_404"}) == "none"  # Another client's session
        assert await call(None) == "none"  # Not guessed

        for sid in ("ses_11", "ses_12"):
            server.end(sid)
        await asyncio.gather(*tasks)


async def test_compact_and_fork_of_a_session() -> None:
    pool = AgentPool()
    async with pool, _connected(agent_pool=pool) as (server, agent):
        pool.register("oc", agent)
        session = pool.sessions.create("oc")
        session.set_sdk_session_id("ses_1")
        await agent.compact(session=session)
        assert [sid for sid, _ in server.posts("compact")] == ["ses_1"]
        forked = await agent.fork_session(session=session)
        assert [sid for sid, _ in server.posts("fork")] == ["ses_1"]
        assert (session.sdk_session_id, forked.sdk_session_id) == ("ses_1", "ses_11")
        stored = await pool.storage.load_session(forked.session_id)
        assert stored is not None
        assert stored.sdk_session_id == "ses_11"


async def test_a_closed_session_gives_up_its_server_session() -> None:
    """What another client does on its OpenCode session is no longer followed."""
    pool = AgentPool()
    async with pool, _connected(agent_pool=pool) as (server, agent):
        pool.register("oc", agent)
        closed, moved = pool.sessions.create("oc"), pool.sessions.create("oc")
        for session, sid in ((closed, "ses_1"), (moved, "ses_2")):
            with agent.use_session(session):
                agent._bind_state(sid)
            assert agent._live_state(sid) is not None
        background: list[BaseAgent.BackgroundEvent] = []
        agent.background_event.connect(background.append)
        server.start("ses_2")  # A turn going on when the session leaves
        async with asyncio.timeout(5):
            while not background:
                await asyncio.sleep(0.01)
        background.clear()
        pool.sessions.remove(closed.session_id)
        moved.set_sdk_session_id("ses_elsewhere")
        assert agent._live_state("ses_1") is None
        assert agent._live_state("ses_2") is None
        server.start("ses_1")
        for sid in ("ses_1", "ses_2"):
            server.say(sid, "nobody listens")
            server.end(sid)
        while not server.event_queue.empty():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert background == []


async def test_a_turn_cancelled_while_cleaning_up_is_gone() -> None:
    """A dead turn left behind would keep its session's events from everyone."""
    async with _connected(enable_logging=False) as (server, agent):
        session = Session.create("oc")
        cleaning = asyncio.Event()

        async def stuck(*args: Any) -> None:
            cleaning.set()
            await asyncio.Event().wait()

        agent._cleanup_turn_steers = stuck  # type: ignore[method-assign]  # ty:ignore[invalid-assignment]
        task = asyncio.create_task(_run(agent, session, "go"))
        await server.wait_for_prompts(1)
        server.end("ses_11")
        async with asyncio.timeout(5):
            await cleaning.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert agent._turns == {}


async def test_a_resumed_session_without_a_model_gets_the_configured_one() -> None:
    async with _connected(enable_logging=False, model="openai/gpt-5") as (server, agent):
        server.parents["ses_bare"] = "ses_root"  # Its info names no model
        session = Session.create("oc")
        with agent.use_session(session):
            assert await agent.load_session("ses_bare") is not None
        task = asyncio.create_task(_run(agent, session, "go"))
        await server.wait_for_prompts(1)
        server.end("ses_bare")
        await task
        assert [sid for sid, _ in server.posts("model")] == ["ses_bare"]


async def test_a_fork_knows_its_model_before_its_first_turn() -> None:
    pool = AgentPool()
    async with pool, _connected(agent_pool=pool) as (_, agent):
        pool.register("oc", agent)
        session = pool.sessions.create("oc")
        with agent.use_session(session):
            assert await agent.load_session("ses_1") is not None
        forked = await agent.fork_session(session=session)
        with agent.use_session(forked):
            assert agent.model_name == SONNET
        assert agent._live_state("ses_11") is not None  # Followed from the start


async def test_the_event_stream_does_not_inherit_the_turn_that_restarts_it() -> None:
    async with _connected(enable_logging=False) as (server, agent):
        await agent._stop_sse_loop()
        session = Session.create("oc")
        task = asyncio.create_task(_run(agent, session, "go"))
        await server.wait_for_prompts(1)
        assert agent._sse_task is not None
        assert active_runtime(agent) is None
        assert agent._sse_task.get_context().run(active_runtime, agent) is None
        server.end("ses_11")
        await task


async def test_titles_of_the_server_reach_untitled_sessions() -> None:
    """#151.2: during the turn or after it, stored and announced to servers."""
    pool = AgentPool()
    async with pool, _connected(agent_pool=pool) as (server, agent):
        pool.register("oc", agent)
        announced: list[tuple[str, str | None]] = []

        async def on_title(event: SessionMetadataGeneratedEvent) -> None:
            announced.append((event.session_id, event.metadata.title))

        pool.storage.metadata_generated.connect(on_title)
        a, b, named = (pool.sessions.register(Session.create("oc")) for _ in range(3))
        for number, session in enumerate([a, b, named], start=1):
            turn = asyncio.create_task(_run(agent, session, "hi"))
            await server.wait_for_prompts(number)
            sid = server.prompts()[-1][0]
            if session is named:
                await pool.storage.update_session_title(named.session_id, "The user's")
            if session is not b:
                server.push(sid, "session.renamed", title=f"Title of {sid}")
            server.end(sid)
            await turn
        server.push("ses_12", "session.renamed", title="Title of ses_12")
        server.push("ses_other", "session.renamed", title="Not ours")
        async with asyncio.timeout(5):
            while len(announced) < 2:
                await asyncio.sleep(0.01)

        expected = [(a.session_id, "Title of ses_11"), (b.session_id, "Title of ses_12")]
        assert announced == expected
        titles = [await pool.storage.get_session_title(s.session_id) for s in (a, b, named)]
        assert titles == ["Title of ses_11", "Title of ses_12", "The user's"]
