"""A running AHP server, and a client that follows it the way AHP clients do."""

import asyncio
import contextlib
from dataclasses import dataclass, field
import itertools
import json
import socket
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic_ai import ModelMessage, ModelRequest, TextPart, UserPromptPart
from pydantic_ai.messages import ModelResponse, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
import pytest
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from agentpool import Agent, AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_server.ahp_server import AHPServer
from agentpool_server.ahp_server.models import ChatState, RootState, SessionState
from agentpool_server.ahp_server.reducers import reduce_chat, reduce_root, reduce_session
from agentpool_server.ahp_server.wire import default_chat_uri, dump, parse_action, timestamp


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path


ROOT = "ahp-root://"


def _text(part: UserPromptPart) -> str:
    if isinstance(part.content, str):
        return part.content
    return " ".join(item for item in part.content if isinstance(item, str))


def prompts(messages: list[ModelMessage]) -> list[str]:
    """The user's prompts in a conversation."""
    return [
        _text(part)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


def _returned(messages: list[ModelMessage]) -> str | None:
    """What a tool returned, if that was the last thing to happen."""
    last = messages[-1]
    assert isinstance(last, ModelRequest)
    for part in last.parts:
        if isinstance(part, ToolReturnPart):
            return part.model_response_str()
    return None


@dataclass
class Script:
    """How the scripted model answers; ``gate`` holds up answers to "wait"."""

    gate: asyncio.Event = field(default_factory=asyncio.Event)
    started: asyncio.Event = field(default_factory=asyncio.Event)

    def model(self) -> FunctionModel:
        """A model that does what the last prompt says."""

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls]:
            if (result := _returned(messages)) is not None:
                yield f"The tool said: {result}"
                return
            said = prompts(messages)
            match said[-1].split():
                case ["call", tool, *args]:
                    yield "Let me see."
                    arguments = json.dumps(dict(arg.split("=") for arg in args))
                    half = len(arguments) // 2
                    call_id = f"call-{uuid4().hex[:8]}"
                    yield {1: DeltaToolCall(tool, arguments[:half], tool_call_id=call_id)}
                    yield {1: DeltaToolCall(None, arguments[half:], tool_call_id=call_id)}
                case ["wait", *_]:
                    yield "Working"
                    self.started.set()
                    await self.gate.wait()
                    yield " done"
                case ["fail"]:
                    raise RuntimeError("The model is broken")
                case _:
                    yield "You said: "
                    yield " | ".join(said)

        def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart(" | ".join(prompts(messages)))])

        return FunctionModel(reply, stream_function=stream)


@dataclass
class Client:
    """An AHP client: reduces the actions of the channels it follows, as the spec says."""

    socket: ClientConnection
    client_id: str
    states: dict[str, Any] = field(default_factory=dict)
    actions: list[dict[str, Any]] = field(default_factory=list)
    """All actions received, as sent."""
    notified: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    seq: int = 0
    result: dict[str, Any] = field(default_factory=dict)
    """The answer to ``initialize`` or ``reconnect``."""

    def __post_init__(self) -> None:
        self._ids = itertools.count(1)
        self._answers: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._changed = asyncio.Condition()
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        with contextlib.suppress(ConnectionClosed):
            async for text in self.socket:
                message = json.loads(text)
                assert message["jsonrpc"] == "2.0"
                if "method" not in message:
                    self._answers.pop(message["id"]).set_result(message)
                elif message["method"] == "action":
                    self.on_action(message["params"])
                else:
                    self.notified.append((message["method"], message["params"]))
                async with self._changed:
                    self._changed.notify_all()
        for future in self._answers.values():
            future.cancel()

    def on_action(self, envelope: dict[str, Any]) -> None:
        """Reduce an action, unless it was refused."""
        assert envelope["serverSeq"] > self.seq
        self.seq = envelope["serverSeq"]
        self.actions.append(envelope)
        if "rejectionReason" in envelope:
            return
        action = parse_action(envelope["action"])
        channel = envelope["channel"]
        match self.states[channel]:
            case RootState() as root:
                self.states[channel] = reduce_root(root, action)
            case SessionState() as session:
                self.states[channel] = reduce_session(session, action)
            case ChatState() as chat:
                self.states[channel] = reduce_chat(chat, action)

    def on_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Take a state."""
        channel = snapshot["resource"]
        kinds = {ROOT: RootState}
        kind = ChatState if channel.startswith("ahp-chat:") else SessionState
        self.states[channel] = kinds.get(channel, kind).model_validate(snapshot["state"])
        self.seq = max(self.seq, snapshot["fromSeq"])

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        """Send a request, and return the whole answer."""
        request_id = next(self._ids)
        future = self._answers[request_id] = asyncio.get_running_loop().create_future()
        await self.send({"id": request_id, "method": method, "params": params})
        async with asyncio.timeout(30):
            return await future

    async def request(self, method: str, **params: Any) -> Any:
        """Send a request, and return its result."""
        answer = await self.call(method, **params)
        assert "error" not in answer, answer
        return answer["result"]

    async def send(self, message: dict[str, Any]) -> None:
        """Send a message."""
        await self.socket.send(json.dumps({"jsonrpc": "2.0", **message}))

    async def subscribe(self, channel: str) -> None:
        """Follow a channel."""
        result = await self.request("subscribe", channel=channel)
        self.on_snapshot(result["snapshot"])

    async def dispatch(self, channel: str, action: dict[str, Any]) -> dict[str, Any]:
        """Dispatch an action and wait for its echo, which is returned."""
        client_seq = next(self._ids)
        params = {"channel": channel, "clientSeq": client_seq, "action": action}
        await self.send({"method": "dispatchAction", "params": params})
        origin = {"clientId": self.client_id, "clientSeq": client_seq}

        def echo() -> dict[str, Any] | None:
            return next((a for a in self.actions if a.get("origin") == origin), None)

        await self.until(lambda: echo() is not None)
        found = echo()
        assert found is not None
        return found

    async def until(self, predicate: Callable[[], Any], timeout: float = 30) -> None:
        """Wait until something has arrived."""
        async with asyncio.timeout(timeout), self._changed:
            await self._changed.wait_for(predicate)

    def session(self, uri: str) -> SessionState:
        """The state of a session."""
        state = self.states[uri]
        assert isinstance(state, SessionState)
        return state

    def chat(self, uri: str) -> ChatState:
        """The state of a session's chat."""
        state = self.states[default_chat_uri(uri)]
        assert isinstance(state, ChatState)
        return state

    async def create(self, provider: str = "helper", **params: Any) -> str:
        """Create a session and follow it and its chat."""
        uri = f"{provider}:/{uuid4()}"
        assert await self.request("createSession", channel=uri, **params) is None
        await self.subscribe(uri)
        await self.subscribe(default_chat_uri(uri))
        return uri

    async def start(self, uri: str, text: str, **message: Any) -> str:
        """Start a turn (without waiting for its end)."""
        turn_id = str(uuid4())
        action = {
            "type": "chat/turnStarted",
            "turnId": turn_id,
            "startedAt": timestamp(),
            "message": {"text": text, "origin": {"kind": "user"}, **message},
        }
        echo = await self.dispatch(default_chat_uri(uri), action)
        assert "rejectionReason" not in echo, echo
        return turn_id

    async def ended(self, uri: str, turns: int) -> None:
        """Wait until so many turns are over and none runs."""
        await self.until(
            lambda: len(self.chat(uri).turns) == turns and self.chat(uri).active_turn is None
        )

    async def close(self) -> None:
        """Disconnect."""
        await self.socket.close()
        await self._reader


@dataclass
class Served:
    """A running server."""

    pool: AgentPool[Any]
    server: AHPServer
    url: str
    clients: list[Client] = field(default_factory=list)

    async def open(self, client_id: str | None = None, **options: Any) -> Client:
        """Open a connection, not initialized yet."""
        client = Client(await connect(self.url, **options), client_id or f"client-{uuid4()}")
        self.clients.append(client)
        return client

    async def connect(self, client_id: str | None = None, version: str = "1.1.0") -> Client:
        """Connect a client that follows the root channel."""
        client = await self.open(client_id)
        client.result = await client.request(
            "initialize",
            channel=ROOT,
            clientId=client.client_id,
            protocolVersions=[version],
            initialSubscriptions=[ROOT],
        )
        for snapshot in client.result["snapshots"]:
            client.on_snapshot(snapshot)
        return client

    async def reconnect(self, old: Client) -> Client:
        """Connect a client again that knows what ``old`` knew."""
        client = await self.open(old.client_id)
        client.states = dict(old.states)
        client.seq = old.seq
        client.result = await client.request(
            "reconnect",
            channel=ROOT,
            clientId=old.client_id,
            lastSeenServerSeq=old.seq,
            subscriptions=list(old.states),
        )
        for envelope in client.result.get("actions", []):
            client.on_action(envelope)
        for snapshot in client.result.get("snapshots", []):
            client.on_snapshot(snapshot)
        return client

    def assert_in_sync(self, client: Client) -> None:
        """The client's states, reduced from actions, are the server's."""
        assert self.server.ahp_host is not None
        for channel, state in client.states.items():
            actual = self.server.ahp_host.channels.snapshot(channel)["state"]
            expected = dump(state)
            if isinstance(state, ChatState):  # Its title has no action: clients take it
                expected["title"] = actual["title"]  # from the session
            assert expected == actual


def free_port() -> int:
    """A port nobody listens on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


type Serve = Callable[..., Awaitable[Served]]


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return int(a) + int(b)


@pytest.fixture
def script() -> Script:
    """Controls the scripted model."""
    return Script()


@pytest.fixture
async def serve(script: Script, tmp_path: Path) -> AsyncIterator[Serve]:
    """Starts servers with two scripted agents: ``helper`` and ``guarded`` (asks for tools)."""
    running: list[Served] = []

    async def start(database: Path | None = None, **options: Any) -> Served:
        storage: dict[str, Any] = {"type": "memory"}
        if database is not None:
            storage = {"type": "sql", "url": f"sqlite:///{database}"}
        manifest = AgentsManifest.model_validate({"storage": {"providers": [storage]}})
        pool = AgentPool(manifest)
        await pool.__aenter__()
        helper = Agent("helper", model=script.model(), tools=[add], description="Helps")
        guarded = Agent(
            "guarded", model=script.model(), tools=[add], tool_confirmation_mode="always"
        )
        for agent in (helper, guarded):
            await pool.add_agent(agent)
        port = free_port()
        directory = str(tmp_path)
        server = AHPServer(pool, host="127.0.0.1", port=port, working_dir=directory, **options)
        server.start_background()
        async with asyncio.timeout(30):
            while server.ahp_host is None:
                await asyncio.sleep(0.01)
            while True:
                with contextlib.suppress(OSError):
                    _, writer = await asyncio.open_connection("127.0.0.1", port)
                    writer.close()
                    break
                await asyncio.sleep(0.01)
        served = Served(pool, server, f"ws://127.0.0.1:{port}")
        running.append(served)
        return served

    yield start
    for served in running:
        await stop(served)


async def stop(served: Served) -> None:
    """Stop a server (again: does nothing)."""
    if not served.server.is_running:
        return
    for client in served.clients:
        await client.close()
    served.server.stop()
    await served.server.wait_until_stopped()
    await served.pool.__aexit__(None, None, None)


@pytest.fixture
async def served(serve: Serve) -> Served:
    """A running server."""
    return await serve()
