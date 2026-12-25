"""Connections to functions and files get the message itself; queued ones keep what failed."""

import asyncio
from typing import TYPE_CHECKING, Any

from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool.messaging import ChatMessage
from agentpool_config.forward_targets import CallableConnectionConfig


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai import ModelMessage

    from agentpool.common_types import QueueStrategy


RECEIVED: list[tuple[Any, dict[str, Any]]] = []


@pytest.fixture(autouse=True)
def _received() -> None:
    RECEIVED.clear()


def process(message: ChatMessage[Any], **kwargs: Any) -> str:
    RECEIVED.append((message, kwargs))
    return f"processed {message.content}"


async def process_nothing(message: ChatMessage[Any], channel: str) -> None:
    await asyncio.sleep(0)
    RECEIVED.append((message, {"channel": channel}))


def broken(message: ChatMessage[Any]) -> str:
    raise ValueError(f"no {message.content}")


def _manifest(*connections: dict[str, Any], names: tuple[str, ...] = ("main",)) -> AgentsManifest:
    model = {"type": "test", "custom_output_text": "hello"}
    agent = {"type": "native", "model": model, "connections": list(connections)}
    return AgentsManifest.model_validate({"agents": dict.fromkeys(names, agent)})


def _callable(function: str, **fields: Any) -> dict[str, Any]:
    return {"type": "callable", "callable": f"{__name__}:{function}", **fields}


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"session": "per_source_session"},
        {"session": "standing"},
        {"session": "per_message"},
        {"delay": 0.01},
        {"queued": True},
    ],
    ids=str,
)
async def test_a_function_gets_the_message_and_its_arguments(fields: dict[str, Any]) -> None:
    connection = _callable("process", kw_args={"format": "json"}, **fields)
    async with AgentPool(_manifest(connection)) as pool:
        agent = pool.get_agent("main")
        answers = [await agent.run(text) for text in ("one", "two")]
        [talk] = agent.connections.get_connections()
        if fields.get("queued"):
            answers = answers[-1:]
            await talk.trigger()
        async with asyncio.timeout(10):
            while len(RECEIVED) < len(answers):
                await asyncio.sleep(0.01)
    for answer, (message, kwargs) in zip(answers, RECEIVED, strict=True):
        assert isinstance(message, ChatMessage)
        assert (message.message_id, message.name) == (answer.message_id, "main")
        assert message.parent_id == answer.parent_id is not None
        assert message.usage == answer.usage
        assert kwargs == {"format": "json"}


async def test_messages_at_the_same_time_stay_apart() -> None:
    names = ("a", "b", "c")
    connection = _callable("process", session="per_message")
    async with AgentPool(_manifest(connection, names=names)) as pool:
        answers = await asyncio.gather(*(pool.get_agent(name).run("x") for name in names))
    expected = {(answer.name, answer.message_id) for answer in answers}
    assert {(message.name, message.message_id) for message, _ in RECEIVED} == expected


async def test_a_function_that_returns_nothing() -> None:
    connection = _callable("process_nothing", kw_args={"channel": "ops"})
    async with AgentPool(_manifest(connection)) as pool:
        assert (await pool.get_agent("main").run("hi")).content == "hello"
    [(message, kwargs)] = RECEIVED
    assert (message.content, kwargs) == ("hello", {"channel": "ops"})


async def test_errors_name_the_function() -> None:
    async with AgentPool(_manifest(_callable("broken"))) as pool:
        with pytest.raises(RuntimeError, match="'broken': no hello"):
            await pool.get_agent("main").run("hi")


async def test_a_function_node_run_with_a_prompt() -> None:
    config = CallableConnectionConfig(callable=f"{__name__}:process")  # ty: ignore[invalid-argument-type]
    async with Agent(name="src", model="test") as source:
        node = config.get_node([], source)
        assert (await node.run("typed")).content == "processed typed"
    [(message, _)] = RECEIVED
    assert (message.name, message.content) == ("src", "typed")


async def test_a_function_node_run_by_the_target_of_a_connection() -> None:
    """It gets its prompt, not the message the other node was sent."""
    config = CallableConnectionConfig(callable=f"{__name__}:process")  # ty: ignore[invalid-argument-type]
    node = config.get_node([])

    async def ask() -> str:
        """Ask the node."""
        return str((await node.run("nested")).content)

    async with (
        Agent(name="a", model="test") as source,
        Agent(name="b", model="test", tools=[ask]) as target,
    ):
        source.connect_to(target)
        await source.run("hi")
    [(message, _)] = RECEIVED
    assert message.content == "nested"


async def test_a_file_template_can_use_the_whole_message(tmp_path: Path) -> None:
    template = (
        "{{ message.name }}: {{ message.content }} {{ message.model_name }}"
        " {{ message.message_id }} {{ message.parent_id }} {{ message.usage.output_tokens }}"
    )
    path = tmp_path / "{agent}.log"
    connection = {"type": "file", "path": str(path), "template": template}
    async with AgentPool(_manifest(connection)) as pool:
        answer = await pool.get_agent("main").run("hi")
    text = (tmp_path / "main.log").read_text(encoding="utf-8")
    ids = f"{answer.message_id} {answer.parent_id}"
    assert answer.parent_id
    assert answer.model_name
    assert text == f"main: hello {answer.model_name} {ids} {answer.usage.output_tokens}\n"


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        ("buffer", ["q1", "q2", "error", "q2", "q3", "q4"]),
        ("concat", ["q1+q2+q3", "error", "q1+q2+q3+q4"]),
        ("latest", ["q3", "error", "q4"]),
    ],
)
async def test_a_queue_keeps_what_the_target_failed_on(
    strategy: QueueStrategy, expected: list[str]
) -> None:
    asked: list[str] = []

    async def echo(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield _prompt(messages)

    async def fail_once(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        asked.append(_prompt(messages).replace("\n\n", "+"))
        if "error" not in asked and asked[-1] != "q1":
            asked.append("error")
            raise RuntimeError("model error")
        yield "ok"

    async with (
        Agent(name="a", model=FunctionModel(stream_function=echo)) as source,
        Agent(name="b", model=FunctionModel(stream_function=fail_once)) as target,
    ):
        talk = source.connect_to(target, queued=True, queue_strategy=strategy)
        for text in ("q1", "q2", "q3"):
            await source.run(text)
        with pytest.raises(RuntimeError, match="model error"):
            await talk.trigger()
        await source.run("q4")  # Comes after what stayed
        await talk.trigger()
        assert asked == expected
        assert await talk.trigger() == []


async def test_two_triggers_at_the_same_time_run_each_message_once() -> None:
    asked: list[str] = []

    async def slow(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        await asyncio.sleep(0.01)
        asked.append(_prompt(messages))
        yield "ok"

    async with (
        Agent(name="a", model="test") as source,
        Agent(name="b", model=FunctionModel(stream_function=slow)) as target,
    ):
        talk = source.connect_to(
            target, queued=True, queue_strategy="buffer", session="per_message"
        )
        for number in range(4):
            message = ChatMessage[Any](content=f"q{number}", role="assistant", name="a")
            await talk._handle_message(message)
        await asyncio.gather(talk.trigger(), talk.trigger())
    assert sorted(asked) == ["q0", "q1", "q2", "q3"]


def _prompt(messages: list[ModelMessage]) -> str:
    content = messages[-1].parts[-1].content  # type: ignore[union-attr]  # ty: ignore[unresolved-attribute]
    return content if isinstance(content, str) else "".join(map(str, content))
