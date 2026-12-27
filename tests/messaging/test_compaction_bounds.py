"""Compaction steps with zero counts and tiny lengths (issue #59.3)."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.usage import RunUsage
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool.messaging import ChatMessage, MessageHistory, TokenCost
from agentpool.messaging.compaction import (
    CompactionPipeline,
    KeepFirstAndLast,
    KeepFirstMessages,
    KeepLastMessages,
    Summarize,
    TruncateTextParts,
    balanced_context,
    compact_conversation,
)


if TYPE_CHECKING:
    from pathlib import Path

    from agentpool.messaging.compaction import CompactionStep


def _messages(n: int = 6) -> list[ModelRequest | ModelResponse]:
    return [
        ModelRequest(parts=[UserPromptPart(content=f"q{i}")])
        if i % 2 == 0
        else ModelResponse(parts=[TextPart(content=f"a{i}")])
        for i in range(n)
    ]


@pytest.mark.parametrize("count_pairs", [True, False])
async def test_keep_last_zero_keeps_nothing(count_pairs: bool) -> None:
    assert await KeepLastMessages(count=0, count_pairs=count_pairs).apply(_messages()) == []


async def test_keep_first_and_last_with_zero_last_does_not_duplicate() -> None:
    msgs = _messages()
    assert await KeepFirstAndLast(first_count=1, last_count=0).apply(msgs) == msgs[:1]


async def test_truncate_shorter_than_its_suffix_stays_within_max_length() -> None:
    step = TruncateTextParts(max_length=2, suffix="...[cut]")
    [response] = await step.apply([ModelResponse(parts=[TextPart(content="a" * 26)])])
    assert isinstance(response, ModelResponse)
    part = response.parts[0]
    assert isinstance(part, TextPart)
    assert len(part.content) <= len("...[cut]")


async def test_compacted_messages_keep_the_session_id() -> None:
    history = MessageHistory()
    msgs = _messages(4)
    history.set_history([
        ChatMessage(content="x", role="assistant", session_id="s1", messages=msgs[:2]),
        ChatMessage(content="y", role="assistant", session_id="s1", messages=msgs[2:]),
    ])
    pipeline = CompactionPipeline(steps=[KeepLastMessages(count=1)])
    await compact_conversation(pipeline, history)
    assert [m.session_id for m in history.get_history()] == ["s1"]


async def test_compacted_messages_keep_the_agents_name() -> None:
    history = MessageHistory()
    msgs = _messages(5)  # Ends with a request that has no response
    history.set_history([
        ChatMessage(content="q", role="user", messages=msgs[:1]),
        ChatMessage(content="a", role="assistant", name="coder", messages=msgs[1:4]),
        ChatMessage(content="q", role="user", messages=msgs[4:]),
    ])
    await compact_conversation(CompactionPipeline(steps=[]), history)
    compacted = [(m.role, m.name) for m in history.get_history()]
    assert compacted == [("assistant", "coder"), ("user", "coder")]


@pytest.mark.parametrize("scope", ["storage", "provider"])
async def test_compaction_keeps_a_conversation_stored_with_an_agents_filter(scope: str) -> None:
    """#113: the compacted messages pass the filter the originals were stored with."""
    storage: dict[str, Any] = {"title_generation_model": None}
    provider: dict[str, Any] = {"type": "memory"}
    (storage if scope == "storage" else provider)["agents"] = ["coder"]
    storage["providers"] = [provider]
    manifest = AgentsManifest.model_validate({
        "storage": storage,
        "agents": {"coder": {"type": "native", "model": "test"}},
    })
    async with AgentPool(manifest) as pool:
        agent = pool.get_agent("coder")
        assert isinstance(agent, Agent)
        for prompt in ("one", "two", "three"):
            await agent.run(prompt)
        assert agent.session_id is not None
        assert len(await pool.storage.get_session_messages(agent.session_id)) == 3

        await agent.compact(CompactionPipeline(steps=[KeepLastMessages(count=1)]))

        stored = await pool.storage.get_session_messages(agent.session_id)
        kept = agent.conversation.get_history()
        assert kept
        assert [m.message_id for m in stored] == [m.message_id for m in kept]


def _exchange(number: int, session_id: str = "s1") -> list[ChatMessage[Any]]:
    """An answer of 10 + 1 tokens for one cent, as an agent keeps it: prompt and answer."""
    messages = _messages(2)
    when = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=number)
    prompt = ChatMessage[Any](
        content="q", role="user", session_id=session_id, messages=messages[:1], timestamp=when
    )
    answer = ChatMessage[Any](
        content=f"the answer {number}",
        role="assistant",
        name="coder",
        session_id=session_id,
        messages=[replace(messages[1], timestamp=when)],
        timestamp=when,
        model_name="test",
        usage=RunUsage(requests=1, input_tokens=10, output_tokens=1, details={"x": 1}),
        cost_info=TokenCost(total_cost=Decimal("0.01")),
    )
    return [prompt, answer]


def _history(count: int) -> MessageHistory:
    return MessageHistory(messages=[m for i in range(count) for m in _exchange(i)])


async def test_compaction_keeps_what_an_unchanged_answer_says_about_itself() -> None:
    """#170: text, ID, time, model, usage and cost were lost."""
    history = _history(3)
    answers = [m for m in history.get_history() if m.role == "assistant"]
    await compact_conversation(balanced_context(), history)
    compacted = history.get_history()
    assert [replace(m, messages=[]) for m in compacted] == [
        replace(m, messages=[]) for m in answers
    ]
    assert [len(m.messages) for m in compacted] == [2, 2, 2]  # With their prompts


@pytest.mark.parametrize(
    ("step", "texts"),
    [
        (KeepLastMessages(count=1), ["the answer 2"]),
        (KeepFirstMessages(count=2), ["the answer 0"]),
        (KeepFirstMessages(count=1), ["q0"]),
        (TruncateTextParts(max_length=1), ["the answer 0", "the answer 1", "the answer 2"]),
        (
            Summarize(model="test", threshold=2, keep_recent=2),
            ["the answer 2"],
        ),
        (
            Summarize(model="test", threshold=2, keep_recent=0),
            ["[Conversation Summary]\nsuccess (no tool calls)"],
        ),
    ],
)
async def test_compaction_keeps_what_the_session_used(
    step: CompactionStep, texts: list[str]
) -> None:
    """#170: the messages that are left take over the usage of the ones that are gone."""
    history = _history(3)
    before = history.get_history()
    await compact_conversation(CompactionPipeline(steps=[step]), history)
    compacted = history.get_history()
    assert [m.content for m in compacted] == texts
    assert sum(m.usage.input_tokens for m in compacted) == 30
    assert TokenCost.total(m.cost_info for m in compacted) == TokenCost(total_cost=Decimal("0.03"))
    assert {m.model_name for m in compacted} == {"test"}
    assert before[-1].usage.input_tokens == 10  # The originals are not changed
    assert before[-1].usage.details == {"x": 1}


async def test_compaction_tells_answers_of_the_same_time_apart() -> None:
    history = MessageHistory(messages=[m for i in range(3) for m in _exchange(i)])
    when = datetime(2026, 1, 1, tzinfo=UTC)
    for message in history.get_history():
        message.messages = [replace(m, timestamp=when) for m in message.messages]
    steps: list[CompactionStep] = [
        TruncateTextParts(),
        KeepLastMessages(count=1, count_pairs=False),
    ]
    await compact_conversation(CompactionPipeline(steps=steps), history)
    assert [m.content for m in history.get_history()] == ["the answer 2"]


async def test_compaction_keeps_the_answers_of_a_tool_loop_together() -> None:
    history = MessageHistory()
    messages = [replace(m) for m in _messages(4)]
    prompt = ChatMessage[Any](content="q0", role="user", messages=messages[:1])
    answer = ChatMessage[Any](content="done", role="assistant", messages=messages[1:])
    history.set_history([prompt, answer])
    await compact_conversation(CompactionPipeline(steps=[]), history)
    [compacted] = history.get_history()
    assert (compacted.content, compacted.messages) == ("done", messages)


async def test_messages_recovered_from_another_session_stay_stored_there(tmp_path: Path) -> None:
    """#170: an ID is unique in the database, so only the session's own messages keep it."""
    provider = {"type": "sql", "url": f"sqlite:///{(tmp_path / 'history.db').as_posix()}"}
    storage = {"title_generation_model": None, "providers": [provider]}
    manifest = AgentsManifest.model_validate({
        "storage": storage,
        "agents": {"coder": {"type": "native", "model": "test"}},
    })
    async with AgentPool(manifest) as pool:
        agent = pool.get_agent("coder")
        old = await pool.sessions.open("old", "coder")
        await agent.run("one", session=old)
        new = await pool.sessions.open("new", "coder")
        new.history.set_history(old.history.get_history())
        await agent.run("two", session=new)
        await agent.compact(CompactionPipeline(steps=[]), session=new)
        assert len(await pool.storage.get_session_messages("old")) == 1
        stored = await pool.storage.get_session_messages("new")
        assert [m.message_id for m in stored] == [m.message_id for m in new.history.get_history()]
        assert len(stored) == 2


@pytest.mark.parametrize(
    "step",
    [
        {"type": "token_budget", "max_tokens": 1},
        {"type": "keep_last", "count": 0},
        {"type": "keep_first", "count": 0},
    ],
)
async def test_compaction_never_deletes_the_whole_conversation(step: dict[str, Any]) -> None:
    """The compacted messages replace the stored ones."""
    manifest = AgentsManifest.model_validate({
        "storage": {"title_generation_model": None, "providers": [{"type": "memory"}]},
        "compaction": {"steps": [step]},
        "agents": {"a": {"model": "test:The last answer"}},
    })
    async with AgentPool(manifest) as pool:
        agent = pool.get_agent("a")
        await agent.run("one")
        await agent.run("two")
        assert await agent.compact(pool.compaction_pipeline) == (4, 1)
        assert agent.session_id
        stored = await pool.storage.get_session_messages(agent.session_id)
        assert [message.content for message in stored] == ["The last answer"]
        assert [m.content for m in agent.conversation.get_history()] == ["The last answer"]
        assert (await agent.run("three")).content == "The last answer"
