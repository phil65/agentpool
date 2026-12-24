"""Compaction steps with zero counts and tiny lengths (issue #59.3)."""

from typing import Any

from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool.messaging import ChatMessage, MessageHistory
from agentpool.messaging.compaction import (
    CompactionPipeline,
    KeepFirstAndLast,
    KeepLastMessages,
    TruncateTextParts,
    compact_conversation,
)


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
    assert compacted == [("assistant", "coder"), ("assistant", "coder"), ("user", "coder")]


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
