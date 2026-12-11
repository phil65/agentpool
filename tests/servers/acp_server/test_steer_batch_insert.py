"""Every prompt of a steer batch gets its answer, whatever happens while it is inserted.

The steers that waited for the next turn are taken from the queue together, then inserted
one by one (each a ``user_message`` and its idempotency record, a storage write).
"""

import asyncio
from typing import TYPE_CHECKING, Any

from aclientp import RequestError
from aclientp.schema import v2
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agentpool_server.acp_server.idempotency import SessionStorageIdempotencyBackend
from tests.servers.acp_server.test_v2_delivery import (
    REQUEST_CANCELLED,
    TIMEOUT,
    _new_session,
    _prompt,
    _serve,
    _user_texts,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage
    import pytest


def _model() -> tuple[FunctionModel, asyncio.Event, asyncio.Event, list[list[str]]]:
    started, release = asyncio.Event(), asyncio.Event()
    turns: list[list[str]] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        turns.append(_user_texts([messages[-1]]))
        if len(turns) == 1:
            started.set()
            await release.wait()
        yield "ok"

    return FunctionModel(stream_function=model), started, release, turns


async def test_failing_storage_write_answers_every_prompt_of_the_batch(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The idempotency records can't be stored: the steers still run, and are answered."""
    model, started, release, turns = _model()
    async with _serve(model) as (conn, client, agent):
        assert agent.agent_pool is not None
        storage = agent.agent_pool.storage

        async def failing_save(*args: Any, **kwargs: Any) -> None:
            raise OSError("disk full")

        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "t1"))
        await asyncio.wait_for(started.wait(), TIMEOUT)
        monkeypatch.setattr(storage, "save_session", failing_save)
        steers = [
            asyncio.create_task(conn.prompt(_prompt(sid, text, idempotency_key=f"k-{text}")))
            for text in ("s1", "s2", "s3")
        ]
        await asyncio.sleep(0.05)
        release.set()
        answers = await asyncio.wait_for(asyncio.gather(*steers), TIMEOUT)
        await client.next_idle()
        await client.next_idle()
        monkeypatch.undo()
    assert len({answer.message_id for answer in answers}) == 3
    assert turns == [["t1"], ["s1", "s2", "s3"]]


async def test_session_closed_while_the_batch_is_inserted_answers_every_prompt(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the session while a steer's record is written: none of them hangs."""
    model, started, release, _ = _model()
    writing, never = asyncio.Event(), asyncio.Event()
    put = SessionStorageIdempotencyBackend.put

    async def slow_put(
        self: SessionStorageIdempotencyBackend, session_id: str, key: str, message_id: str
    ) -> None:
        if key == "k-s1":
            writing.set()
            await never.wait()  # The storage write of the batch's first steer hangs
        await put(self, session_id, key, message_id)

    monkeypatch.setattr(SessionStorageIdempotencyBackend, "put", slow_put)
    async with _serve(model) as (conn, _, _):
        sid = await _new_session(conn, str(tmp_path))
        await conn.prompt(_prompt(sid, "t1"))
        await asyncio.wait_for(started.wait(), TIMEOUT)
        steers = [
            asyncio.create_task(conn.prompt(_prompt(sid, text, idempotency_key=f"k-{text}")))
            for text in ("s1", "s2")
        ]
        await asyncio.sleep(0.05)
        release.set()  # Turn one ends: both steers start the next turn together
        await asyncio.wait_for(writing.wait(), TIMEOUT)
        await asyncio.wait_for(conn.close_session(v2.CloseSessionRequest(session_id=sid)), TIMEOUT)
        results = await asyncio.wait_for(asyncio.gather(*steers, return_exceptions=True), TIMEOUT)
    for result in results:  # No turn ran them: withdrawn, not answered as inserted
        assert isinstance(result, RequestError)
        assert result.code == REQUEST_CANCELLED
