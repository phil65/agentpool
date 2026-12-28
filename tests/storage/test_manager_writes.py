"""StorageManager writes: every provider at once, a failing one logged, not raised."""

import asyncio
from typing import Any

from agentpool import Agent
from agentpool.agents.events import NoticeEvent
from agentpool.messaging import ChatMessage
from agentpool.storage.manager import StorageManager
from agentpool_config.storage import MemoryStorageConfig
from agentpool_storage.base import StorageProvider


class _Recorder(StorageProvider):
    def __init__(self, *, fail: bool = False, gate: asyncio.Event | None = None) -> None:
        super().__init__(MemoryStorageConfig())
        self.fail = fail
        self.gate = gate
        self.logged: list[str] = []

    async def _write(self, what: str) -> None:
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise OSError("disk full")
        self.logged.append(what)

    async def log_message(self, *, message: ChatMessage[Any]) -> None:
        await self._write(str(message.content))

    async def log_session(self, **kwargs: Any) -> None:
        await self._write(f"session:{kwargs['session_id']}")

    async def log_command(self, **kwargs: Any) -> None:
        await self._write(f"command:{kwargs['command']}")

    async def update_session_title(self, session_id: str, title: str) -> None:
        await self._write(f"title:{title}")


async def test_a_failing_provider_does_not_fail_the_write_or_the_others():
    broken, healthy = _Recorder(fail=True), _Recorder()
    manager = StorageManager(providers=[broken, healthy])
    await manager.log_message(ChatMessage[str](content="hi", role="user", session_id="s1"))
    await manager.log_session(session_id="s1", node_name="a")
    await manager.log_command(agent_name="a", session_id="s1", command="/help")
    await manager.update_session_title("s1", "Title")
    assert healthy.logged == ["hi", "session:s1", "command:/help", "title:Title"]


async def test_providers_are_written_at_once():
    """The first provider waits until the second wrote: sequential writes would hang."""
    second_wrote = asyncio.Event()

    class _Second(_Recorder):
        async def log_message(self, *, message: ChatMessage[Any]) -> None:
            await super().log_message(message=message)
            second_wrote.set()

    first, second = _Recorder(gate=second_wrote), _Second()
    manager = StorageManager(providers=[first, second])
    message = ChatMessage[str](content="hi", role="user", session_id="s1")
    await asyncio.wait_for(manager.log_message(message), timeout=5)
    assert first.logged == second.logged == ["hi"]


async def test_the_user_is_told_once_that_a_conversation_is_not_saved():
    """A notice in the turn, not only a log entry; again after a time in which it was."""
    broken = _Recorder(fail=True)
    storage = StorageManager(providers=[broken, _Recorder()])

    async def notices(agent: Agent[None]) -> list[str | None]:
        events = [event async for event in agent.run_stream("hi")]
        return [e.description for e in events if isinstance(e, NoticeEvent)]

    async with Agent(name="a", model="test", storage=storage) as agent:
        told = await notices(agent)
        assert told == ["Failing storage: memory (OSError). The log has the details."]
        assert await notices(agent) == []
        broken.fail = False
        assert await notices(agent) == []
        broken.fail = True
        assert await notices(agent) == told


async def test_a_cancelled_caller_does_not_cut_off_the_write():
    """A session closed right after its turn keeps the answer; leaving waits for it."""
    gate = asyncio.Event()
    provider = _Recorder(gate=gate)
    async with StorageManager(providers=[provider]) as manager:
        message = ChatMessage[str](content="hi", role="assistant", session_id="s1")
        turn = asyncio.create_task(manager.log_message(message))
        await asyncio.sleep(0)
        turn.cancel()
        await asyncio.wait([turn], timeout=5)
        assert turn.cancelled()
        assert not provider.logged
        gate.set()
    assert provider.logged == ["hi"]
