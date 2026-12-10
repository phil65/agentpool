"""StorageManager sessions: stored by the providers that store sessions, not projects.

A Claude Code agent's storage holds only a provider that reads the CLI's sessions (it
stores no projects and saves no sessions). Each turn of a session loads its record
(definition version), which failed with "No provider found that supports project
storage" while session methods picked the project provider.
"""

from agentpool.sessions.models import SessionData
from agentpool.storage.manager import StorageManager
from agentpool_config.storage import MemoryStorageConfig
from agentpool_storage.base import StorageProvider
from agentpool_storage.memory_provider.provider import MemoryStorageProvider


class _ReadsSessions(StorageProvider):
    """Like ClaudeStorageProvider: loads sessions, saves none, stores no projects."""

    def __init__(self) -> None:
        super().__init__(MemoryStorageConfig())

    async def load_session(self, session_id: str) -> SessionData | None:
        return SessionData(session_id=session_id, agent_name="claude")


async def test_a_storage_without_project_support_loads_and_skips_saving_sessions():
    manager = StorageManager(providers=[_ReadsSessions()])
    loaded = await manager.load_session("s1")
    assert loaded is not None
    assert loaded.session_id == "s1"
    await manager.save_session(loaded.model_copy(update={"definition_version": "2"}))


async def test_sessions_go_to_the_first_provider_that_stores_them():
    memory = MemoryStorageProvider()
    manager = StorageManager(providers=[_ReadsSessions(), memory])
    await manager.save_session(SessionData(session_id="s2", agent_name="a", cwd="/tmp"))
    assert await memory.load_session("s2") is not None
    # Loading reads the first provider that loads sessions
    loaded = await manager.load_session("s2")
    assert loaded is not None
    assert loaded.agent_name == "claude"


async def test_without_session_providers_nothing_is_found():
    class _Nothing(StorageProvider):
        def __init__(self) -> None:
            super().__init__(MemoryStorageConfig())

    manager = StorageManager(providers=[_Nothing()])
    assert await manager.load_session("s3") is None
    await manager.save_session(SessionData(session_id="s3", agent_name="a"))
