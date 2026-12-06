"""LSP manager shutdown and repomap references (#76.6, #76.7)."""

from unittest.mock import AsyncMock, Mock

from agentpool.diagnostics.lsp_manager import LSPManager
from agentpool.diagnostics.models import LSPServerState
from agentpool.repomap.tags import extract_file_tags


async def test_stop_all_stops_every_server() -> None:
    """#76.6: stopping all doesn't fail after the first server."""
    env = Mock(process_manager=Mock(kill_process=AsyncMock()), execute_command=AsyncMock())
    manager = LSPManager(env=env)
    for server_id in ("pyright", "ruff"):
        manager._servers[server_id] = LSPServerState(
            server_id=server_id, process_id=server_id, port=0, language="python"
        )
    manager._send_request = AsyncMock()  # type: ignore[method-assign]

    await manager.stop_all()

    assert manager._servers == {}
    assert env.process_manager.kill_process.await_count == 2


def test_c_files_get_references_from_the_lexer() -> None:
    """#76.7: definitions without query references fall back to the lexer's names."""
    source = "int helper(int x) { return x + 1; }\nint caller(void) { return helper(42); }\n"
    tags = extract_file_tags(source, "foo.c").tags
    assert {t.name for t in tags if t.kind == "def"} == {"helper", "caller"}
    assert "helper" in {t.name for t in tags if t.kind == "ref"}
