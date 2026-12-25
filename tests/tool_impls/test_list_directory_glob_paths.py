"""list_directory treats glob characters in directory names as literals (#164)."""

import sys
from typing import TYPE_CHECKING

from fsspec.implementations.memory import MemoryFileSystem
import pytest
from upathtools import to_async_fs

from agentpool import Agent, AgentContext
from agentpool.tool_impls.list_directory import create_list_directory_tool


if TYPE_CHECKING:
    from pathlib import Path

    from agentpool.tools.base import ToolResult


BACKENDS = ["local", "/mem", "memory://mem"]
WILDCARD_BACKENDS = [
    pytest.param(
        "local",
        marks=pytest.mark.skipif(
            sys.platform == "win32",
            reason="Windows does not allow '?' or '*' in local filesystem names",
        ),
    ),
    "/mem",
    "memory://mem",
]


@pytest.fixture
def ctx() -> AgentContext:
    agent = Agent[None](name="list_agent", model="test")
    return AgentContext(node=agent, tool_call_id="c", tool_name="list_directory", tool_input={})


def _write_local(root: Path, rel: str, content: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _memory_fs() -> MemoryFileSystem:
    fs = MemoryFileSystem(skip_instance_cache=True)
    fs.store = {}
    fs.pseudo_dirs = [""]
    fs.mkdir("/mem")
    return fs


async def _list_directory(
    backend: str,
    tmp_path: Path,
    ctx: AgentContext,
    files: dict[str, str],
    rel_dir: str,
    *,
    pattern: str = "*",
) -> str:
    """Write ``files`` and list ``rel_dir`` on the local disk or a memory filesystem."""
    if backend == "local":
        for rel, content in files.items():
            _write_local(tmp_path, rel, content)
        tool = create_list_directory_tool()
        listed = tmp_path / rel_dir.rstrip("/")
        path = f"{listed}/" if rel_dir.endswith("/") else str(listed)
    else:
        fs = _memory_fs()
        for rel, content in files.items():
            fs.pipe(f"/mem/{rel}", content.encode())
        tool = create_list_directory_tool(fs=to_async_fs(fs))
        path = f"{backend}/{rel_dir}"
    result: ToolResult | str = await tool.execute_and_unwrap(ctx=ctx, path=path, pattern=pattern)
    return str(result)


def _assert_listed(listing: str, expected: str, *absent: str) -> None:
    assert expected in listing
    assert "*Empty directory*" not in listing
    for name in absent:
        assert name not in listing


@pytest.mark.parametrize("backend", BACKENDS)
async def test_list_bracket_id_directory(backend: str, tmp_path: Path, ctx: AgentContext):
    listing = await _list_directory(
        backend,
        tmp_path,
        ctx,
        {"app/[id]/page.tsx": "export default 1"},
        "app/[id]",
    )
    _assert_listed(listing, "page.tsx")


@pytest.mark.parametrize("backend", BACKENDS)
async def test_list_bracket_id_directory_ignores_character_class_siblings(
    backend: str, tmp_path: Path, ctx: AgentContext
):
    listing = await _list_directory(
        backend,
        tmp_path,
        ctx,
        {
            "app/[id]/page.tsx": "from id",
            "app/i/from_i.tsx": "from i",
            "app/d/from_d.tsx": "from d",
        },
        "app/[id]",
    )
    _assert_listed(listing, "page.tsx", "from_i.tsx", "from_d.tsx")


@pytest.mark.parametrize("backend", BACKENDS)
async def test_list_catch_all_slug_directory(backend: str, tmp_path: Path, ctx: AgentContext):
    listing = await _list_directory(
        backend,
        tmp_path,
        ctx,
        {"app/[...slug]/page.tsx": "export default 1"},
        "app/[...slug]",
    )
    _assert_listed(listing, "page.tsx")


@pytest.mark.parametrize("backend", BACKENDS)
async def test_list_route_group_directory(backend: str, tmp_path: Path, ctx: AgentContext):
    listing = await _list_directory(
        backend,
        tmp_path,
        ctx,
        {"app/(group)/page.tsx": "export default 1"},
        "app/(group)",
    )
    _assert_listed(listing, "page.tsx")


@pytest.mark.parametrize("backend", WILDCARD_BACKENDS)
async def test_list_question_mark_directory_ignores_sibling(
    backend: str, tmp_path: Path, ctx: AgentContext
):
    listing = await _list_directory(
        backend,
        tmp_path,
        ctx,
        {
            "app/what?/a.ts": "from what?",
            "app/whata/leak.ts": "from whata",
        },
        "app/what?",
    )
    _assert_listed(listing, "a.ts", "leak.ts")


@pytest.mark.parametrize("backend", WILDCARD_BACKENDS)
async def test_list_star_directory_ignores_sibling(backend: str, tmp_path: Path, ctx: AgentContext):
    listing = await _list_directory(
        backend,
        tmp_path,
        ctx,
        {
            "app/star*/x.ts": "from star*",
            "app/starry/leak.ts": "from starry",
        },
        "app/star*",
    )
    _assert_listed(listing, "x.ts", "leak.ts")


@pytest.mark.parametrize("backend", BACKENDS)
async def test_list_bracket_id_directory_with_trailing_slash(
    backend: str, tmp_path: Path, ctx: AgentContext
):
    listing = await _list_directory(
        backend,
        tmp_path,
        ctx,
        {"app/[id]/page.tsx": "export default 1"},
        "app/[id]/",
    )
    _assert_listed(listing, "page.tsx")


@pytest.mark.parametrize("backend", BACKENDS)
async def test_list_bracket_id_directory_keeps_caller_pattern_as_glob(
    backend: str, tmp_path: Path, ctx: AgentContext
):
    listing = await _list_directory(
        backend,
        tmp_path,
        ctx,
        {
            "app/[id]/page.tsx": "page",
            "app/[id]/notes.ts": "notes",
        },
        "app/[id]",
        pattern="*.tsx",
    )
    _assert_listed(listing, "page.tsx", "notes.ts")
