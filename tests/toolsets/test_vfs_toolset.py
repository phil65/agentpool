"""The VFS tools at the root of the agent's filesystem (#75.6)."""

from agentpool import Agent, AgentContext
from agentpool_toolsets.vfs_toolset import vfs_list, vfs_read


async def test_the_root_lists_and_reads_every_file() -> None:
    agent = Agent[None](name="a", model="test")
    ctx = AgentContext(node=agent, tool_call_id="c", tool_name="vfs", tool_input={})
    fs = ctx.overlay_fs
    await fs._pipe_file("execute_code/scripts/test.py", b"print('hi')\n")
    await fs._pipe_file("tasks/t1/output.md", b"# Output\n")
    await fs._pipe_file("readme.md", b"Top level\n")

    listing = await vfs_list(ctx)
    content = await vfs_read(ctx, "/")

    for name in ("/execute_code/scripts/test.py", "/tasks/t1/output.md", "/readme.md"):
        assert name in listing
    for text in ("print('hi')", "# Output", "Top level"):
        assert text in content
    assert "/tasks/t1/output.md" in await vfs_list(ctx, "/tasks")


async def test_vfs_list_and_read_bracket_id_directory_ignores_sibling() -> None:
    agent = Agent[None](name="a", model="test")
    ctx = AgentContext(node=agent, tool_call_id="c", tool_name="vfs", tool_input={})
    fs = ctx.overlay_fs
    await fs._pipe_file("app/[id]/page.tsx", b"content of id route\n")
    await fs._pipe_file("app/i/other.tsx", b"content of i sibling\n")

    listing = await vfs_list(ctx, "app/[id]")
    content = await vfs_read(ctx, "app/[id]")

    assert "/app/[id]/page.tsx" in listing
    assert "other.tsx" not in listing
    assert "content of id route" in content
    assert "content of i sibling" not in content


async def test_vfs_list_and_read_catch_all_slug_directory() -> None:
    agent = Agent[None](name="a", model="test")
    ctx = AgentContext(node=agent, tool_call_id="c", tool_name="vfs", tool_input={})
    fs = ctx.overlay_fs
    await fs._pipe_file("app/[...slug]/page.tsx", b"from slug\n")

    listing = await vfs_list(ctx, "app/[...slug]")
    content = await vfs_read(ctx, "app/[...slug]")

    assert "/app/[...slug]/page.tsx" in listing
    assert "from slug" in content


async def test_vfs_list_and_read_question_mark_directory_ignores_sibling() -> None:
    agent = Agent[None](name="a", model="test")
    ctx = AgentContext(node=agent, tool_call_id="c", tool_name="vfs", tool_input={})
    fs = ctx.overlay_fs
    await fs._pipe_file("app/what?/a.ts", b"from what?\n")
    await fs._pipe_file("app/whata/leak.ts", b"from whata\n")

    listing = await vfs_list(ctx, "app/what?")
    content = await vfs_read(ctx, "app/what?")

    assert "/app/what?/a.ts" in listing
    assert "leak.ts" not in listing
    assert "from what?" in content
    assert "from whata" not in content


async def test_vfs_list_and_read_root() -> None:
    agent = Agent[None](name="a", model="test")
    ctx = AgentContext(node=agent, tool_call_id="c", tool_name="vfs", tool_input={})
    fs = ctx.overlay_fs
    await fs._pipe_file("app/[id]/page.tsx", b"content of id route\n")
    await fs._pipe_file("readme.md", b"Top level\n")

    listing = await vfs_list(ctx, "/")
    content = await vfs_read(ctx, "/")

    assert "/app/[id]/page.tsx" in listing
    assert "/readme.md" in listing
    assert "content of id route" in content
    assert "Top level" in content
