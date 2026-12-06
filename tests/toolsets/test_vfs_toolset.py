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
