"""delete_path treats glob characters in names as literals."""

from fsspec.implementations.memory import MemoryFileSystem
from upathtools import to_async_fs

from agentpool import Agent, AgentContext
from agentpool.tool_impls.delete_path import create_delete_path_tool


async def test_delete_bracket_names_keeps_character_class_siblings():
    fs = MemoryFileSystem(skip_instance_cache=True)
    fs.store = {}
    fs.pseudo_dirs = [""]
    siblings = ["/mem/app/l/keep", "/mem/app/s/keep", "/mem/d.tsx", "/mem/i.tsx"]
    for path in ["/mem/[id].tsx", "/mem/app/[slug]/[id]/page", *siblings]:
        fs.pipe(path, b"x")
    agent = Agent[None](name="delete_agent", model="test")
    ctx = AgentContext(node=agent, tool_call_id="c", tool_name="delete_path", tool_input={})
    tool = create_delete_path_tool(fs=to_async_fs(fs))

    file_result = await tool.execute_and_unwrap(ctx=ctx, path="/mem/[id].tsx")
    dir_result = await tool.execute_and_unwrap(ctx=ctx, path="/mem/app/[slug]", recursive=True)

    assert file_result.get("deleted") is True
    assert dir_result.get("deleted") is True
    assert sorted(fs.find("/mem")) == siblings
    assert not fs.exists("/mem/app/[slug]")
