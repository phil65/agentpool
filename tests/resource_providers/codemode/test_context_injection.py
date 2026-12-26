"""Integration tests for context injection in code execution environment."""

import re
from typing import TYPE_CHECKING

from pydantic_ai import RunContext  # noqa: TC002
import pytest

from agentpool import AgentContext  # noqa: TC001
from agentpool.resource_providers import StaticResourceProvider
from agentpool.resource_providers.codemode.provider import CodeModeResourceProvider
from agentpool.tools.base import FunctionTool


if TYPE_CHECKING:
    from pathlib import Path


async def tool_with_run_context(ctx: RunContext[None], message: str) -> str:
    """Tool that requires RunContext to function."""
    return f"RunContext tool received: {message}"


async def tool_with_agent_context(ctx: AgentContext, message: str) -> str:
    """Tool that requires AgentContext to function."""
    return f"AgentContext tool received: {message} (agent: {ctx.node_name})"


def simple_tool(x: int) -> str:
    """Simple tool without context requirements."""
    return f"Simple result: {x}"


async def dual_context_tool(run_ctx: RunContext[None], agent_ctx: AgentContext, value: int) -> str:
    """Tool that requires both RunContext and AgentContext."""
    return f"Dual context tool: {value}"


async def test_direct_context_call_fails():
    """Test that calling context-dependent tools directly fails."""
    # Create tool that needs RunContext
    tool = FunctionTool.from_callable(tool_with_run_context)
    # Create provider with the context-dependent tool
    static_provider = StaticResourceProvider(tools=[tool])
    code_provider = CodeModeResourceProvider([static_provider])
    # Get the execution namespace directly
    generator = await code_provider._get_code_generator()
    namespace = generator.generate_execution_namespace()
    # Try to call the tool directly without context - this should fail
    tool_func = namespace["tool_with_run_context"]
    # This should fail because we're not providing RunContext (schemez >= 2.5 raises)
    with pytest.raises(TypeError, match="missing 1 required positional argument"):
        await tool_func("test message")


async def test_simple_tool_works():
    """Test that simple tools without context work fine."""
    # Create tool without context requirements
    tool = FunctionTool.from_callable(simple_tool)
    # Create provider
    static_provider = StaticResourceProvider(tools=[tool])
    code_provider = CodeModeResourceProvider([static_provider])
    # Get the execution namespace
    generator = await code_provider._get_code_generator()
    namespace = generator.generate_execution_namespace()
    # Call the simple tool - this should work
    tool_func = namespace["simple_tool"]
    result = await tool_func(42)
    # Should work fine
    assert result == "Simple result: 42"


async def test_context_signature_hiding():
    """Test that context parameters are hidden from user-visible signatures."""
    # Create tool with context
    tool = FunctionTool.from_callable(tool_with_run_context)
    static_provider = StaticResourceProvider(tools=[tool])
    code_provider = CodeModeResourceProvider([static_provider])
    # Get tool description (what user sees)
    tools = await code_provider.get_tools()
    assert len(tools) == 1
    description = tools[0].description
    # The description should show the function signature but without RunContext param
    # User should see: tool_with_run_context(message: str) -> str
    # NOT: tool_with_run_context(ctx: RunContext[None], message: str) -> str
    assert "message: str" in description
    # Check that the RunContext param is specifically hidden from the signature
    # (RunContext may still appear in return types or docstrings, but not as a param)
    assert "ctx: RunContext" not in description
    assert "(ctx:" not in description
    # Verify the signature shows only the message parameter
    # Find the function signature line
    signature_match = re.search(r"async def tool_with_run_context\([^)]*\)", description)
    assert signature_match is not None, "Could not find function signature"
    signature = signature_match.group(0)
    assert "message:" in signature
    assert "ctx:" not in signature


async def test_agent_context_signature_hiding():
    """Test that AgentContext parameters are hidden from user-visible signatures."""
    # Create tool with AgentContext
    tool = FunctionTool.from_callable(tool_with_agent_context)
    static_provider = StaticResourceProvider(tools=[tool])
    code_provider = CodeModeResourceProvider([static_provider])
    # Get tool description (what user sees)
    tools = await code_provider.get_tools()
    assert len(tools) == 1
    description = tools[0].description
    # The description should show the function sig but without AgentContext param
    # User should see: tool_with_agent_context(message: str) -> str
    # NOT: tool_with_agent_context(ctx: AgentContext, message: str) -> str
    assert "message: str" in description
    # Check that the AgentContext parameter is specifically hidden from the signature
    assert "ctx: AgentContext" not in description
    assert "(ctx:" not in description
    # Verify the signature shows only the message parameter
    # Find the function signature line
    signature_match = re.search(r"async def tool_with_agent_context\([^)]*\)", description)
    assert signature_match is not None, "Could not find function signature"
    signature = signature_match.group(0)
    assert "message:" in signature
    assert "ctx:" not in signature


async def test_dual_context_signature_hiding():
    """Test that both RunContext and AgentContext parameters are hidden from tools."""
    # Create tool with both contexts
    tool = FunctionTool.from_callable(dual_context_tool)
    static_provider = StaticResourceProvider(tools=[tool])
    code_provider = CodeModeResourceProvider([static_provider])
    # Get tool description (what user sees)
    tools = await code_provider.get_tools()
    assert len(tools) == 1
    description = tools[0].description
    # The description should show the function signature with only the business param
    # User should see: dual_context_tool(value: int) -> str
    # NOT: dual_context_tool(run_ctx: RunContext[None], agent_ctx:
    # AgentContext, value: int) -> str
    assert "value: int" in description
    # Check that both context parameters are hidden from the signature
    assert "run_ctx: RunContext" not in description
    assert "agent_ctx: AgentContext" not in description
    assert "(run_ctx:" not in description
    assert "(agent_ctx:" not in description
    # Verify the signature shows only the value parameter
    # Find the function signature line
    signature_match = re.search(r"async def dual_context_tool\([^)]*\)", description)
    assert signature_match is not None, "Could not find function signature"
    signature = signature_match.group(0)
    assert "value:" in signature
    assert "run_ctx:" not in signature
    assert "agent_ctx:" not in signature


async def test_remote_code_mode_injects_agent_context(tmp_path: Path) -> None:
    """Remote code mode injects AgentContext into tools regardless of parameter name."""
    from exxec_config import LocalExecutionEnvironmentConfig

    from agentpool import Agent, AgentPool
    from agentpool.resource_providers.codemode.remote_provider import (
        RemoteCodeModeResourceProvider,
    )
    from agentpool_toolsets.builtin.execution_environment import ProcessManagementTools
    from agentpool_toolsets.fsspec_toolset.toolset import FSSpecTools

    sample = tmp_path / "a.txt"
    sample.write_text("hello remote")

    async def custom_agent_ctx_tool(agent_ctx: AgentContext, label: str) -> str:
        """Tool taking agent_ctx under a non-standard parameter name."""
        return f"{label}:{agent_ctx.node_name}"

    custom_provider = StaticResourceProvider(
        tools=[FunctionTool.from_callable(custom_agent_ctx_tool)]
    )
    remote = RemoteCodeModeResourceProvider(
        providers=[
            FSSpecTools(),
            ProcessManagementTools(),
            custom_provider,
        ],
        execution_config=LocalExecutionEnvironmentConfig(),
        server_port=0,
    )
    async with AgentPool() as pool:
        agent = Agent(name="remote_agent", model="test", toolsets=[remote])
        await pool.add_agent(agent)
        ctx = agent.get_context()
        code = (
            "async def main():\n"
            f"    content = await read(path={str(sample)!r})\n"
            "    procs = await list_processes()\n"
            "    tagged = await custom_agent_ctx_tool(label='ok')\n"
            "    return {'content': content, 'procs': procs, 'tagged': tagged}\n"
        )
        result = await remote.execute(ctx, code, title="ctx_test")
    assert result.success, result.error
    assert result.result["content"] == "hello remote"
    assert "No active background processes" in result.result["procs"]
    assert result.result["tagged"] == "ok:remote_agent"


async def test_remote_code_mode_isolates_concurrent_contexts() -> None:
    """Concurrent remote_code_mode executions each receive their own AgentContext."""
    import asyncio

    from exxec_config import LocalExecutionEnvironmentConfig

    from agentpool import Agent, AgentPool
    from agentpool.resource_providers.codemode.remote_provider import (
        RemoteCodeModeResourceProvider,
    )

    async def who_am_i(ctx: AgentContext) -> str:
        """Return the calling agent's name after a brief yield."""
        await asyncio.sleep(0.05)
        return ctx.node_name

    remote = RemoteCodeModeResourceProvider(
        providers=[StaticResourceProvider(tools=[FunctionTool.from_callable(who_am_i)])],
        execution_config=LocalExecutionEnvironmentConfig(),
        server_port=0,
    )
    async with AgentPool() as pool:
        agent_a = Agent(name="alpha", model="test")
        agent_b = Agent(name="beta", model="test")
        await pool.add_agent(agent_a)
        await pool.add_agent(agent_b)
        async with remote:
            code = "async def main():\n    return await who_am_i()\n"
            res_a, res_b = await asyncio.gather(
                remote.execute(agent_a.get_context(), code, title="call_a"),
                remote.execute(agent_b.get_context(), code, title="call_b"),
            )
            handler = remote._code_executor.server_handler if remote._code_executor else None
            assert handler is not None
            assert handler._contexts == {}
    assert res_a.success, res_a.error
    assert res_b.success, res_b.error
    assert res_a.result == "alpha"
    assert res_b.result == "beta"


async def test_remote_code_mode_runs_tools_in_the_environment_of_the_session(
    tmp_path: Path,
) -> None:
    """The tool server runs since the first session's turn: the next session has its own files."""
    from exxec import LocalExecutionEnvironment
    from exxec_config import LocalExecutionEnvironmentConfig

    from agentpool import Agent, AgentPool
    from agentpool.resource_providers.codemode.remote_provider import (
        RemoteCodeModeResourceProvider,
    )
    from agentpool.sessions.environment import SessionEnvironment, use_session_environment
    from agentpool_toolsets.fsspec_toolset.toolset import FSSpecTools

    remote = RemoteCodeModeResourceProvider(
        providers=[FSSpecTools()],
        execution_config=LocalExecutionEnvironmentConfig(),
        server_port=0,
    )
    code = "async def main():\n    return await read(path='a.txt')\n"
    contents = []
    async with AgentPool() as pool:
        agent = Agent(name="shared", model="test", toolsets=[remote])
        await pool.add_agent(agent)
        for name in ("first", "second"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "a.txt").write_text(name)
            env = LocalExecutionEnvironment(cwd=str(tmp_path / name))
            with use_session_environment(SessionEnvironment(env=env)):
                result = await remote.execute(agent.get_context(), code, title=name)
            assert result.success, result.error
            contents.append(result.result)
    assert contents == ["first", "second"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
