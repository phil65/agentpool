"""RemoteMCPExecutor: usage instructions name tools as Python identifiers."""

import ast
from unittest.mock import Mock

from agentpool.resource_providers.codemode.helpers import tools_to_codegen
from agentpool.resource_providers.codemode.remote_mcp_execution import RemoteMCPExecutor
from agentpool.tools.base import FunctionTool


def get_weather(city: str) -> str:
    """Weather of a city."""
    return city


def test_usage_imports_are_valid_python_for_dashed_tool_names() -> None:
    tool = FunctionTool.from_callable(get_weather, name_override="get-weather")
    executor = RemoteMCPExecutor(tools_to_codegen([tool]), execution_env=Mock())
    usage = executor.get_tool_description().split("Usage:\n", 1)[1]
    assert "from tools.get_weather import get_weather" in usage
    for line in usage.splitlines():
        ast.parse(line.strip())
