"""``${VAR}`` expansion in configuration values (HTTP headers of remote agents)."""

from aclientp.schema.v2 import HttpHeader, McpServerHttp
from pydantic import HttpUrl
import pytest

from agentpool.models.agui_agents import AGUIAgentConfig
from agentpool.utils.env_refs import expand_env_refs
from agentpool_config.mcp_server import SSEMCPServerConfig, StreamableHTTPMCPServerConfig
from agentpool_server.acp_server.converters import convert_acp_mcp_server_to_config


def test_expand_env_refs() -> None:
    env = {"KEY": "secret"}
    headers = {"X-API-Key": "${KEY}", "Authorization": "Bearer $KEY", "Price": "$$5"}
    assert expand_env_refs(headers, env) == {
        "X-API-Key": "secret",
        "Authorization": "Bearer secret",
        "Price": "$5",
    }
    with pytest.raises(ValueError, match="'X' references unset environment variable MISSING"):
        expand_env_refs({"X": "${MISSING}"}, env)


def test_agui_headers_expand_env_refs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_AGUI_TOKEN", "abc")
    config = AGUIAgentConfig(
        endpoint="http://localhost:8000/agent/run",
        headers={"Authorization": "Bearer ${TEST_AGUI_TOKEN}"},
    )
    assert config.get_headers() == {"Authorization": "Bearer abc"}


@pytest.mark.parametrize("kind", [SSEMCPServerConfig, StreamableHTTPMCPServerConfig])
def test_mcp_server_headers_expand_env_refs(
    monkeypatch: pytest.MonkeyPatch,
    kind: type[SSEMCPServerConfig | StreamableHTTPMCPServerConfig],
) -> None:
    monkeypatch.setenv("TEST_MCP_TOKEN", "abc")
    url = HttpUrl("http://localhost:8000/mcp")
    config = kind(url=url, headers={"Authorization": "Bearer ${TEST_MCP_TOKEN}"})
    assert config.resolved_headers == {"Authorization": "Bearer abc"}
    assert kind(url=url).resolved_headers is None


def test_an_acp_clients_mcp_headers_stay_literal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A client must not read the server's environment through an MCP server of its own."""
    monkeypatch.setenv("TEST_MCP_TOKEN", "abc")
    header = HttpHeader(name="X", value="${TEST_MCP_TOKEN} $5 $$")
    server = McpServerHttp(name="x", url="http://localhost:8000/mcp", headers=[header])
    config = convert_acp_mcp_server_to_config(server)
    assert config.resolved_headers == {"X": header.value}
