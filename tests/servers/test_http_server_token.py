"""AG-UI and A2A servers take a bearer token, and need one off loopback."""

import json
from typing import Any

import httpx
import pytest

from agentpool import Agent, AgentPool
from agentpool_server.a2a_server import A2AServer
from agentpool_server.agui_server import AGUIServer
from tests.servers.test_http_server_cross_site import RUN_INPUT


A2A_SEND = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "message/send",
    "params": {
        "message": {
            "kind": "message",
            "role": "user",
            "parts": [{"kind": "text", "text": "hi"}],
            "messageId": "m1",
        }
    },
}


async def _post(server: AGUIServer | A2AServer, body: Any, headers: dict[str, str]) -> int:
    app = await server.create_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            headers = {"Content-Type": "application/json", **headers}
            response = await http.post("/bot", content=json.dumps(body), headers=headers)
            return response.status_code


@pytest.mark.parametrize("server_type", [AGUIServer, A2AServer])
@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 401),
        ({"Authorization": "Bearer wrong"}, 401),
        ({"Authorization": "secret"}, 401),
        ({"Authorization": "Bearer secret"}, 200),
    ],
)
async def test_token_is_required(
    server_type: type[Any], headers: dict[str, str], status: int
) -> None:
    prompts: list[str] = []

    def callback(message: str) -> str:
        prompts.append(message)
        return "done"

    async with AgentPool() as pool:
        await pool.add_agent(Agent.from_callback(name="bot", callback=callback))
        server = server_type(pool, port=8765, token="secret")
        body = RUN_INPUT if server_type is AGUIServer else A2A_SEND
        assert await _post(server, body, headers) == status
    if status == 401:
        assert not prompts


@pytest.mark.parametrize("server_type", [AGUIServer, A2AServer])
async def test_every_route_needs_the_token(server_type: type[Any]) -> None:
    """Listings, agent cards and unknown paths too: they tell what the pool has."""
    async with AgentPool() as pool:
        await pool.add_agent(Agent.from_callback(name="bot", callback=lambda m: m))
        app = await server_type(pool, port=8765, token="secret").create_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            for path in ("/", "/bot", "/bot/.well-known/agent-card.json", "/nothing"):
                for method in ("GET", "POST", "OPTIONS"):
                    assert (await http.request(method, path)).status_code == 401, (method, path)
            allowed = {"Authorization": "Bearer secret"}
            assert (await http.get("/", headers=allowed)).status_code == 200


@pytest.mark.parametrize("server_type", [AGUIServer, A2AServer])
@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com"])
async def test_non_loopback_host_needs_a_token(server_type: type[Any], host: str) -> None:
    async with AgentPool() as pool:
        with pytest.raises(ValueError, match="requires a token"):
            server_type(pool, host=host)
        assert server_type(pool, host=host, token="secret").token == "secret"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1"])
async def test_loopback_host_needs_none(host: str) -> None:
    async with AgentPool() as pool:
        assert AGUIServer(pool, host=host).token is None


async def test_empty_token_is_refused() -> None:
    async with AgentPool() as pool:
        with pytest.raises(ValueError, match="must not be empty"):
            AGUIServer(pool, token="")


def test_serve_agui_refuses_non_loopback_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    import click
    from typer.testing import CliRunner

    from agentpool_cli.__main__ import cli

    monkeypatch.delenv("AGENTPOOL_AGUI_TOKEN", raising=False)
    result = CliRunner().invoke(cli, ["serve-agui", "--host", "0.0.0.0"])
    assert result.exit_code == 2
    # Rich colours the message on CI (GITHUB_ACTIONS forces colour): compare the plain text
    assert "requires --token" in click.unstyle(result.output)


def test_serve_a2a_refuses_non_loopback_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    import click
    from typer.testing import CliRunner

    from agentpool_cli.__main__ import cli

    monkeypatch.delenv("AGENTPOOL_A2A_TOKEN", raising=False)
    result = CliRunner().invoke(cli, ["serve-a2a", "--host", "0.0.0.0"])
    assert result.exit_code == 2
    assert "requires --token" in click.unstyle(result.output)
