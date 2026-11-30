"""Two pools chained by MCP events: B's reviewer runs when A's coder finishes a turn."""

import asyncio
import re
import socket
from typing import TYPE_CHECKING, Any

from fastmcp import Client
from pydantic_ai.models.function import AgentInfo, FunctionModel
import uvicorn

from agentpool import Agent, AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_config.pool_server import MCPPoolServerConfig
from agentpool_server.mcp_server.server import MCPServer


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage


async def _coder_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield "Refactored the parser; all tests pass."


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def _reviewer_manifest(url: str) -> AgentsManifest:
    return AgentsManifest.model_validate({
        "agents": {
            "reviewer": {
                "type": "native",
                "model": "test",
                "mcp_servers": [
                    {"type": "streamable-http", "name": "pool_a", "url": url, "events": True}
                ],
                "triggers": [
                    {
                        "type": "mcp_event",
                        "name": "review_coder",
                        "server": "pool_a",
                        "event": "session.turn_completed",
                        "arguments": {"agent": "coder"},
                        "delivery": "poll",
                        "min_poll_interval": 0.05,
                        "resume": False,
                        "prompt": (
                            "Review {{ event.data.agent }} turn {{ event.data.turn_id }} "
                            "({{ event.data.outcome }}): {{ event.data.preview }} "
                            "[agentpool://sessions/{{ event.data.session_id }}/messages/"
                            "{{ event.data.message_id }}]"
                        ),
                    }
                ],
            }
        }
    })


def _review_prompts(agent: Any) -> list[str]:
    return [
        str(m.content)
        for m in agent.conversation.chat_messages
        if m.role == "user" and "Review coder" in str(m.content)
    ]


async def test_a_pool_reacts_to_another_pools_finished_turn() -> None:
    port = _free_port()
    async with AgentPool() as pool_a:
        await pool_a.add_agent(Agent("coder", model=FunctionModel(stream_function=_coder_answer)))
        await pool_a.add_agent(Agent("other", model=FunctionModel(stream_function=_coder_answer)))
        server = MCPServer(pool_a, MCPPoolServerConfig(serve_events=True))
        app = server.fastmcp.http_app(**server.http_options())
        web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        serving = asyncio.create_task(web.serve())
        try:
            while not web.started:
                await asyncio.sleep(0.02)
            url = f"http://127.0.0.1:{port}/mcp"
            async with AgentPool(_reviewer_manifest(url)) as pool_b:
                reviewer = pool_b.get_agent("reviewer")
                await asyncio.sleep(0.3)  # The trigger subscribed: from now on
                await pool_a.get_agent("other").run("not watched")
                answer = await pool_a.get_agent("coder").run("refactor the parser")
                for _ in range(200):
                    if _review_prompts(reviewer):
                        break
                    await asyncio.sleep(0.05)
                (prompt,) = _review_prompts(reviewer)
                # The subscriber reads the whole answer from pool A by its ID
                match = re.search(r"agentpool://sessions/[^/\s]+/messages/[\w-]+", prompt)
                assert match is not None, prompt
                uri = match.group()
                async with Client(url) as client:
                    (content,) = await client.read_resource(uri)
        finally:
            web.should_exit = True
            await serving
    assert "untrusted" in prompt.splitlines()[0]
    assert "(completed): Refactored the parser; all tests pass." in prompt
    assert uri.endswith(f"/messages/{answer.message_id}")
    assert getattr(content, "text", None) == "Refactored the parser; all tests pass."
