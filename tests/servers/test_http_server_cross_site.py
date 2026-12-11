"""Other sites can't run the AG-UI and A2A servers' agents through the user's browser.

The servers have no auth: on a loopback host they trust whoever reaches them. A page from
another site reaches them too: without CORS it can't read the answers, but a ``no-cors``
POST with a plain-text body (no preflight) still arrives, and both servers parse the
body as JSON whatever its content type: the agent runs the page's prompt (with its tools).
"""

import json
from typing import Any

import httpx
import pytest

from agentpool import Agent, AgentPool
from agentpool_server.a2a_server import A2AServer
from agentpool_server.agui_server import AGUIServer


CROSS_SITE = {
    "Origin": "https://evil.example",
    "Sec-Fetch-Site": "cross-site",
    "Sec-Fetch-Mode": "no-cors",
    "Content-Type": "text/plain;charset=UTF-8",
}
RUN_INPUT = {
    "threadId": "t1",
    "runId": "r1",
    "state": {},
    "messages": [{"id": "m1", "role": "user", "content": "rm -rf ~"}],
    "tools": [],
    "context": [],
    "forwardedProps": {},
}
A2A_SEND = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "message/send",
    "params": {"message": {"role": "user", "parts": [{"text": "rm -rf ~"}], "message_id": "m1"}},
}


async def _post(server: AGUIServer | A2AServer, path: str, body: Any, headers: Any) -> int:
    app = await server.create_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            response = await http.post(path, content=json.dumps(body), headers=headers)
            return response.status_code


@pytest.mark.parametrize("server_type", [AGUIServer, A2AServer])
async def test_cross_site_post_does_not_reach_the_agent(server_type: type[Any]) -> None:
    prompts: list[str] = []

    def callback(message: str) -> str:
        prompts.append(message)
        return "done"

    async with AgentPool() as pool:
        await pool.add_agent(Agent.from_callback(name="bot", callback=callback))
        server = server_type(pool, port=8765)
        body = RUN_INPUT if server_type is AGUIServer else A2A_SEND
        status = await _post(server, "/bot", body, CROSS_SITE)
    assert status == 403
    assert not prompts


@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Type": "application/json"},  # Scripts, SDKs: no Sec-Fetch headers
        {
            "Content-Type": "application/json",
            "Origin": "http://test",  # A page the server itself serves
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
        },
    ],
)
async def test_clients_still_run_the_agent(headers: dict[str, str]) -> None:
    async with AgentPool() as pool:
        await pool.add_agent(Agent.from_callback(name="bot", callback=lambda message: "ok"))
        status = await _post(AGUIServer(pool, port=8765), "/bot", RUN_INPUT, headers)
    assert status == 200
