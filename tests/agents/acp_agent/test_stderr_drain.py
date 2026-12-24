"""An ACP agent that logs more to stderr than a pipe holds (issue #111)."""

import asyncio
import sys

import pytest

from agentpool.agents.acp_agent import ACPAgent


pytestmark = pytest.mark.timeout(60)

# An ACP v1 agent that writes 1 MiB to stderr before it answers a prompt
CHATTY_AGENT = """
import json, os, sys

def send(**message):
    print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)

for line in sys.stdin:
    message = json.loads(line)
    match message.get("method"):
        case "initialize":
            send(id=message["id"], result={"protocolVersion": 1, "agentCapabilities": {}})
        case "session/new":
            send(id=message["id"], result={"sessionId": "s1"})
        case "session/prompt":
            for _ in range(1024):
                os.write(2, b"x" * 1023 + b"\\n")
            content = {"type": "text", "text": "hello"}
            update = {"sessionUpdate": "agent_message_chunk", "content": content}
            send(method="session/update", params={"sessionId": "s1", "update": update})
            send(id=message["id"], result={"stopReason": "end_turn"})
"""


async def test_an_agent_logging_a_lot_to_stderr_still_answers() -> None:
    async with ACPAgent(command=sys.executable, args=["-c", CHATTY_AGENT], name="chatty") as agent:
        result = await asyncio.wait_for(agent.run("hi"), 30)
        assert result.content == "hello"
        drain = agent._stderr_task
        assert drain is not None
    assert drain.done()
    assert agent._stderr_task is None
