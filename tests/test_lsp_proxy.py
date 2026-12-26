"""Tests for the LSP proxy."""

import sys
from typing import TYPE_CHECKING

from agentpool.diagnostics.lsp_proxy_script import LSPProxy


if TYPE_CHECKING:
    from pathlib import Path


# Language server which sends a notification and a request of its own before the response
CHATTY_SERVER = """
import json
import sys


def send(message):
    body = json.dumps(message).encode()
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode() + body)
    sys.stdout.buffer.flush()


length = int(sys.stdin.buffer.readline().split(b":")[1])
sys.stdin.buffer.readline()
msg_id = json.loads(sys.stdin.buffer.read(length))["id"]
send({"jsonrpc": "2.0", "method": "window/logMessage", "params": {"message": "hi"}})
send({"jsonrpc": "2.0", "id": msg_id, "method": "workspace/configuration", "params": {}})
send({"jsonrpc": "2.0", "id": msg_id, "result": {"capabilities": {}}})
sys.stdin.buffer.read()
"""


async def test_send_request_skips_other_server_messages(tmp_path: Path):
    """The answer to a request is the response with its id, not the next message."""
    proxy = LSPProxy([sys.executable, "-c", CHATTY_SERVER], str(tmp_path / "server.port"))
    await proxy.start()
    try:
        response = await proxy.send_request("initialize", {})
    finally:
        await proxy.shutdown()

    assert response == {"jsonrpc": "2.0", "id": 1, "result": {"capabilities": {}}}
