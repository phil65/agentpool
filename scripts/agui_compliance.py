"""Run AG-UI's reference client against the AG-UI server.

The client (``@ag-ui/client``, pinned) verifies the streams it gets and fails a run that
breaks the protocol; ``agui_compliance.mjs`` holds conversations with it. It is installed
with bun into the user cache directory. The server runs scripted models, so no model API is
called.

Usage:
    uv run python scripts/agui_compliance.py
"""

import argparse
import asyncio
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any
import urllib.error
import urllib.request

from platformdirs import user_cache_path


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai import ModelMessage
    from pydantic_ai.models.function import AgentInfo


CLIENT_VERSION = "1.0.5"
"""The version of ``@ag-ui/client`` and ``@ag-ui/core``."""

CHECKS = Path(__file__).with_suffix(".mjs")


async def _scripted(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Does what the user's last word says, then repeats the results."""
    from pydantic_ai import ToolReturnPart, UserPromptPart
    from pydantic_ai.models.function import DeltaThinkingPart, DeltaToolCall

    if results := [p.content for p in messages[-1].parts if isinstance(p, ToolReturnPart)]:
        yield f"results: {results}"
        return
    prompts = [p for m in messages for p in m.parts if isinstance(p, UserPromptPart)]
    content = prompts[-1].content
    word = content if isinstance(content, str) else str(content[-1])
    call_id = f"call-{len(messages)}"
    match word:
        case "think":
            yield {0: DeltaThinkingPart(content="hmm, ")}
            yield {0: DeltaThinkingPart(content="well")}
            yield "thought"
        case "weather":
            yield "Let me look."
            yield {1: DeltaToolCall(name="weather", json_args='{"city":', tool_call_id=call_id)}
            yield {1: DeltaToolCall(json_args=' "Rome"}')}
        case "remove":
            yield {
                0: DeltaToolCall(name="remove", json_args='{"path": "/a"}', tool_call_id=call_id)
            }
        case "pick":
            yield {0: DeltaToolCall(name="pick", json_args='{"of": 3}', tool_call_id=call_id)}
        case "delegate":
            task = '{"agent_or_team": "helper", "prompt": "remove", "description": "x"}'
            yield {0: DeltaToolCall(name="task", json_args=task, tool_call_id=call_id)}
        case "fail":
            yield "par"
            raise RuntimeError("exploded")
        case _:
            yield f"turn {len(prompts)}: {word}"


async def _serve(port: int) -> None:
    from pydantic_ai.models.function import FunctionModel

    from agentpool import Agent, AgentPool
    from agentpool.agents.agui_agent import AGUIAgent
    from agentpool.tools import FunctionTool
    from agentpool_server.agui_server import AGUIServer
    from agentpool_toolsets.builtin.subagent_tools import SubagentTools

    def weather(city: str) -> str:
        """Get the weather."""
        return f"sunny in {city}"

    def remove(path: str) -> str:
        """Remove a file (not really)."""
        return f"removed {path}"

    tools = [weather, FunctionTool.from_callable(remove, requires_confirmation=True)]
    model = FunctionModel(stream_function=_scripted)
    pool = AgentPool()
    pool.register("helper", Agent(name="helper", model=model, tools=tools))
    agent = Agent(name="assistant", model=model, tools=tools, toolsets=[SubagentTools()])
    pool.register("assistant", agent)
    # The same agent through our client: what the checks say holds for both
    remote = AGUIAgent(endpoint=f"http://127.0.0.1:{port}/assistant", name="remote")
    pool.register("remote", remote)
    server = AGUIServer(pool, host="127.0.0.1", port=port)
    async with server:
        await server.start()


def _install_client(bun: str) -> Path:
    """The directory with the client's packages (installed on first use)."""
    path = user_cache_path("agentpool", appauthor=False) / f"ag-ui-client-{CLIENT_VERSION}"
    if not (path / "node_modules" / "@ag-ui" / "client").exists():
        path.mkdir(parents=True, exist_ok=True)
        (path / "package.json").write_text('{"private": true}')
        packages = [f"@ag-ui/client@{CLIENT_VERSION}", f"@ag-ui/core@{CLIENT_VERSION}", "zod@4"]
        subprocess.run([bun, "add", "--exact", *packages], cwd=path, check=True)
    return path


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, process: subprocess.Popen[bytes], log: Path) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"The server exited:\n{log.read_text(errors='replace')}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except urllib.error.URLError, ConnectionError, TimeoutError:
            time.sleep(0.25)
    raise SystemExit("The server did not start within 60 s")


def main() -> int:
    """Start the server, run the client's checks against it, return their exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", type=int, metavar="PORT", help="Only run the server")
    args = parser.parse_args()
    if args.serve is not None:
        asyncio.run(_serve(args.serve))
        return 0
    if (bun := shutil.which("bun")) is None:
        raise SystemExit("bun is required: https://bun.sh")
    client = _install_client(bun)
    shutil.copy(CHECKS, client / CHECKS.name)  # Where its imports are found
    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    with tempfile.TemporaryDirectory(prefix="ag-ui-") as tmp:
        log = Path(tmp) / "server.log"
        with log.open("wb") as log_file:
            cmd = [sys.executable, __file__, "--serve", str(port)]
            server = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            _wait_ready(url, server, log)
            result = subprocess.run([bun, "run", CHECKS.name, url], cwd=client, check=False)
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
        if result.returncode != 0:
            print(log.read_text(errors="replace")[-5000:], file=sys.stderr)
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
