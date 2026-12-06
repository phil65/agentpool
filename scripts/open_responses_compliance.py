"""Run the Open Responses compliance suite against `agentpool serve-api`.

The suite (``bin/compliance-test.ts`` of ``openresponses/openresponses``, run with bun) is
checked out at a pinned commit into the user cache directory, unless ``--suite`` names a
checkout. The server runs a test-model agent, so no model API is called.

Usage:
    uv run python scripts/open_responses_compliance.py
    uv run python scripts/open_responses_compliance.py --suite ~/dev/oss/openresponses
"""

import argparse
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from platformdirs import user_cache_path


SUITE_REPO = "https://github.com/openresponses/openresponses"
SUITE_COMMIT = "dce9ddb91921427c2ba06901c7dfaf0cc7056799"
"""The suite's commit (the repo has no tags): bump it with the pinned spec release."""

TESTS = [
    "basic-response",
    "assistant-phase",
    "response-output-phase-schema",
    "streaming-response",
    "system-prompt",
    "tool-calling",
    "image-input",
    "multi-turn",
    "compact-response",
    "compact-missing-model",
    "websocket-response",
    "websocket-sequential-responses",
    "websocket-continuation",
    "websocket-reconnect-store-false-recovery",
    "websocket-previous-response-not-found",
    "websocket-failed-continuation-evicts-cache",
    "websocket-compact-new-chain",
]
"""The suite's tests: all of them, over HTTP and WebSocket."""

CONFIG = """\
agents:
  assistant:
    type: native
    model: "test:Hello from agentpool"
storage:
  providers:
    - type: sql
      url: "sqlite:///{db}"
"""


def _checkout() -> Path:
    """The suite at ``SUITE_COMMIT`` (cloned on first use)."""
    path = user_cache_path("agentpool", appauthor=False) / f"openresponses-{SUITE_COMMIT[:12]}"
    if not (path / "bin" / "compliance-test.ts").exists():
        path.mkdir(parents=True, exist_ok=True)
        for cmd in (
            ["git", "init", "-q"],
            ["git", "fetch", "-q", "--depth", "1", SUITE_REPO, SUITE_COMMIT],
            ["git", "checkout", "-q", "FETCH_HEAD"],
        ):
            subprocess.run(cmd, cwd=path, check=True)
    return path


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, process: subprocess.Popen[bytes], log: Path) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"serve-api exited:\n{log.read_text(errors='replace')}")
        try:
            with urllib.request.urlopen(f"{url}/models", timeout=2):
                return
        except urllib.error.URLError, ConnectionError, TimeoutError:
            time.sleep(0.25)
    raise SystemExit("serve-api did not start within 60 s")


def main() -> int:
    """Start serve-api, run the suite's tests against it, return its exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, help="A checkout of openresponses/openresponses")
    args = parser.parse_args()
    bun = shutil.which("bun")
    if bun is None:
        raise SystemExit("bun is required: https://bun.sh")
    suite = args.suite.expanduser() if args.suite else _checkout()
    if not (suite / "node_modules").exists():
        subprocess.run([bun, "install", "--frozen-lockfile"], cwd=suite, check=True)
    with tempfile.TemporaryDirectory(prefix="open-responses-") as tmp:
        config = Path(tmp) / "agentpool.yml"
        config.write_text(CONFIG.format(db=(Path(tmp) / "history.db").as_posix()))
        port = _free_port()
        url = f"http://127.0.0.1:{port}/v1"
        log = Path(tmp) / "serve-api.log"
        env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
        cmd = [sys.executable, "-m", "agentpool_cli", "serve-api", str(config), "--port", str(port)]
        with log.open("wb") as log_file:
            server = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            _wait_ready(url, server, log)
            suite_cmd = [
                bun,
                "run",
                "bin/compliance-test.ts",
                "--base-url",
                url,
                "--api-key",
                "none",
                "--model",
                "assistant",
                "--filter",
                ",".join(TESTS),
            ]
            result = subprocess.run(suite_cmd, cwd=suite, check=False)
        finally:
            server.terminate()
            server.wait(timeout=30)
        if result.returncode != 0:
            print(log.read_text(errors="replace")[-5000:], file=sys.stderr)
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
