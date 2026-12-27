"""`agentpool serve-api` as a process: the pool is entered, so storage works on a fresh install."""

import os
import socket
import sqlite3
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import httpx2
import pytest


if TYPE_CHECKING:
    from pathlib import Path


CONFIG = """
agents:
  assistant:
    type: native
    model: "test:Hello from serve-api"
storage:
  providers:
    - type: sql
      url: "sqlite:///{db}"
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.timeout(300)
def test_serve_api_stores_conversations_in_a_fresh_database(tmp_path: Path) -> None:
    """Regression: serve-api never entered the pool, so a new database got no tables."""
    db = tmp_path / "history.db"  # a path in the config: the data directory differs per OS
    config = tmp_path / "agentpool.yml"
    config.write_text(CONFIG.format(db=db.as_posix()))
    port = _free_port()
    # Without PYTEST_CURRENT_TEST: under pytest agentpool stores in memory instead of SQLite
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    env["AGENTPOOL_API_KEY"] = "secret"
    cmd = [sys.executable, "-m", "agentpool_cli", "serve-api", str(config), "--port", str(port)]
    log = tmp_path / "serve-api.log"
    # A file, not a pipe: a pipe nobody reads blocks the server once its buffer is full
    with log.open("wb") as log_file:
        process = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    headers = {"Authorization": "Bearer secret"}
    url = f"http://127.0.0.1:{port}/v1"
    try:
        # Only against a hang: the start takes about 15 s of CPU, a busy machine far longer
        deadline = time.monotonic() + 180
        while True:
            assert process.poll() is None, log.read_text(errors="replace")[-3000:]
            try:
                if httpx2.get(f"{url}/models", headers=headers).status_code == 200:
                    break
            except httpx2.TransportError:
                pass
            assert time.monotonic() < deadline, "serve-api did not start"
            time.sleep(0.2)

        body = {"model": "assistant", "input": "hi"}  # Responses are stored (chat: stateless)
        response = httpx2.post(f"{url}/responses", headers=headers, json=body, timeout=30)
        output = response.json()["output"]
        assert output[-1]["content"][0]["text"] == "Hello from serve-api"
    finally:
        process.terminate()
        process.wait(timeout=30)

    with sqlite3.connect(db) as conn:
        query = "SELECT name FROM sqlite_master WHERE type='table'"
        tables = {row[0] for row in conn.execute(query)}
        assert "conversation" in tables
        assert conn.execute("SELECT count(*) FROM message").fetchone()[0] > 0
