"""`agentpool serve-api` as a process: the pool is entered, so storage works on a fresh install."""

import os
import socket
import sqlite3
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import httpx2


if TYPE_CHECKING:
    from pathlib import Path


CONFIG = """
agents:
  assistant:
    type: native
    model: "test:Hello from serve-api"
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_serve_api_stores_conversations_in_a_fresh_database(tmp_path: Path) -> None:
    """Regression: serve-api never entered the pool, so a new database got no tables."""
    config = tmp_path / "agentpool.yml"
    config.write_text(CONFIG)
    data_home = tmp_path / "data"
    port = _free_port()
    # Without PYTEST_CURRENT_TEST: under pytest agentpool stores in memory instead of SQLite
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    env |= {"XDG_DATA_HOME": str(data_home), "AGENTPOOL_API_KEY": "secret"}
    cmd = [sys.executable, "-m", "agentpool_cli", "serve-api", str(config), "--port", str(port)]
    log = tmp_path / "serve-api.log"
    # A file, not a pipe: a pipe nobody reads blocks the server once its buffer is full
    with log.open("wb") as log_file:
        process = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    headers = {"Authorization": "Bearer secret"}
    url = f"http://127.0.0.1:{port}/v1"
    try:
        deadline = time.monotonic() + 60
        while True:
            assert process.poll() is None, log.read_text(errors="replace")[-3000:]
            try:
                if httpx2.get(f"{url}/models", headers=headers).status_code == 200:
                    break
            except httpx2.TransportError:
                pass
            assert time.monotonic() < deadline, "serve-api did not start"
            time.sleep(0.2)

        body = {"model": "assistant", "messages": [{"role": "user", "content": "hi"}]}
        response = httpx2.post(f"{url}/chat/completions", headers=headers, json=body, timeout=30)
        assert response.json()["choices"][0]["message"]["content"] == "Hello from serve-api"
    finally:
        process.terminate()
        process.wait(timeout=30)

    with sqlite3.connect(data_home / "agentpool" / "history.db") as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "conversation" in tables
        assert db.execute("SELECT count(*) FROM message").fetchone()[0] > 0
