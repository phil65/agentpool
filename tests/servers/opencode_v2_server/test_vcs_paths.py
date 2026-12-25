"""Git's file names reach clients as they are on disk, not quoted for a terminal."""

import os
import subprocess
from typing import TYPE_CHECKING, Any

import pytest

from agentpool_server.opencode_v2_server.routes.files import parse_unified_diff


if TYPE_CHECKING:
    from pathlib import Path

    from httpx2 import AsyncClient


def _git(repo: Path, *args: str) -> None:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The server's directory as a repository with changed, renamed and untracked files."""
    # Drop GIT_DIR & co. that git exports to hooks (pre-push runs this test).
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(key)
    _git(tmp_path, "init")
    (tmp_path / ".gitignore").write_text("events/\npermissions.json\n")
    for name in ("a.txt", "größe.txt", "my file.txt", "old.txt"):
        (tmp_path / name).write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "init")
    _git(tmp_path, "mv", "old.txt", "new näme.txt")
    for name in ("a.txt", "größe.txt", "my file.txt", "new näme.txt"):
        with (tmp_path / name).open("a", encoding="utf-8") as file:
            file.write("five\n")
    (tmp_path / "neü file.txt").write_text("one\ntwo\n", encoding="utf-8")
    return tmp_path


async def _data(client: AsyncClient, url: str, **params: str) -> list[dict[str, Any]]:
    response = await client.get(url, params=params)
    assert response.status_code == 200, response.text
    data: list[dict[str, Any]] = response.json()["data"]
    return data


async def test_find_returns_the_names_on_disk(client: AsyncClient, repo: Path) -> None:
    for query, name in (("neü", "neü file.txt"), ("größe", "größe.txt"), ("my f", "my file.txt")):
        found = await _data(client, "/api/fs/find", query=query, type="file")
        assert [f["path"] for f in found] == [str(repo / name)]


async def test_status_has_names_and_line_counts(client: AsyncClient, repo: Path) -> None:
    status = await _data(client, "/api/vcs/status")
    assert {(f["file"], f["additions"], f["deletions"], f["status"]) for f in status} == {
        ("a.txt", 1, 0, "modified"),
        ("größe.txt", 1, 0, "modified"),
        ("my file.txt", 1, 0, "modified"),
        ("new näme.txt", 1, 0, "modified"),
        ("neü file.txt", 0, 0, "added"),
    }


async def test_diff_lists_every_file(client: AsyncClient, repo: Path) -> None:
    diff = await _data(client, "/api/vcs/diff", untracked="files")
    assert {(f["file"], f["additions"], f["deletions"], f["status"]) for f in diff} == {
        ("a.txt", 1, 0, "modified"),
        ("größe.txt", 1, 0, "modified"),
        ("my file.txt", 1, 0, "modified"),
        ("new näme.txt", 1, 0, "modified"),
        ("neü file.txt", 2, 0, "added"),
    }
    assert all(f["patch"].count("diff --git") == 1 for f in diff)


def test_diff_headers_with_quoted_names() -> None:
    """Quotes, backslashes and control characters stay quoted, on one side or both."""
    patch = (
        "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-x\n+y\n"
        r'diff --git "a/s\"ü\".txt" "b/s\"ü\".txt"'
        "\n@@ -1 +1 @@\n-x\n+y\n"
        r'diff --git a/plain.txt "b/tab\tback\\slash\001中.txt"'
        "\nsimilarity index 100%\n"
        r'diff --git "a/tab\t.txt" b/plain again.txt'
        "\nsimilarity index 100%\n"
    )
    assert [(f.file, f.additions, f.deletions) for f in parse_unified_diff(patch)] == [
        ("a.txt", 1, 1),
        ('s"ü".txt', 1, 1),
        ("tab\tback\\slash\x01中.txt", 0, 0),
        ("plain again.txt", 0, 0),
    ]
