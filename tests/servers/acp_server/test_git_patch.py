"""`git_patch` produces patches git itself applies (v2 diff content)."""

import os
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from agentpool_server.acp_server.converters import git_patch


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(*args: str, cwd: Path) -> None:
    # Without the caller's GIT_* variables: a pre-commit hook sets GIT_DIR / GIT_INDEX_FILE,
    # which would point these commands at the repository being committed to.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Old content", "Updated content"),  # no trailing newline on either side
        ("a\nb\n", "a\nc"),  # the newline goes away
        ("a\nb", "a\nb\nc\n"),  # the newline comes
        ("one\ntwo\nthree\n", "one\n2\nthree\n"),
    ],
)
def test_patch_applies_with_git(tmp_path: Path, old: str, new: str) -> None:
    _git("init", "-q", cwd=tmp_path)
    _git("config", "core.autocrlf", "false", cwd=tmp_path)  # Windows runners convert
    (tmp_path / "file.txt").write_bytes(old.encode())  # no newline translation
    patch = git_patch("/file.txt", old, new)
    (tmp_path / "change.patch").write_bytes(patch.encode())
    _git("apply", "change.patch", cwd=tmp_path)
    assert (tmp_path / "file.txt").read_bytes() == new.encode()


def test_new_file_patch_applies_with_git(tmp_path: Path) -> None:
    _git("init", "-q", cwd=tmp_path)
    _git("config", "core.autocrlf", "false", cwd=tmp_path)  # Windows runners convert
    (tmp_path / "change.patch").write_bytes(git_patch("/new.txt", None, "fresh").encode())
    _git("apply", "change.patch", cwd=tmp_path)
    assert (tmp_path / "new.txt").read_bytes() == b"fresh"
