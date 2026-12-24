"""Command and prompt hook fixes (issue #59.4)."""

import asyncio
import shlex
import sys
from typing import TYPE_CHECKING, Any

from exxec.local_provider import LocalExecutionEnvironment
import pytest

from agentpool.hooks.command import CommandHook, _parse_success_output
from agentpool.hooks.prompt import PromptHook


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [
    pytest.mark.timeout(60),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell commands"),
]


def test_json_without_decision_keeps_its_fields() -> None:
    result = _parse_success_output('{"additionalContext": "ctx", "reason": "r"}')
    assert result["decision"] == "allow"
    assert result.get("additional_context") == "ctx"
    assert result.get("reason") == "r"


async def test_hook_env_applies_with_the_agents_environment() -> None:
    hook = CommandHook(
        "pre_run",
        """echo "{\\"additionalContext\\": \\"$HOOK_VALUE\\"}" """,
        env={"HOOK_VALUE": "x y"},
    )
    agent_env = LocalExecutionEnvironment(inherit_env=True)
    result = await hook.execute({"event": "pre_run"}, env=agent_env)
    assert result.get("additional_context") == "x y"


async def test_project_dir_with_spaces_is_quoted(tmp_path: Path) -> None:
    project = tmp_path / "my project"
    project.mkdir()
    (project / "marker").write_text("found")
    hook = CommandHook("pre_run", "cat $PROJECT_DIR/marker", env={"PROJECT_DIR": str(project)})
    result = await hook.execute({"event": "pre_run"})
    assert result.get("additional_context") == "found"


async def test_prompt_hook_enforces_its_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    hook = PromptHook("pre_run", "Decide: $PROMPT", timeout=0.1)

    async def slow(prompt: str) -> Any:
        await asyncio.sleep(30)

    monkeypatch.setattr(hook, "_query_llm", slow)
    result = await asyncio.wait_for(hook.execute({"event": "pre_run"}), 10)
    assert result["decision"] == "allow"  # Fails open, like other hook errors


@pytest.mark.parametrize("code", ["echo hi\necho bye", "a\tb", r"C:\new\path"])
async def test_hook_input_reaches_the_command_unchanged(code: str) -> None:
    """#76.1: escapes in the JSON (newlines, tabs, backslashes) aren't expanded on the way."""
    script = (
        "import json, sys; data = json.load(sys.stdin); "
        "print(json.dumps({'decision': 'deny', 'reason': data['tool_input']['code']}))"
    )
    hook = CommandHook("pre_tool_use", f"{sys.executable} -c {shlex.quote(script)}")
    hook_input: Any = {"event": "pre_tool_use", "tool_input": {"code": code}}

    result = await hook.execute(hook_input)

    assert result["decision"] == "deny"
    assert result.get("reason") == code


@pytest.mark.parametrize(
    "command",
    [
        "cd {dir} && {python} check.py",
        "X=1; {python} {dir}/check.py",
        "true\n{python} {dir}/check.py",
        "false || {python} {dir}/check.py",
        "{python} {dir}/check.py  # comment",
    ],
)
async def test_compound_command_gets_the_hook_input(tmp_path: Path, command: str) -> None:
    """#114: the input reaches the whole command, not only the first one of a list."""
    (tmp_path / "check.py").write_text(
        "import json, sys\nprint(json.load(sys.stdin)['tool_name'], file=sys.stderr)\nsys.exit(2)\n"
    )
    full = command.format(dir=shlex.quote(str(tmp_path)), python=shlex.quote(sys.executable))
    hook = CommandHook("pre_tool_use", full)

    result = await hook.execute({"event": "pre_tool_use", "tool_name": "bash"})

    assert result["decision"] == "deny"
    assert result.get("reason") == "bash"
