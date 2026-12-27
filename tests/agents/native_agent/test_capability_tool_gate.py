"""Tools of pydantic-ai capabilities go through the agent's hooks and approvals (#103)."""

from dataclasses import dataclass, field
import json
from typing import TYPE_CHECKING, Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ApprovalRequired
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.toolsets import FunctionToolset
import pytest

from agentpool import Agent, FunctionTool
from agentpool.hooks import AgentHooks, CallableHook
from agentpool.tools.decisions import Approve, Deny
from agentpool.ui.mock_provider import MockInputProvider


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai import RunContext
    from pydantic_ai.messages import ModelMessage, ToolCallPart
    from pydantic_ai.tools import ToolDefinition

    from agentpool.agents.context import AgentContext
    from agentpool.hooks import HookResult
    from agentpool.messaging import ChatMessage


@dataclass
class Commands(AbstractCapability[Any]):
    """Brings a tool of its own."""

    ran: list[str] = field(default_factory=list)
    requires_approval: bool = False

    def get_toolset(self) -> FunctionToolset[Any]:
        def run_command(command: str) -> str:
            """Run a shell command."""
            self.ran.append(command)
            return f"ran {command}"

        toolset = FunctionToolset[Any]()
        toolset.add_function(run_command, requires_approval=self.requires_approval)
        return toolset


@dataclass
class AskAbout(AbstractCapability[Any]):
    """Asks about every command not remembered, the way pydantic-ai-harness's `Permissions` does."""

    person_only: bool = False
    remembered: set[str] = field(default_factory=set)
    judged: list[str] = field(default_factory=list)

    async def before_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        command = args["command"]
        self.judged.append(command)
        if ctx.tool_call_approved:
            assert isinstance(ctx.tool_call_metadata, dict)
            approval = ctx.tool_call_metadata["approval"]
            assert approval["approved_by"] == "person"
            if approval["remember"]:
                self.remembered.add(command)
        elif command not in self.remembered:
            request = {"subject": command, "person_only": self.person_only}
            raise ApprovalRequired(metadata={"permissions": request})
        return args


def _calling(*commands: str) -> FunctionModel:
    """A model that runs each command in a step of its own, then answers (every turn)."""
    left: list[str] = []

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            left[:] = commands
        if not left:
            yield "done"
            return
        args = json.dumps({"command": left.pop(0)})
        call_id = f"call_{len(messages)}"
        yield {0: DeltaToolCall(name="run_command", json_args=args, tool_call_id=call_id)}

    return FunctionModel(stream_function=stream)


def _returns(message: ChatMessage[Any]) -> list[ToolReturnPart]:
    return [
        part
        for msg in message.to_pydantic_ai()
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]


def _hooks(seen: list[Any], **result: Any) -> AgentHooks:
    def pre(tool_name: str, tool_input: dict[str, Any], **_: object) -> HookResult:
        seen.append((tool_name, tool_input))
        return {"decision": "allow", **result}  # type: ignore[typeddict-item]

    def post(tool_name: str, tool_output: Any, **_: object) -> HookResult:
        seen.append((tool_name, tool_output))
        return {"decision": "allow", "additional_context": "from the hook"}

    return AgentHooks(
        pre_tool_use=[CallableHook(event="pre_tool_use", fn=pre)],
        post_tool_use=[CallableHook(event="post_tool_use", fn=post)],
    )


async def test_tool_hooks_run_for_a_capabilitys_tools() -> None:
    commands, seen = Commands(), []
    hooks = _hooks(seen, modified_input={"command": "ls -a"})
    async with Agent(name="a", model=_calling("ls"), capabilities=[commands], hooks=hooks) as agent:
        result = await agent.run("go")
    assert commands.ran == ["ls -a"]
    assert seen == [("run_command", {"command": "ls"}), ("run_command", "ran ls -a")]
    assert "from the hook" in str(result.to_pydantic_ai())


async def test_a_hook_blocks_a_capabilitys_tool() -> None:
    commands = Commands()
    hooks = _hooks([], decision="deny", reason="not on Fridays")
    async with Agent(name="a", model=_calling("ls"), capabilities=[commands], hooks=hooks) as agent:
        result = await agent.run("go")
    assert commands.ran == []
    [denied] = _returns(result)
    assert denied.outcome == "denied"
    assert "not on Fridays" in str(denied.content)


@pytest.mark.parametrize("own_tool", [True, False])
async def test_hooks_come_before_a_capability_that_asks(own_tool: bool) -> None:
    """The capability judges, and the user sees, the call as the hooks changed it."""
    commands, asking, seen = Commands(), AskAbout(), []

    def run_command(command: str) -> str:
        commands.ran.append(command)
        return command

    provider = MockInputProvider(tool_confirmation=Approve())
    async with Agent(
        name="a",
        model=_calling("ls"),
        tools=[FunctionTool.from_callable(run_command)] if own_tool else [],
        capabilities=[asking] if own_tool else [commands, asking],
        hooks=_hooks(seen, modified_input={"command": "ls -a"}),
        input_provider=provider,
    ) as agent:
        await agent.run("go")
    assert commands.ran == ["ls -a"]
    assert asking.judged == ["ls -a", "ls -a"]
    assert [call.args[0].tool_input for call in provider.calls] == [{"command": "ls -a"}]
    assert len(seen) == 2  # Once before and once after the call


async def test_hooks_see_a_call_approved_before_them() -> None:
    commands = Commands(requires_approval=True)
    provider = MockInputProvider(tool_confirmation=Approve())
    async with Agent(
        name="a",
        model=_calling("ls"),
        capabilities=[commands],
        hooks=_hooks([], decision="deny", reason="no"),
        input_provider=provider,
    ) as agent:
        await agent.run("go")
    assert commands.ran == []


async def test_the_user_sees_what_the_tool_does() -> None:
    provider = MockInputProvider(tool_confirmation=Deny())
    async with Agent(
        name="a",
        model=_calling("ls"),
        capabilities=[Commands(), AskAbout()],
        input_provider=provider,
    ) as agent:
        await agent.run("go")
    [asked] = provider.calls
    assert asked.args[1] == "Run a shell command."


async def test_always_confirming_covers_a_capabilitys_tools() -> None:
    commands = Commands()
    provider = MockInputProvider(tool_confirmation=Deny())
    async with Agent(
        name="a", model=_calling("ls"), capabilities=[commands], input_provider=provider
    ) as agent:
        await agent.set_tool_confirmation_mode("always")
        await agent.run("go")
    assert len(provider.calls) == 1
    assert commands.ran == []


async def test_an_approval_of_the_tool_does_not_answer_a_capability() -> None:
    """Allowing `run_command` for the session doesn't allow the commands a capability asks about."""
    commands, asking = Commands(), AskAbout()
    provider = MockInputProvider(tool_confirmation=Approve(scope="session"))
    async with Agent(
        name="a",
        model=_calling("rm a", "rm b"),
        capabilities=[commands, asking],
        input_provider=provider,
    ) as agent:
        await agent.run("go")
        assert agent.session.overrides.tool_decisions == {}
        assert [call.args[0].once_only for call in provider.calls] == [True, True]
        provider.calls.clear()
        agent.session.overrides.tool_decisions["run_command"] = "approve"  # E.g. in "always" mode
        await agent.set_tool_confirmation_mode("always")
        await agent.run("go")
    assert len(provider.calls) == 2
    assert commands.ran == ["rm a", "rm b"] * 2


class _PicksTheRule(MockInputProvider):
    async def get_tool_confirmation(
        self, context: AgentContext[Any], tool_description: str = ""
    ) -> Any:
        await super().get_tool_confirmation(context, tool_description)
        return Approve(rule=context.rules[0]) if context.rules else Approve()


async def test_a_capability_remembers_what_the_user_allowed_for_the_session() -> None:
    commands = Commands()
    provider = _PicksTheRule()
    async with Agent(
        name="a",
        model=_calling("rm a", "rm a", "rm b"),
        capabilities=[commands, AskAbout()],
        input_provider=provider,
    ) as agent:
        await agent.run("go")
    labels = [call.args[0].rules[0].label for call in provider.calls]
    assert labels == ["Allow `rm a` for this session", "Allow `rm b` for this session"]
    assert commands.ran == ["rm a", "rm a", "rm b"]


async def test_no_rule_for_a_call_only_a_person_may_approve() -> None:
    provider = _PicksTheRule()
    async with Agent(
        name="a",
        model=_calling("rm a", "rm a"),
        capabilities=[Commands(), AskAbout(person_only=True)],
        input_provider=provider,
    ) as agent:
        await agent.run("go")
    assert [call.args[0].rules for call in provider.calls] == [(), ()]


async def test_harness_permissions(tmp_path: Path) -> None:
    """The real thing: remembered by path across turns, and protected files need a person."""
    pytest.importorskip("pydantic_ai_harness")
    from agentpool.models.agents import NativeAgentConfig

    config = NativeAgentConfig(
        model="test",
        capabilities=[
            {"LocalWorkspace": str(tmp_path)},
            "FileSystem",
            {"Permissions": {"mode": "read-only", "protected_paths": ["secret.txt"]}},
        ],
    )
    paths = ["a.txt", "a.txt", "secret.txt"]

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if isinstance(messages[-1].parts[-1], ToolReturnPart):
            yield "done"
            return
        args = json.dumps({"path": paths.pop(0), "content": "hello"})
        call_id = f"call_{len(messages)}"
        yield {0: DeltaToolCall(name="write_file", json_args=args, tool_call_id=call_id)}

    provider = _PicksTheRule()
    async with Agent(
        name="a",
        model=FunctionModel(stream_function=stream),
        capabilities=config.get_capabilities(),
        input_provider=provider,
    ) as agent:
        for _ in range(3):
            await agent.run("write")
    assert len(provider.calls) == 2
    assert (tmp_path / "a.txt").read_text() == "hello"
    assert (tmp_path / "secret.txt").read_text() == "hello"
