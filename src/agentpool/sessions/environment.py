"""Where a session's turns run, and what they should know about it.

A protocol server serves several sessions with the pool's agents, each session for its
own client: its own execution environment (the client's file system and terminals, its
working directory) and instructions (the working directory, the client's own system
prompt). The server makes a session's :class:`SessionEnvironment` current while it acts
for the session (``use_session_environment``); agents then run their tools in it
(``BaseAgent.env``) and native agents add its instructions to their own.

It is held in a context variable, so it reaches everything a turn runs in its task and the
tasks it starts: subagents' turns, background tasks. Work that runs in other tasks (MCP
tool calls through the tool bridge, requests of a nested ACP agent) captures it with the
turn and activates it there.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Generator

    from exxec import ExecutionEnvironment

    from agentpool.resource_providers import ResourceProvider


@dataclass(frozen=True)
class SessionEnvironment:
    """A session's execution environment and instructions."""

    env: ExecutionEnvironment
    """Where the session's tools run (files, commands, terminals)."""

    instructions: str = ""
    """What agents should know about it: working directory, the client's instructions."""

    providers: tuple[ResourceProvider, ...] = ()
    """Resources of this session only (its client's MCP servers, its workspace's skills).

    Agents are shared by sessions: their tool managers add these to their own
    providers while the session acts (``ToolManager.providers``).
    """


_CURRENT: ContextVar[SessionEnvironment | None] = ContextVar(
    "agentpool_session_environment", default=None
)


def current_session_environment() -> SessionEnvironment | None:
    """The environment of the session acting in this context, if one is set."""
    return _CURRENT.get()


def current_session_providers() -> tuple[ResourceProvider, ...]:
    """Resource providers of the session acting in this context (none without one)."""
    environment = _CURRENT.get()
    return environment.providers if environment is not None else ()


def current_instructions() -> str:
    """Instructions of the session acting in this context (empty without one)."""
    environment = _CURRENT.get()
    return environment.instructions if environment is not None else ""


def instructions_update(started: str, current: str) -> str | None:
    """Prompt text telling a backend session its instructions changed (None if they didn't).

    For agents that give a backend session the session's instructions when it starts (a
    CLI process's system prompt, a thread's developer instructions): a change after that
    reaches the backend with the next turn's prompt, the instructions in full.
    """
    if current == started:
        return None
    body = current or "The session's instructions were cleared."
    return f"<session-instructions>\n{body}\n</session-instructions>"


@contextmanager
def use_session_environment(environment: SessionEnvironment | None) -> Generator[None]:
    """Make ``environment`` current while the block runs (None: keep the current one).

    Restores the previous value by value instead of with a token, so leaving the block
    from another context (an async generator closed elsewhere) can't fail.
    """
    if environment is None:
        yield
        return
    previous = _CURRENT.get()
    _CURRENT.set(environment)
    try:
        yield
    finally:
        _CURRENT.set(previous)


@contextmanager
def without_session_environment() -> Generator[None]:
    """Temporarily clear the acting session environment (for agent-wide queries)."""
    previous = _CURRENT.get()
    _CURRENT.set(None)
    try:
        yield
    finally:
        _CURRENT.set(previous)


@dataclass(frozen=True, slots=True)
class SubagentRunContext:
    """Identifies the active subagent run in this async context."""

    source_name: str
    """Name of the subagent or team member currently executing."""

    parent_tool_call_id: str | None = None
    """Tool call ID in the parent session that launched this subagent, if any."""

    depth: int = 1
    """Nesting depth (1 = direct child, 2 = grandchild, ...)."""

    @property
    def key(self) -> str:
        """Stable run key matching ``SubagentSessions``."""
        return self.parent_tool_call_id or f"{self.source_name}:{self.depth}"


_CURRENT_SUBAGENT: ContextVar[SubagentRunContext | None] = ContextVar(
    "agentpool_subagent_run", default=None
)


def current_subagent_run() -> SubagentRunContext | None:
    """The subagent run active in this context, if any."""
    return _CURRENT_SUBAGENT.get()


@contextmanager
def use_subagent_run(
    source_name: str,
    *,
    parent_tool_call_id: str | None = None,
    depth: int = 1,
) -> Generator[SubagentRunContext]:
    """Mark a subagent run active in this context (restoring by value on exit)."""
    previous = _CURRENT_SUBAGENT.get()
    effective_depth = previous.depth + depth if previous is not None else depth
    run = SubagentRunContext(
        source_name=source_name,
        parent_tool_call_id=parent_tool_call_id,
        depth=effective_depth,
    )
    _CURRENT_SUBAGENT.set(run)
    try:
        yield run
    finally:
        _CURRENT_SUBAGENT.set(previous)
