"""Provider for subagent/task tools with streaming support."""

import asyncio
import datetime as dt
import functools
import re
from typing import TYPE_CHECKING, Any, Literal

from pydantic_ai import ModelRetry, TextPartDelta, ThinkingPartDelta
from upathtools.filesystems.base import WrapperFileSystem

from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool.agents.events import (
    PartDeltaEvent,
    StreamCompleteEvent,
    SubAgentEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
)
from agentpool.agents.events.processors import batch_stream_deltas
from agentpool.log import get_logger
from agentpool.resource_providers import StaticResourceProvider
from agentpool.sessions.environment import use_subagent_run
from agentpool.tools.exceptions import ToolError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fsspec.asyn import AsyncFileSystem

    from agentpool.agents.agent_tasks import TaskOutput
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.events.events import SubAgentType
    from agentpool.messaging import MessageNode
    from agentpool.sessions import Session


logger = get_logger(__name__)

VFS_READ_TOOL = "vfs_read"
"""The tool that reads a background task's output file (vfs toolset)."""

# Set to hold references to background tasks, preventing GC while running
_background_tasks: set[asyncio.Task[Any]] = set()


def _generate_task_id(description: str) -> str:
    """Generate a unique, sortable task ID from timestamp and description.

    Args:
        description: Short task description to include in the ID

    Returns:
        Task ID in format: YYYYMMDD-HHMMSS-description
    """
    timestamp = dt.datetime.now(tz=dt.UTC).strftime("%Y%m%d-%H%M%S")
    # Sanitize description: lowercase, replace spaces/special chars with dashes
    slug = re.sub(r"[^a-z0-9]+", "-", description.lower()).strip("-")[:30]
    return f"{timestamp}-{slug}"


async def _stream_task(
    ctx: AgentContext,
    source_name: str,
    source_type: SubAgentType,
    stream: AsyncIterator[RichAgentStreamEvent[Any]],
    *,
    batch_deltas: bool = False,
    depth: int = 1,
    parent_tool_call_id: str | None = None,
) -> str:
    """Stream a task's execution, emitting SubAgentEvents into parent stream.

    Args:
        ctx: Agent context for emitting events
        source_name: Name of the agent/team executing the task
        source_type: Whether source is "agent" or "team"
        stream: Async iterator of stream events from agent.run_stream()
        batch_deltas: If True, batch consecutive text/thinking deltas for fewer UI updates
        depth: Nesting depth for nested task delegation
        parent_tool_call_id: Tool call ID of the parent task that spawned this subagent

    Returns:
        Final text content from the stream
    """
    if batch_deltas:
        stream = batch_stream_deltas(stream)

    final_content: str = ""
    with use_subagent_run(source_name, parent_tool_call_id=parent_tool_call_id, depth=depth):
        async for event in stream:
            # Handle nested SubAgentEvents - increment depth
            if isinstance(event, SubAgentEvent):
                nested_event = SubAgentEvent(
                    source_name=event.source_name,
                    source_type=event.source_type,
                    event=event.event,
                    depth=event.depth + depth,
                    parent_tool_call_id=event.parent_tool_call_id,
                )
                await ctx.events.emit_event(nested_event)
            else:
                # Wrap the event in SubAgentEvent
                subagent_event = SubAgentEvent(
                    source_name=source_name,
                    source_type=source_type,
                    event=event,
                    depth=depth,
                    parent_tool_call_id=parent_tool_call_id,
                )
                await ctx.events.emit_event(subagent_event)

                # Extract final content from StreamCompleteEvent
                if isinstance(event, StreamCompleteEvent):
                    content = event.message.content
                    final_content = str(content) if content else ""

    return final_content


async def _stream_task_to_fs(
    ctx: AgentContext,
    fs: AsyncFileSystem,
    task_id: str,
    source_name: str,
    stream: AsyncIterator[RichAgentStreamEvent[Any]],
    *,
    parent_tool_call_id: str | None = None,
) -> None:
    """Stream a task's output to internal filesystem.

    Writes streaming output to /tasks/{task_id}/output.md as content arrives. The
    task's activity is not streamed; its end is reported with a ``TaskFinishedEvent``
    (which reaches the parent's stream in its current or a later run).

    Args:
        ctx: Context of the agent that started the task
        fs: The internal filesystem to write to
        task_id: Unique identifier for this task
        source_name: Name of the agent/team executing the task
        stream: Async iterator of stream events from agent.run_stream()
        parent_tool_call_id: Tool call ID of the parent task that spawned this subagent
    """
    output_path = f"/tasks/{task_id}/output.md"
    content_parts: list[str] = []
    final_output: str | None = None

    try:
        with use_subagent_run(source_name, parent_tool_call_id=parent_tool_call_id):
            async for event in stream:
                # Handle nested SubAgentEvents - unwrap inner event
                inner_event = event.event if isinstance(event, SubAgentEvent) else event

                match inner_event:
                    case (
                        PartDeltaEvent(delta=TextPartDelta(content_delta=str(text)))
                        | PartDeltaEvent(delta=ThinkingPartDelta(content_delta=str(text)))
                    ) if text:
                        content_parts.append(text)
                        # Write incrementally (overwrite with accumulated content)
                        await fs._pipe(output_path, "".join(content_parts).encode("utf-8"))
                    case StreamCompleteEvent(message=msg) if msg.content:
                        final_output = str(msg.content)
                        await fs._pipe(output_path, final_output.encode("utf-8"))

        logger.info(
            "Async task completed",
            task_id=task_id,
            source_name=source_name,
            output_path=output_path,
        )
    except asyncio.CancelledError:
        await ctx.events.emit_event(
            TaskFinishedEvent(task_id=task_id, status="cancelled", output_ref=output_path)
        )
        raise
    except Exception as e:
        logger.exception("Async task failed", task_id=task_id, source_name=source_name)
        # Write error to output file
        error_content = f"# Task Failed\n\nTask {task_id} ({source_name}) failed with an error."
        await fs._pipe(output_path, error_content.encode("utf-8"))
        await ctx.events.emit_event(
            TaskFinishedEvent(
                task_id=task_id, status="failed", summary=str(e), output_ref=output_path
            )
        )
    else:
        summary = (final_output or "".join(content_parts))[:500] or None
        await ctx.events.emit_event(
            TaskFinishedEvent(
                task_id=task_id, status="completed", summary=summary, output_ref=output_path
            )
        )


async def _read_task_output(fs: WrapperFileSystem, path: str) -> TaskOutput:
    """What a background task has written to its output file so far."""
    from agentpool.agents.agent_tasks import TaskOutput

    try:
        content = await fs._cat_file(path)
    except FileNotFoundError:  # Nothing written yet
        content = b""
    data = content if isinstance(content, bytes) else str(content).encode()
    return TaskOutput(output=data.decode("utf-8", errors="replace"), total_bytes=len(data))


async def _start_in_background(
    ctx: AgentContext,
    description: str,
    source_name: str,
    stream: AsyncIterator[RichAgentStreamEvent[Any]],
    *,
    session_id: str | None = None,
) -> str:
    """Run a subagent task in the background, its output streamed to the internal fs.

    The task is stoppable and readable through the agent (``/tasks``) while it runs.
    Returns what the model is told.
    """
    task_id = _generate_task_id(description)
    output_path = f"/tasks/{task_id}/output.md"
    ctx.internal_fs.mkdirs(f"/tasks/{task_id}", exist_ok=True)
    fs = WrapperFileSystem(ctx.internal_fs)
    await ctx.events.emit_event(
        TaskStartedEvent(
            task_id=task_id,
            kind="agent",
            description=description,
            tool_call_id=ctx.tool_call_id,
            background=True,
            agent_type=source_name,
            stoppable=True,  # Registered as a local task below
            session_id=session_id,
        )
    )
    task = asyncio.create_task(
        _stream_task_to_fs(
            ctx=ctx,
            fs=fs,
            task_id=task_id,
            source_name=source_name,
            stream=stream,
            parent_tool_call_id=ctx.tool_call_id,
        ),
        name=f"async_task_{task_id}",
    )
    _background_tasks.add(task)  # A reference keeps it from being collected
    task.add_done_callback(_background_tasks.discard)
    ctx.agent.register_local_task(
        task_id, task, functools.partial(_read_task_output, fs, output_path)
    )
    # The file is in the agent's internal filesystem, not on disk: file tools (agentpool's
    # read, an external agent's own) don't reach it, only the vfs toolset's vfs_read does
    if await ctx.agent.tools.get_tools(state="enabled", names=VFS_READ_TOOL):
        how_to_read = f"Use the {VFS_READ_TOOL} tool to check the output file for results."
    else:
        how_to_read = (
            "The output file is in the agent's internal filesystem, which your file tools "
            "can't read. To use the result yourself, run the task with async_mode=False."
        )
    return (
        f"Task started in background.\n"
        f"Task ID: {task_id}\n"
        f"Output will be written to: {output_path}\n"
        f"{how_to_read}"
    )


class SubagentTools(StaticResourceProvider):
    """Provider for task delegation tools with streaming progress."""

    def __init__(
        self,
        name: str = "subagent_tools",
        *,
        batch_stream_deltas: bool = False,
    ) -> None:
        super().__init__(name=name)
        self._batch_stream_deltas = batch_stream_deltas
        for tool in [
            self.create_tool(
                self.list_available_nodes, category="search", read_only=True, idempotent=True
            ),
            self.create_tool(self.task, category="other"),
        ]:
            self.add_tool(tool)

    async def list_available_nodes(  # noqa: D417
        self,
        ctx: AgentContext,
        node_type: Literal["all", "agent", "team"] = "all",
        only_idle: bool = False,
    ) -> str:
        """List available agents and/or teams in the current pool.

        Args:
            node_type: Filter by node type - "all", "agent", or "team"
            only_idle: If True, only returns nodes that aren't currently busy

        Returns:
            List of node names that can be used with the task tool
        """
        if ctx.pool is None:
            msg = "No agent pool available"
            raise ToolError(msg)
        lines: list[str] = []
        if node_type in ("all", "agent"):
            agents = dict(ctx.pool.all_agents)
            if only_idle:
                agents = {n: a for n, a in agents.items() if not a.is_busy()}
            for name, agent in agents.items():
                lines.extend([
                    f"name: {name}",
                    "type: agent",
                    f"description: {agent.description or 'No description'}",
                    "---",
                ])

        if node_type in ("all", "team"):  # List teams
            teams = ctx.pool.teams
            if only_idle:
                teams = {name: team for name, team in teams.items() if not team.is_running}
            for name, team in teams.items():
                lines.extend([
                    f"name: {name}",
                    f"description: {team.description or 'No description'}",
                    "---",
                ])

        return "\n".join(lines) if lines else "No nodes available"

    async def _resolve_child_session(
        self,
        ctx: AgentContext,
        node: MessageNode[Any, Any],
        *,
        context: Literal["isolated", "fork"],
        session_id: str | None,
    ) -> Session | None:
        """The child session a task on ``node`` runs in, or None to run ``node`` as is.

        Only native agents get one: they run on the history they are given. External
        agents (Claude Code, Codex, ACP, ...) continue their own native session whatever
        history they are given, so a child session would only be bookkeeping until each
        session gets its own runtime (``ARCHITECTURE_SESSIONS_AGENTS.md`` §6 step 7).

        A ``session_id`` no longer in the pool's registry (after a restart, or once the
        registry dropped the idle session) is restored from storage, which records the
        session's parent.

        Raises:
            ToolError: ``session_id`` names no child session of this conversation and
                ``node``, or ``node`` is not a native agent.
        """
        from agentpool.agents.native_agent import Agent

        if ctx.pool is None or not isinstance(node, Agent):
            if session_id is not None:
                msg = f"{node.name} cannot continue a session: only native agents run in one"
                raise ToolError(msg)
            return None
        parent = ctx.agent.active_session
        if session_id is not None:
            sessions = ctx.pool.sessions
            found = sessions.get(session_id) or (
                await ctx.pool.storage.load_session(session_id) if ctx.pool.storage else None
            )
            if (
                found is None
                or found.parent_id != parent.session_id
                or found.agent_name != node.name
            ):
                msg = f"No session {session_id!r} of {node.name} in this conversation"
                raise ToolError(msg)
            return await sessions.open(session_id, node.name, agent_type=node.AGENT_TYPE)
        child = parent.child(node.name, fork_history=context == "fork", agent_type=node.AGENT_TYPE)
        return ctx.pool.sessions.register(child)

    async def task(  # noqa: D417
        self,
        ctx: AgentContext,
        agent_or_team: str,
        prompt: str,
        description: str,
        async_mode: bool = False,
        context: Literal["isolated", "fork"] = "isolated",
        session_id: str | None = None,
    ) -> str:
        """Execute a task on an agent or team.

        Launch a task to be executed by a specialized agent or team.

        In synchronous mode (default), the task runs with streaming progress events
        and returns the result when complete.

        In async mode, the task starts in the background and returns immediately
        with a task ID. The output is streamed to /tasks/{task_id}/output.md in
        the internal filesystem, which the vfs_read tool (vfs toolset) reads.

        Args:
            agent_or_team: The agent or team to execute the task
            prompt: The task instructions for the agent or team
            description: A short (3-5 words) description of the task
            async_mode: If True, run in background and return task ID immediately
            context: For native agents: start the task with an empty history ("isolated")
                or with a copy of this conversation ("fork")
            session_id: Continue an earlier task's session (native agents; the result of
                that task names it)
        """
        from agentpool import Team, TeamRun
        from agentpool.agents.base_agent import BaseAgent
        from agentpool.common_types import SupportsRunStream

        if ctx.pool is None:
            msg = "Agent needs to be in a pool to execute tasks"
            raise ToolError(msg)

        if agent_or_team not in ctx.pool.nodes:
            msg = (
                f"No agent or team found with name: {agent_or_team}. "
                f"Available nodes: {', '.join(ctx.pool.nodes.keys())}"
            )
            raise ModelRetry(msg)

        # Determine source type and get node
        node = ctx.pool.nodes[agent_or_team]
        match node:
            case Team():
                source_type: SubAgentType = "team_parallel"
            case TeamRun():
                source_type = "team_sequential"
            case BaseAgent():
                source_type = "agent"
            case _:
                raise ValueError(f"Unexpected node type: {type(node)}")

        if not isinstance(node, SupportsRunStream):
            msg = f"Node {agent_or_team} does not support streaming"
            raise ToolError(msg)

        child_session = await self._resolve_child_session(
            ctx, node, context=context, session_id=session_id
        )
        run_stream = (
            node.run_stream(prompt, session=child_session)
            if isinstance(node, BaseAgent) and child_session is not None
            else node.run_stream(prompt)
        )
        continue_note = (
            f"\n\nSession ID: {child_session.session_id} (pass it as session_id to continue)"
            if child_session is not None
            else ""
        )

        logger.info(
            "Executing task",
            agent_or_team=agent_or_team,
            description=description,
            async_mode=async_mode,
            child_session_id=child_session.session_id if child_session else None,
        )

        if async_mode:
            started = await _start_in_background(
                ctx,
                description,
                agent_or_team,
                run_stream,
                session_id=child_session.session_id if child_session else None,
            )
            return f"{started}{continue_note}"

        # Synchronous mode - stream with SubAgentEvent wrapping
        task_id = ctx.tool_call_id or _generate_task_id(description)
        await ctx.events.emit_event(
            TaskStartedEvent(
                task_id=task_id,
                kind="agent",
                description=description,
                tool_call_id=ctx.tool_call_id,
                agent_type=agent_or_team,
                session_id=child_session.session_id if child_session else None,
            )
        )
        try:
            result = await _stream_task(
                ctx,
                source_name=agent_or_team,
                source_type=source_type,
                stream=run_stream,
                batch_deltas=self._batch_stream_deltas,
                parent_tool_call_id=ctx.tool_call_id,
            )
        except asyncio.CancelledError:
            await ctx.events.emit_event(TaskFinishedEvent(task_id=task_id, status="cancelled"))
            raise
        except Exception as e:
            finished = TaskFinishedEvent(task_id=task_id, status="failed", summary=str(e))
            await ctx.events.emit_event(finished)
            raise
        await ctx.events.emit_event(TaskFinishedEvent(task_id=task_id, status="completed"))
        return f"{result}{continue_note}"
