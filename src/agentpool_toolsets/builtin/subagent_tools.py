"""Provider for subagent/task tools with streaming support."""

import asyncio
from dataclasses import dataclass
import datetime as dt
import functools
import re
import secrets
from typing import TYPE_CHECKING, Any, Literal

from pydantic_ai import (
    ModelRetry,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)
from upathtools.filesystems.base import WrapperFileSystem

from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool.agents.events import (
    StreamCompleteEvent,
    SubAgentEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
)
from agentpool.agents.events.processors import batch_stream_deltas
from agentpool.agents.runtime import outside_turns
from agentpool.log import get_logger
from agentpool.resource_providers import StaticResourceProvider
from agentpool.sessions.environment import use_subagent_run
from agentpool.tools.exceptions import ToolError
from agentpool.utils.streams import closing


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fsspec.asyn import AsyncFileSystem

    from agentpool.agents.agent_tasks import TaskOutput
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.events.events import SubAgentType
    from agentpool.messaging import MessageNode
    from agentpool.sessions import Session


logger = get_logger(__name__)

MAX_OUTPUT_CHARS = 30_000
"""Output ``read_task_output`` returns at most (its end: the latest)."""

STOP_TIMEOUT = 5.0
"""Seconds ``stop_background_task`` waits for the task to end."""

MAX_FINISHED_TASKS = 200
"""Finished background tasks whose output stays readable by ID."""

# Set to hold references to background tasks, preventing GC while running
_background_tasks: set[asyncio.Task[Any]] = set()


@dataclass
class _BackgroundTask:
    """A task started in the background, also once it finished."""

    session_id: str
    """The session whose turn started it: only that one sees it."""
    description: str
    output_path: str
    task: asyncio.Task[Any]

    @property
    def status(self) -> Literal["running", "completed", "failed", "cancelled"]:
        if not self.task.done():
            return "running"
        if self.task.cancelled():
            return "cancelled"
        if self.task.exception() is not None:  # E.g. reporting its end failed
            return "failed"
        return "completed" if self.task.result() else "failed"


def _session_id(ctx: AgentContext) -> str:
    """The session whose turn calls the tool."""
    session = ctx.runtime.session if ctx.runtime is not None else ctx.agent.active_session
    return session.session_id


def _takes_tasks(agent: BaseAgent[Any, Any]) -> bool:
    """Whether a task given to ``agent`` now starts right away, instead of waiting."""
    if agent.capabilities.concurrent_sessions:  # It gets a session of its own
        return True
    return not agent.is_busy() and not agent.turn_running()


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
    team_results: list[Any],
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
        team_results: Populated by a team's stream once all its members finish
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

    return "\n\n".join(map(str, team_results)) if team_results else final_content


async def _stream_task_to_fs(
    ctx: AgentContext,
    fs: AsyncFileSystem,
    task_id: str,
    source_name: str,
    stream: AsyncIterator[RichAgentStreamEvent[Any]],
    *,
    team_results: list[Any],
    parent_tool_call_id: str | None = None,
) -> bool:
    """Stream a task's output to internal filesystem; returns whether it succeeded.

    Writes streaming output to /tasks/{task_id}/output.md as content arrives. The
    task's activity is not streamed; its end is reported with a ``TaskFinishedEvent``
    (which reaches the parent's stream in its current or a later run).

    Args:
        ctx: Context of the agent that started the task
        fs: The internal filesystem to write to
        task_id: Unique identifier for this task
        source_name: Name of the agent/team executing the task
        stream: Async iterator of stream events from agent.run_stream()
        team_results: Populated by a team's stream once all its members finish
        parent_tool_call_id: Tool call ID of the parent task that spawned this subagent
    """
    output_path = f"/tasks/{task_id}/output.md"
    content_parts: list[str] = []
    final_output: str | None = None

    try:
        # Closed when the task is stopped: the subagent's run ends then, not once collected
        async with closing(stream):
            with use_subagent_run(source_name, parent_tool_call_id=parent_tool_call_id):
                async for event in stream:
                    # Handle nested SubAgentEvents - unwrap inner event
                    inner_event = event.event if isinstance(event, SubAgentEvent) else event

                    match inner_event:  # pydantic-ai's part events: ours are subclasses
                        case (
                            PartStartEvent(part=TextPart(content=text) | ThinkingPart(content=text))
                            | PartDeltaEvent(delta=TextPartDelta(content_delta=str(text)))
                            | PartDeltaEvent(delta=ThinkingPartDelta(content_delta=str(text)))
                        ) if text:
                            content_parts.append(text)
                            # Write incrementally (overwrite with accumulated content)
                            await fs._pipe(output_path, "".join(content_parts).encode("utf-8"))
                        case StreamCompleteEvent(message=msg) if msg.content:
                            final_output = str(msg.content)
                            await fs._pipe(output_path, final_output.encode("utf-8"))

        if team_results:
            final_output = "\n\n".join(map(str, team_results))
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
        return False
    else:
        # The whole text: servers show it as the answer of the task
        summary = final_output or "".join(content_parts) or None
        await ctx.events.emit_event(
            TaskFinishedEvent(
                task_id=task_id, status="completed", summary=summary, output_ref=output_path
            )
        )
        return True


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
    tools: SubagentTools,
    team_results: list[Any],
) -> str:
    """Run a subagent task in the background, its output streamed to the internal fs.

    The task is stoppable and readable through the agent (``/tasks``) while it runs, and
    is recorded in ``started``. Returns what the model is told.
    """
    from agentpool.tools.base import FunctionTool
    from agentpool_toolsets.vfs_toolset import vfs_read

    # Several tasks of one description can start in the same second
    task_id = f"{_generate_task_id(description)}-{secrets.token_hex(2)}"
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
    with outside_turns():  # The turn goes on without it
        task = asyncio.create_task(
            _stream_task_to_fs(
                ctx=ctx,
                fs=fs,
                task_id=task_id,
                source_name=source_name,
                stream=stream,
                team_results=team_results,
                parent_tool_call_id=ctx.tool_call_id,
            ),
            name=f"async_task_{task_id}",
        )
    _background_tasks.add(task)  # A reference keeps it from being collected
    task.add_done_callback(_background_tasks.discard)
    ctx.agent.register_local_task(
        task_id, task, functools.partial(_read_task_output, fs, output_path)
    )
    started = tools._started
    started[task_id] = _BackgroundTask(_session_id(ctx), description, output_path, task)
    finished = [known for known, entry in started.items() if entry.task.done()]
    for known in finished[: max(len(finished) - MAX_FINISHED_TASKS, 0)]:
        del started[known]
    # The file is in the agent's internal filesystem, not on disk: file tools (agentpool's
    # read, an external agent's own) don't reach it, only read_task_output and the vfs
    # toolset's vfs_read do
    # Match the bound reader of this task's toolset. A second toolset can
    # expose the same method under another name with its own task registry.
    enabled = await ctx.agent.tools.get_tools(state="enabled")
    functions = [t for t in enabled if isinstance(t, FunctionTool)]
    reader = next((t.name for t in functions if t.fn == tools.read_task_output), None)
    vfs = next((t.name for t in functions if t.fn is vfs_read), None)
    if reader:
        how_to_read = f"Use the {reader} tool with the task ID to read it."
    elif vfs:
        how_to_read = f"Use the {vfs} tool to check the output file for results."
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
        self._started: dict[str, _BackgroundTask] = {}
        """Tasks started in the background, by task ID (of all sessions)."""
        for tool in [
            self.create_tool(
                self.list_available_nodes, category="search", read_only=True, idempotent=True
            ),
            self.create_tool(self.task, category="other"),
            self.create_tool(
                self.list_background_tasks, category="read", read_only=True, idempotent=True
            ),
            self.create_tool(
                self.read_task_output, category="read", read_only=True, idempotent=True
            ),
            self.create_tool(self.stop_background_task, category="other"),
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
            only_idle: If True, only returns nodes that can start a task right away (agents
                that run several sessions at once always can)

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
                agents = {n: a for n, a in agents.items() if _takes_tasks(a)}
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

    async def list_background_tasks(self, ctx: AgentContext) -> str:
        """List the tasks started in the background in this conversation, and their status.

        Returns:
            Each task's ID, status and description
        """
        own = _session_id(ctx)
        lines = [
            f"{task_id} ({entry.status}): {entry.description}"
            for task_id, entry in self._started.items()
            if entry.session_id == own
        ]
        return "\n".join(lines) or "No background tasks"

    async def read_task_output(self, ctx: AgentContext, task_id: str) -> str:  # noqa: D417
        """Read what a background task has written so far, or its result once it finished.

        Args:
            task_id: ID of the task, as returned when it was started
        """
        entry = self._background_task(ctx, task_id)
        result = await _read_task_output(WrapperFileSystem(ctx.internal_fs), entry.output_path)
        text = result.output[-MAX_OUTPUT_CHARS:]
        cut = len(text) < len(result.output)
        note = f", the last {len(text)} characters of {len(result.output)}" if cut else ""
        return f"Status: {entry.status}{note}\n\n{text or '(no output yet)'}"

    async def stop_background_task(self, ctx: AgentContext, task_id: str) -> str:  # noqa: D417
        """Stop a task running in the background.

        Args:
            task_id: ID of the task, as returned when it was started
        """
        entry = self._background_task(ctx, task_id)
        if entry.task.done():
            return f"Task {task_id} is not running any more ({entry.status})"
        entry.task.cancel()
        await asyncio.wait([entry.task], timeout=STOP_TIMEOUT)
        return f"Task {task_id}: {entry.status}"

    def _background_task(self, ctx: AgentContext, task_id: str) -> _BackgroundTask:
        """Background task ``task_id`` of the conversation calling.

        Raises:
            ToolError: It started none with this ID.
        """
        entry = self._started.get(task_id)
        if entry is None or entry.session_id != _session_id(ctx):
            msg = f"No background task {task_id!r} in this conversation"
            raise ToolError(msg)
        return entry

    async def _resolve_child_session(
        self,
        ctx: AgentContext,
        node: MessageNode[Any, Any],
        *,
        context: Literal["isolated", "fork"],
        session_id: str | None,
    ) -> Session | None:
        """The child session a task on ``node`` runs in, or None to run ``node`` as is.

        Agents with ``capabilities.concurrent_sessions`` get one: native agents run on its
        history, external ones (Claude Code, Codex, ACP, ...) start a backend session for
        it and resume that when it continues. The others have one native session per
        instance, and teams none: their tasks run one at a time, in that session.

        Only native agents start from a copy of this conversation (``context="fork"``): a
        backend session starts empty, whatever history its child session has.

        A ``session_id`` no longer in the pool's registry (after a restart, or once the
        registry dropped the idle session) is restored from storage, which records the
        session's parent.

        Raises:
            ToolError: ``session_id`` names no child session of this conversation and
                ``node``, or ``node`` can't run in one, or not start from a copy.
        """
        from agentpool.agents.base_agent import BaseAgent
        from agentpool.agents.native_agent import Agent

        if context == "fork" and session_id is None and not isinstance(node, Agent):
            msg = (
                f"{node.name} cannot start from a copy of this conversation: only native "
                'agents can. Use context="isolated" and put what it needs to know in the prompt.'
            )
            raise ToolError(msg)
        if (
            ctx.pool is None
            or not isinstance(node, BaseAgent)
            or not node.capabilities.concurrent_sessions
        ):
            if session_id is not None:
                msg = f"{node.name} cannot continue a session: its tasks have none of their own"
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
        with a task ID: list_background_tasks shows what became of it, read_task_output
        its output (so far), stop_background_task stops it.

        Args:
            agent_or_team: The agent or team to execute the task
            prompt: The task instructions for the agent or team
            description: A short (3-5 words) description of the task
            async_mode: If True, run in background and return task ID immediately
            context: Start the task with an empty history ("isolated") or with a copy of
                this conversation ("fork", native agents only)
            session_id: Continue an earlier task's session (the result of that task names
                it, if the agent can continue one)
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
        # The subagent asks (approvals, input) whoever its parent's turn asks
        asks = ctx.input_provider
        # A team's stream carries member events only. The turn collects the results
        # in member order for a parallel team and keeps the last step for a chain.
        team_results: list[Any] = []
        if isinstance(node, Team | TeamRun):
            run_stream = node.stream_turn(
                prompt, session=None, results=team_results, input_provider=asks
            )
        elif child_session is not None:
            run_stream = node.run_stream(prompt, session=child_session, input_provider=asks)
        else:
            run_stream = node.run_stream(prompt, input_provider=asks)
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
                tools=self,
                team_results=team_results,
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
                team_results=team_results,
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
