"""Execution of session turns: inbox draining, agent binding and run streaming.

For agents without ``capabilities.concurrent_sessions``, pool agents are shared instances
holding one active conversation: :class:`AgentBinder` serializes turns per agent instance
and re-points the instance to the session of the current turn (``load_session`` for
existing conversations, ``start_new_session`` for new ones) before running it.
"""

import asyncio
from collections import deque
import contextlib
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.events import (
    NoticeEvent,
    RunStartedEvent,
    SteerInsertedEvent,
    StreamCompleteEvent,
)
from agentpool.delegation.base_team import BaseTeam, member_turns
from agentpool.delegation.team import Team
from agentpool.delegation.teamrun import TeamRun
from agentpool.log import get_logger
from agentpool.messaging.compaction import summarizing_context
from agentpool.sessions.environment import SessionEnvironment, use_session_environment
from agentpool.turns import TurnCancelled, TurnLimitReached
from agentpool.utils.streams.helpers import closing
from agentpool_server.opencode_v2_server.catalog import variant_category
from agentpool_server.opencode_v2_server.children import SubagentSessions
from agentpool_server.opencode_v2_server.prompt_input import payload_to_prompts
from agentpool_server.opencode_v2_server.run_converter import (
    RunEventConverter,
    structured_error,
    usage_to_tokens,
)
from agentpool_server.opencode_v2_server.session_environment import session_instructions
from agentpool_server.opencode_v2_server.tasks import TaskTracker
from agentpool_server.session_environments import SessionEnvironments
from opencode_v2_sdk.models import (
    ExperimentalJobUpdated,
    ExperimentalJobUpdatedData,
    JobShell,
    JobSubagent,
    SessionCompactionEnded,
    SessionCompactionEndedData,
    SessionCompactionFailed,
    SessionCompactionFailedData,
    SessionCompactionStarted,
    SessionCompactionStartedData,
    SessionExecutionFailed,
    SessionExecutionFailedData,
    SessionExecutionInterrupted,
    SessionExecutionInterruptedData,
    SessionExecutionStarted,
    SessionExecutionStartedData,
    SessionExecutionSucceeded,
    SessionExecutionSucceededData,
    SessionIdle,
    SessionIdleData,
    SessionInboxCancelled,
    SessionInboxCancelledData,
    SessionInboxCompaction,
    SessionInboxDelivered,
    SessionInboxDeliveredData,
    SessionInboxSynthetic,
    SessionInboxUser,
    SessionMessageUser,
    SessionStatusBusy,
    SessionStatusIdle,
    SessionStatusUpdated,
    SessionStatusUpdatedData,
    TuiToastShow,
    TuiToastShowData,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable

    from pydantic_ai import UserContent

    from agentpool.agents.events import RichAgentStreamEvent, StreamWithCommandsEvent
    from agentpool.agents.prompt_injection import SteerHandle
    from agentpool.messaging import MessageNode
    from agentpool.messaging.compaction import CompactionPipeline
    from agentpool.sessions import Session
    from agentpool.skills.manager import SkillsManager
    from agentpool.turns import TurnOutcome
    from agentpool_server.opencode_v2_server.catalog import Catalog
    from agentpool_server.opencode_v2_server.children import ChildOpener
    from agentpool_server.opencode_v2_server.interactions import SessionInputProvider
    from agentpool_server.opencode_v2_server.session import V2Session
    from opencode_v2_sdk.models import ModelRef


logger = get_logger(__name__)

SUMMARIZE_PROMPT = (
    "Provide a detailed prompt for continuing our conversation above. Focus on information "
    "that would be helpful for continuing the conversation, including what we did, what we're "
    "doing, which files we're working on, and what we're going to do next considering new "
    "session will not have access to our conversation."
)
"""Prompt used to summarize a conversation before manual compaction."""

type InterruptReason = Literal["user", "shutdown", "superseded", "inactivity"]


class ExecutionError(Exception):
    """A session turn could not be started."""


@dataclass
class AgentBinder:
    """Prepares nodes for a session's turns: its pool session, or the serialized instance."""

    catalog: Catalog

    @asynccontextmanager
    async def hold(
        self,
        node: MessageNode[Any, Any],
        session: V2Session,
        model: ModelRef | None,
        *,
        has_history: bool,
    ) -> AsyncGenerator[Session | None]:
        """Prepare the node for a turn of ``session``.

        Agents with ``capabilities.concurrent_sessions`` run each V2 session on its own pool
        :class:`Session` (history, settings, backend session) and runtime, so turns of
        different sessions run concurrently. A team runs on its pool session too: its
        members run in child sessions of it (``BaseTeam.member_session``). Other agents
        keep one native session per instance: their turns are serialized (their
        ``session_turn()`` lock, which team turns take too), and the instance is re-bound
        to the session of each turn (``load_session`` / ``start_new_session``).
        """
        match node:
            case BaseAgent() if node.capabilities.concurrent_sessions:
                yield await self._pool_session(node, session, model)
            case BaseTeam():
                yield await self.catalog.pool.sessions.open(
                    session.id, node.name, parent_id=session.info.parent_id, cwd=session.directory
                )
            case BaseAgent():
                async with node.session_turn():
                    await self._bind(node, session.id, has_history=has_history)
                    await self._apply_model(node, model)
                    yield None
            case _:
                yield None

    async def _pool_session(
        self, agent: BaseAgent[Any, Any], session: V2Session, model: ModelRef | None
    ) -> Session:
        """The pool session of ``session`` (restored with its backend session), its model set."""
        pool_session = await self.catalog.pool.sessions.open(
            session.id,
            agent.name,
            parent_id=session.info.parent_id,
            cwd=session.directory,
            agent_type=agent.AGENT_TYPE,
        )
        if model is not None:
            target = await self.catalog.resolve_model(agent, model)
            if target:
                override = target if target != agent.model_name else None
                if pool_session.overrides.model != override:
                    pool_session.overrides = pool_session.overrides.model_copy(
                        update={"model": override}
                    )
                    await agent._save_session_overrides(pool_session)  # Kept across a restart
            if model.variant and (category := await variant_category(agent)):
                with agent.use_session(pool_session):  # This session's, not the agent's
                    await agent.set_mode(model.variant, category_id=category)
        return pool_session

    async def _bind(
        self, agent: BaseAgent[Any, Any], session_id: str, *, has_history: bool
    ) -> None:
        if agent.session_id == session_id:
            return
        if has_history and await agent.load_session(session_id) is not None:
            agent.session_id = session_id
            return
        await agent.start_new_session()

    async def _apply_model(self, agent: BaseAgent[Any, Any], model: ModelRef | None) -> None:
        if model is None:
            return
        target = await self.catalog.resolve_model(agent, model)
        if target and agent.model_name != target:
            await agent.set_model(target)
        if model.variant and (category := await variant_category(agent)):
            await agent.set_mode(model.variant, category_id=category)


def _takes_session_instructions(node: MessageNode[Any, Any]) -> bool:
    return isinstance(node, BaseAgent) and node.capabilities.session_instructions


@dataclass
class SessionRunner:
    """Drains a session's inbox and runs its turns."""

    session: V2Session
    catalog: Catalog
    binder: AgentBinder
    skills: SkillsManager
    input_provider: SessionInputProvider
    on_turn_finished: Callable[[V2Session], Awaitable[None]] | None = None
    """Optional callback run after each turn (e.g. to persist session metadata)."""
    converter: RunEventConverter | None = None
    _drain_task: asyncio.Task[None] | None = None
    _run_task: asyncio.Task[None] | None = None
    _interrupt_reason: InterruptReason | None = None
    _resume: bool = True
    _streaming: bool = False
    _turns_ended: int = 0
    _pending_steers: dict[str, SteerHandle] = field(default_factory=dict)
    _steer_to_inbox: dict[str, str] = field(default_factory=dict)
    _cancelled_steers: set[str] = field(default_factory=set)
    """Inbox IDs of steers to cancel that the backend can't give back."""
    compaction_pipeline: CompactionPipeline | None = None
    """Pipeline for manual compaction (defaults to a summarizing pipeline)."""
    environment: dict[str, str] = field(default_factory=dict)
    """Environment variables of the session: its shell commands and its turns' tools."""
    pending_context: list[str] = field(default_factory=list)
    """Changes of the session's instructions (entries, activated skills) since the last turn.

    Added to the next prompt for agents that don't take session instructions (external
    agents, teams); the others get the current set with every run instead."""
    environments: SessionEnvironments = field(default_factory=SessionEnvironments)
    """Execution environments of the session's turns (in its directory), by agent."""
    open_child: ChildOpener | None = None
    """Opens the child sessions of subagent runs (without it, their activity is dropped)."""
    tasks: TaskTracker = field(init=False)
    """Subagent runs and background commands started by the agent (listed as jobs)."""
    children: SubagentSessions = field(init=False)
    """Child sessions of the subagent runs of the session's turns."""

    def __post_init__(self) -> None:
        self.children = SubagentSessions(
            root=self.session,
            catalog=self.catalog,
            open_child=self.open_child,
            on_finished=self.on_turn_finished,
        )
        self.tasks = TaskTracker(
            session_id=self.session.id,
            on_change=self._job_changed,
            child_session=self.children.session_for_call,
        )
        self._background: RunEventConverter | None = None
        """Converter of a turn the agent took on its own, while it runs."""
        self._background_done = asyncio.Event()
        self._background_done.set()
        self._in_turn = False
        """Whether an item of the inbox is being worked on."""
        self._background_events: deque[RichAgentStreamEvent[Any]] = deque()
        """Those still to handle: they wait while a turn of ours runs."""
        self._handling = asyncio.Lock()
        """Held while they are handled, one after the other."""

    def _job_changed(self, job: JobShell | JobSubagent) -> None:
        self.session.emit_sink(ExperimentalJobUpdated, ExperimentalJobUpdatedData(info=job))

    async def cancel_task(self, task_id: str) -> None:
        """Stop an agent task of the session (``job.cancel``).

        Tried on the session's agent first, then on the other pool agents (a subagent's
        task). Does nothing if no agent runs it or its agent can't stop single tasks.
        """
        from agentpool.agents.exceptions import UnsupportedOperationError

        node = self._current_node()
        agents = [node] if isinstance(node, BaseAgent) else []
        agents += [a for a in self.catalog.pool.all_agents.values() if a is not node]
        for agent in agents:
            try:
                await agent.stop_task(task_id)
            except KeyError:
                continue
            except UnsupportedOperationError as e:
                logger.info("Job not cancelled", task_id=task_id, reason=str(e))
            return

    async def on_background_event(self, event: RichAgentStreamEvent[Any]) -> None:
        """An event the session's agent produced between turns.

        Also those it emits as a turn of ours ends: they are handled after that.
        """
        self._background_events.append(event)
        await self._handle_background_events()

    async def _handle_background_events(self) -> None:
        async with self._handling:
            while self._background_events and not self._in_turn:
                await self._handle_background_event(self._background_events.popleft())

    async def _handle_background_event(self, event: RichAgentStreamEvent[Any]) -> None:
        """Show an event that belongs to no turn of ours.

        A turn the agent took on its own (Claude Code reacting to a finished background
        task) is framed by ``RunStartedEvent`` / ``StreamCompleteEvent`` and becomes an
        execution of the session, like an OpenCode wake. Other events update the session's
        tasks; notices are shown as toasts.
        """
        if await self.children.observe(event, self._background):
            self.tasks.observe(event)
            return
        self.tasks.observe(event)
        match event:
            case RunStartedEvent(agent_name=agent_name):
                await self._begin_background_turn(agent_name)
            case StreamCompleteEvent() if (converter := self._background) is not None:
                converter.handle(event)
                await self._end_background_turn(converter)
            case _ if (converter := self._background) is not None:
                converter.handle(event)
            case NoticeEvent(title=title, description=description, severity=severity):
                data = TuiToastShowData(
                    title=title if description else None,
                    message=description or title,
                    variant=severity,
                )
                self.session.emit_sink(TuiToastShow, data)
            case _:
                pass

    async def _begin_background_turn(self, agent_name: str | None) -> None:
        if self._background is not None:
            return
        node = self.catalog.get_node(agent_name) if agent_name else self._current_node()
        if node is None:
            return
        session = self.session
        model_ref = session.info.model or await self.catalog.current_model_ref(node)
        self._background_done.clear()
        session.emit(SessionExecutionStarted, SessionExecutionStartedData(session_id=session.id))
        self._status(busy=True)
        self._background = RunEventConverter(
            session_id=session.id,
            agent_id=node.name,
            model_ref=model_ref,
            emit=session.emit_sink,
        )

    async def _end_background_turn(self, converter: RunEventConverter) -> None:
        session = self.session
        await self.children.end_turn()
        converter.finish()
        if converter.errors:
            error = structured_error("; ".join(converter.errors))
            session.emit(
                SessionExecutionFailed,
                SessionExecutionFailedData(session_id=session.id, error=error),
            )
        else:
            session.emit(
                SessionExecutionSucceeded, SessionExecutionSucceededData(session_id=session.id)
            )
        self._background = None
        self.tasks.consume_finished()
        self._status(busy=False)
        self._background_done.set()

    @property
    def running(self) -> bool:
        """Whether a turn is currently executing."""
        return self._run_task is not None and not self._run_task.done()

    @property
    def active(self) -> bool:
        """Whether the session is busy: draining its inbox, or in a turn the agent took itself."""
        draining = self._drain_task is not None and not self._drain_task.done()
        return draining or self._background is not None

    def tool_message_id(self, call_id: str) -> str | None:
        """Assistant message ID of a tool call of the current turn."""
        if self.converter is None or (tool := self.converter.tools.get(call_id)) is None:
            return None
        return tool.message_id

    # --- scheduling ----------------------------------------------------------------------

    def schedule(self) -> None:
        """Start draining the inbox unless already draining.

        Also during a turn the agent took on its own: the drain waits for it to end
        (``_execute``), so prompts sent meanwhile are not stranded.
        """
        self._resume = True
        if self._drain_task is None or self._drain_task.done():
            self._drain_task = asyncio.create_task(
                self._drain(), name=f"v2-drain-{self.session.id}"
            )

    def _deliver_inbox(self, inbox_id: str) -> None:
        """Mark ``inbox_id`` delivered if it is still pending in the session inbox."""
        if inbox_id in self.session.projection.inbox:
            self.session.emit(
                SessionInboxDelivered,
                SessionInboxDeliveredData(session_id=self.session.id, inbox_id=inbox_id),
            )

    def _cancel_inbox(self, inbox_id: str) -> None:
        """Mark ``inbox_id`` cancelled if it is still pending in the session inbox."""
        if inbox_id in self.session.projection.inbox:
            self.session.emit(
                SessionInboxCancelled,
                SessionInboxCancelledData(session_id=self.session.id, inbox_id=inbox_id),
            )

    async def cancel_input(self, inbox_id: str) -> None:
        """Cancel a pending input.

        A steer the backend can't give back (Codex) stays in the inbox: it is delivered if
        the turn still takes it in, else cancelled when the turn ends.
        """
        await self.withdraw_steer(inbox_id)
        if inbox_id in self._pending_steers:
            self._cancelled_steers.add(inbox_id)
        else:
            self._cancel_inbox(inbox_id)

    def _on_steer_inserted(self, steer_id: str) -> None:
        """Emit ``SessionInboxDelivered`` once the backend actually inserted the steer."""
        inbox_id = self._steer_to_inbox.pop(steer_id, None)
        if inbox_id is None:
            return
        self._pending_steers.pop(inbox_id, None)
        self._deliver_inbox(inbox_id)

    def _reclaim_pending_steers(self) -> None:
        """Settle in-flight steers at turn end: deliver inserted ones, keep others in inbox."""
        pending = list(self._pending_steers.items())
        self._pending_steers.clear()
        self._steer_to_inbox.clear()
        cancelled, self._cancelled_steers = self._cancelled_steers, set()
        for inbox_id, handle in pending:
            if handle.outcome == "inserted":
                self._deliver_inbox(inbox_id)
            elif inbox_id in cancelled:
                self._cancel_inbox(inbox_id)

    async def withdraw_steer(self, inbox_id: str) -> bool:
        """Best-effort revoke an in-flight steer (cancelled or changed back to queued)."""
        handle = self._pending_steers.get(inbox_id)
        if handle is None:
            return False
        withdrawn = await handle.withdraw()
        if withdrawn:
            self._pending_steers.pop(inbox_id, None)
            self._steer_to_inbox.pop(handle.steer_id, None)
        return withdrawn

    @staticmethod
    def _steerable_text(item: object) -> str | None:
        match item:
            case SessionInboxUser(payload=payload) if not (
                payload.files or payload.skills or payload.agents
            ):
                return payload.text
            case SessionInboxSynthetic(payload=payload):
                return payload.text
            case _:  # Attachments, compactions, moves: a turn of their own
                return None

    async def steer(self, inbox_id: str) -> bool:
        """Steer an input into the running turn (see ``BaseAgent.steer``).

        Only text reaches a running turn (agents steer with text), and only once the
        prompt's turn is actually streaming (not during compaction or setup). The item
        stays in the inbox until the backend reports insertion (``SteerHandle`` /
        ``SteerInsertedEvent``); if the turn ends, fails, or is interrupted before a safe
        point, the item remains in the inbox for the drain.

        Returns:
            True if the input was accepted as an in-flight or inserted steer.
        """
        if inbox_id in self._pending_steers:
            return True
        item = self.session.projection.inbox.get(inbox_id)
        node = self._current_node()
        prompt_turn = self.running and self._streaming and self.converter is not None
        if (
            not prompt_turn
            or item is None
            or not isinstance(node, BaseAgent)
            or (text := self._steerable_text(item)) is None
        ):
            return False
        turns_ended = self._turns_ended
        handle = await node.steer(text, session_id=self.session.id, fallback_to_queue=False)
        if handle.outcome == "inserted":
            self._deliver_inbox(inbox_id)
            return True
        if handle.outcome in ("not_inserted", "withdrawn") or self._turns_ended != turns_ended:
            if handle.outcome is None:
                await handle.withdraw()
            return False
        if inbox_id not in self.session.projection.inbox:
            await handle.withdraw()
            return True
        self._pending_steers[inbox_id] = handle
        self._steer_to_inbox[handle.steer_id] = inbox_id
        return True

    async def interrupt(self, reason: InterruptReason = "user", *, resume: bool = False) -> bool:
        """Interrupt the running turn.

        Args:
            reason: Interrupt reason reported in ``session.execution.interrupted``
            resume: Whether to continue draining queued inputs afterwards

        Returns:
            True if a running turn was interrupted.
        """
        self._resume = resume
        if not self.running or self._run_task is None:
            return False
        self._interrupt_reason = reason
        node = self._current_node()
        # The agents of the turn, each in the session it runs it in (team members: theirs)
        for agent, session_id in member_turns(node, self.session.id) if node is not None else []:
            try:
                await agent.interrupt(session_id=session_id)
            except Exception:
                logger.exception("Agent interrupt failed", agent=agent.name)
        self._run_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.shield(self._run_task)
        return True

    async def wait(self) -> None:
        """Wait until the inbox is drained."""
        if self._drain_task is not None:
            await asyncio.shield(self._drain_task)

    async def shutdown(self) -> None:
        """Interrupt running work, stop draining, close the session's environments."""
        await self.interrupt("shutdown")
        if self._drain_task is not None and not self._drain_task.done():
            self._drain_task.cancel()
        await self.environments.close()

    def _current_node(self) -> MessageNode[Any, Any] | None:
        agent = self.session.info.agent or self.catalog.default_agent_name()
        return self.catalog.get_node(agent)

    # --- draining ------------------------------------------------------------------------

    def _next_item(
        self,
    ) -> SessionInboxUser | SessionInboxSynthetic | SessionInboxCompaction | None:
        for item in self.session.projection.inbox.values():
            if item.id in self._pending_steers:
                continue
            if isinstance(item, SessionInboxUser | SessionInboxSynthetic | SessionInboxCompaction):
                return item
        return None

    async def _drain(self) -> None:
        while self._resume and not self.session.deleted:
            item = self._next_item()
            if item is None:
                return
            work = self._work_on(item)
            self._run_task = asyncio.create_task(work, name=f"v2-turn-{self.session.id}")
            try:
                await self._run_task
            finally:
                self._run_task = None
                self._interrupt_reason = None
            await self._handle_background_events()
            if self.on_turn_finished is not None:
                try:
                    await self.on_turn_finished(self.session)
                except Exception:  # The turn itself is done: go on with the inbox
                    logger.exception("Saving the session failed", session_id=self.session.id)

    async def _work_on(
        self, item: SessionInboxUser | SessionInboxSynthetic | SessionInboxCompaction
    ) -> None:
        while not self._in_turn:
            # A turn the agent took on its own finishes first (the agent waits for it anyway)
            await self._background_done.wait()
            async with self._handling:
                self._in_turn = self._background_done.is_set()
        try:
            if isinstance(item, SessionInboxCompaction):
                await self._compact(item)
            else:
                await self._execute(item)
        finally:
            self._in_turn = False

    def _status(self, busy: bool) -> None:
        status = SessionStatusBusy() if busy else SessionStatusIdle()
        self.session.emit(
            SessionStatusUpdated,
            SessionStatusUpdatedData(session_id=self.session.id, status=status),
        )
        if not busy:
            self.session.emit(SessionIdle, SessionIdleData(session_id=self.session.id))

    async def _consume_stream(
        self, stream: AsyncIterator[StreamWithCommandsEvent[Any]]
    ) -> TurnOutcome | None:
        assert self.converter is not None
        outcome: TurnOutcome | None = None
        async for event in stream:
            if isinstance(event, SteerInsertedEvent):
                self._on_steer_inserted(event.steer_id)
            subagent = await self.children.observe(event, self.converter)
            self.tasks.observe(event)
            if not subagent:
                self.converter.handle(event)
            if isinstance(event, StreamCompleteEvent) and event.turn is not None:
                outcome = event.turn.outcome
        return outcome

    async def _execute(self, item: SessionInboxUser | SessionInboxSynthetic) -> None:
        session = self.session
        has_history = any(isinstance(m, SessionMessageUser) for m in session.projection.messages)
        session.emit(SessionExecutionStarted, SessionExecutionStartedData(session_id=session.id))
        self._status(busy=True)
        session.emit(
            SessionInboxDelivered,
            SessionInboxDeliveredData(session_id=session.id, inbox_id=item.id),
        )
        node = self._current_node()
        model = session.info.model
        outcome: TurnOutcome | None = None  # The agent turn's own (its final event's)
        try:
            if node is None:
                msg = f"Agent {session.info.agent!r} is not available"
                raise ExecutionError(msg)  # noqa: TRY301
            model_ref = model or await self.catalog.current_model_ref(node)
            self.converter = RunEventConverter(
                session_id=session.id,
                agent_id=node.name,
                model_ref=model_ref,
                emit=session.emit_sink,
            )
            prompts = await self._prompts(item, node)
            environment = await self._environment(node)
            async with self.binder.hold(
                node, session, model, has_history=has_history
            ) as pool_session:
                # Closed here when the turn is cancelled between two events (e.g. while a
                # child session opens): else the garbage collector closes it later, in
                # another task, where the agent run can't clean up (its context variables
                # and cancel scopes belong to this task)
                with use_session_environment(environment):  # The session's directory
                    turn = self._stream(node, prompts, session=pool_session, prompt_id=item.id)
                    self._streaming = True
                    async with closing(turn) as stream:
                        outcome = await self._consume_stream(stream)
            await self.children.end_turn(cancelled=isinstance(outcome, TurnCancelled))
            self.converter.finish()
            self._report_end(outcome)
        except asyncio.CancelledError:
            await self.children.end_turn(cancelled=True)
            if self.converter is not None:
                self.converter.interrupt()
            reason = self._interrupt_reason or "shutdown"
            session.emit(
                SessionExecutionInterrupted,
                SessionExecutionInterruptedData(session_id=session.id, reason=reason),
            )
            if self._interrupt_reason is None:
                raise
        except Exception as e:
            logger.exception("Session turn failed", session_id=session.id)
            await self.children.end_turn(error=str(e))
            if self.converter is not None:
                self.converter.fail(str(e))
            session.emit(
                SessionExecutionFailed,
                SessionExecutionFailedData(
                    session_id=session.id,
                    error=structured_error(str(e), error_type=type(e).__name__),
                ),
            )
        finally:
            self._streaming = False
            self._turns_ended += 1
            self._reclaim_pending_steers()
            self.converter = None
            self.tasks.consume_finished()
            self._status(busy=False)

    def _report_end(self, outcome: TurnOutcome | None) -> None:
        """Report how an execution ended: by its turn's outcome, else by its errors."""
        session = self.session
        assert self.converter is not None
        if isinstance(outcome, TurnCancelled):  # Stopped (not by us), its partial answer kept
            session.emit(
                SessionExecutionInterrupted,
                SessionExecutionInterruptedData(session_id=session.id, reason="user"),
            )
        elif isinstance(outcome, TurnLimitReached):
            session.emit(
                SessionExecutionFailed,
                SessionExecutionFailedData(
                    session_id=session.id, error=structured_error(outcome.message)
                ),
            )
        elif self.converter.errors:
            error = structured_error("; ".join(self.converter.errors))
            session.emit(
                SessionExecutionFailed,
                SessionExecutionFailedData(session_id=session.id, error=error),
            )
        else:
            session.emit(
                SessionExecutionSucceeded,
                SessionExecutionSucceededData(session_id=session.id),
            )

    async def _compact(self, item: SessionInboxCompaction) -> None:
        """Manual compaction: summarize the conversation, then compact the agent history."""
        session = self.session
        session.emit(
            SessionInboxDelivered,
            SessionInboxDeliveredData(session_id=session.id, inbox_id=item.id),
        )
        session.emit(
            SessionCompactionStarted,
            SessionCompactionStartedData(session_id=session.id, reason="manual", input_id=item.id),
        )
        self._status(busy=True)
        node = self._current_node()
        try:
            if not isinstance(node, BaseAgent):
                msg = "Compaction needs a single agent (teams keep no own history)"
                raise ExecutionError(msg)  # noqa: TRY301
            if not node.capabilities.native_compaction:  # Before the summary turn
                msg = f"{node.name} cannot compact on demand: its backend compacts on its own"
                raise ExecutionError(msg)  # noqa: TRY301
            has_history = any(
                isinstance(m, SessionMessageUser) for m in session.projection.messages
            )
            summary = ""
            tokens = None
            cost = 0.0
            async with self.binder.hold(
                node, session, session.info.model, has_history=has_history
            ) as pool_session:
                async for event in node.run_stream(
                    SUMMARIZE_PROMPT, session=pool_session, session_id=session.id
                ):
                    if isinstance(event, StreamCompleteEvent):
                        summary = str(event.message.content)
                        tokens = usage_to_tokens(event.message.usage)
                        if event.message.cost_info:
                            cost = float(event.message.cost_info.total_cost)
                pipeline = self.compaction_pipeline or summarizing_context()
                await node.compact(pipeline, session=pool_session)
            session.emit(
                SessionCompactionEnded,
                SessionCompactionEndedData(
                    session_id=session.id,
                    reason="manual",
                    model=session.info.model,
                    text=summary,
                    cost=cost,
                    tokens=tokens,
                ),
            )
        except asyncio.CancelledError:
            session.emit(
                SessionCompactionFailed,
                SessionCompactionFailedData(
                    session_id=session.id,
                    reason="manual",
                    error=structured_error("Compaction interrupted"),
                    input_id=item.id,
                ),
            )
            if self._interrupt_reason is None:
                raise
        except Exception as e:
            logger.exception("Compaction failed", session_id=session.id)
            session.emit(
                SessionCompactionFailed,
                SessionCompactionFailedData(
                    session_id=session.id,
                    reason="manual",
                    error=structured_error(str(e), error_type=type(e).__name__),
                    input_id=item.id,
                ),
            )
        finally:
            self._status(busy=False)

    async def _prompts(
        self, item: SessionInboxUser | SessionInboxSynthetic, node: MessageNode[Any, Any]
    ) -> list[UserContent]:
        prompts: list[UserContent] = []
        match item:
            case SessionInboxUser(payload=payload):
                prompts.extend(await payload_to_prompts(payload, skills=self.skills))
            case SessionInboxSynthetic(payload=payload):
                prompts.append(payload.text)
        if not _takes_session_instructions(node):  # The others get them as instructions
            prompts.extend(self.pending_context)
        self.pending_context.clear()
        return prompts

    async def _environment(self, node: MessageNode[Any, Any]) -> SessionEnvironment | None:
        """The session environment of a turn of ``node``: its directory, its instructions.

        For a team, None: its members keep their own environments.
        """
        if not isinstance(node, BaseAgent):
            return None
        env = await self.environments.get(node, self.session.directory, self.environment)
        instructions = session_instructions(self.session.projection)
        return SessionEnvironment(env=env, instructions=instructions)

    def _stream(
        self,
        node: MessageNode[Any, Any],
        prompts: list[UserContent],
        *,
        session: Session | None = None,
        prompt_id: str | None = None,
    ) -> AsyncIterator[StreamWithCommandsEvent[Any]]:
        """The turn's events; ``prompt_id`` (the prompt message's) becomes its user message ID."""
        match node:
            case BaseAgent():
                first = prompts[0] if prompts else None
                if isinstance(first, str) and first.startswith("/"):
                    return node.run_stream_with_commands(
                        *prompts,
                        session=session,
                        session_id=self.session.id,
                        user_message_id=prompt_id,
                        input_provider=self.input_provider,
                    )
                return node.run_stream(
                    *prompts,
                    session=session,
                    session_id=self.session.id,
                    user_message_id=prompt_id,
                    input_provider=self.input_provider,
                )
            case Team() | TeamRun():
                return node.run_stream(*prompts, session=session)
            case _:
                msg = f"Node {node.name!r} cannot run session turns"
                raise ExecutionError(msg)
