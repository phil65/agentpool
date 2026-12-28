"""Reads what Claude Code sends between runs.

When a background task finishes while no turn is running, the CLI reports it on its own
(``task_updated`` / ``task_notification``) and then starts a turn by itself to react to
it, ending with a result and ``session_state_changed: idle``. Left unread, those messages
would be taken as the start of the next run's response, shifting every following turn.

The watcher reads them while the agent is idle and emits what belongs to no turn (tasks and
subagents in the background) as background events (``BaseAgent.background_event``). When the
CLI starts a turn of its own, the watcher stops reading and the agent runs it as a turn of
the session (see ``backend_turns``), which reads the rest like any other run.

If a run of ours is waiting for the CLI by then, the two can't take turns: the watcher reads
the CLI's turn itself and only shows it, framed like a run (a ``RunStartedEvent``, its events,
and a ``StreamCompleteEvent`` with the reconstructed message). The waiting run goes on once it
has ended, and answers for it if it asks for something. It does the same with a compaction the
agent started (see ``idle_compaction``).
"""

import asyncio
import contextlib
from contextvars import copy_context
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
import uuid

from clawd_code_sdk.models import (
    AssistantMessage,
    ResultErrorMessage,
    ResultSuccessMessage,
    SessionStateChangedMessage,
    StreamEvent,
    TaskNotificationSystemMessage,
    UserMessage,
)

from agentpool.agents.events import CompactionEvent, RunStartedEvent, StreamCompleteEvent
from agentpool.agents.events.reconstructor import MessageReconstructor
from agentpool.log import get_logger
from agentpool.messaging import ChatMessage


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from clawd_code_sdk import ClaudeSDKClient, Message

    from agentpool.agents.claude_code_agent.claude_code_agent import ClaudeCodeAgent
    from agentpool.agents.events import RichAgentStreamEvent


logger = get_logger(__name__)

TURN_EXPECTED_SECONDS = 10.0
"""After a task notification arrives while idle, how long a starting turn is awaited."""
TURN_TIMEOUT_SECONDS = 600.0
"""Longest a run waits for a turn the CLI started on its own."""


@dataclass(eq=False)
class OwnTurn:
    """A turn the CLI started itself, for a run to follow."""

    client: ClaudeSDKClient
    first: Message
    """The message that began it (read already)."""
    task: asyncio.Task[None] | None = None
    """Runs it as a turn of the session."""
    followed: bool = False
    """Whether its run reads the CLI's messages now (nobody does before)."""


def _of_a_turn(message: Message) -> bool:
    """Whether the CLI's own conversation goes on with ``message`` (not a subagent's)."""
    match message:
        case AssistantMessage() | UserMessage() | StreamEvent():
            return message.parent_tool_use_id is None
        case _:
            return False


async def _with_first(
    first: Message | None, messages: AsyncIterator[Message]
) -> AsyncIterator[Message]:
    if first is not None:
        yield first
    async for message in messages:
        yield message


class IdleWatcher:
    """Consumes the CLI's messages while the agent runs no turn."""

    def __init__(self, agent: ClaudeCodeAgent[Any, Any]) -> None:
        self._agent = agent
        self._task: asyncio.Task[None] | None = None
        self._idle = asyncio.Event()
        self._idle.set()
        self._expect_turn: asyncio.TimerHandle | None = None
        self._turn: MessageReconstructor | None = None
        """The CLI's own turn that is only shown."""
        self._own_turn: OwnTurn | None = None
        """The last one of the CLI's own turns that was given to a run."""
        self._context = copy_context()
        """Of the session (see ``cli_process``): the reading tasks act for it."""
        self._cut_off = False
        """Whether the CLI is still in the turn of a run that ended before it."""
        self._begun: Message | None = None
        """The message of a turn that ended the reading."""

    def start(self, client: ClaudeSDKClient, *, cut_off: bool = False) -> None:
        """Start reading (after a run, or once connected).

        A run ends at the result that answers it, so the CLI may not have reported
        ``idle`` yet: its tail (and any background work) is still to be read, and a
        run started meanwhile waits for it. ``cut_off``: the run ended before that result
        (it was cancelled), and what the CLI says up to it is dropped.
        """
        self._context = copy_context()
        if client.session_state != "idle":
            self._set_busy()
        if self._task is None or self._task.done():
            self._cut_off = cut_off and client.session_state != "idle"
            self._read(client)

    def _read(self, client: ClaudeSDKClient, shown: Message | None = None) -> None:
        self._task = asyncio.create_task(
            self._run(client, shown), name="claude-code-idle-watch", context=self._context
        )

    def hand_over(self, turn: OwnTurn) -> bool:
        """Let the run that follows ``turn`` read on (False: too late, it was taken back)."""
        if self._own_turn is not turn:
            return False
        turn.followed = True
        self._set_idle()  # Like in any run: nothing for the watcher to wait for
        return True

    def take_back(self, turn: OwnTurn) -> None:
        """Only show ``turn``, if no run follows it yet."""
        if self._own_turn is turn and not turn.followed:
            self._own_turn = None
            self._read(turn.client, turn.first)

    async def cancel_own_turn(self, *, drop: bool = False) -> None:
        """Cancel the run that follows a turn the CLI started itself, if there is one.

        One that waits for its run stays (``stop`` shows it), unless it is to be dropped.
        """
        turn = self._own_turn
        if turn is None or turn.task is None or turn.task is asyncio.current_task():
            return
        if not turn.followed:
            if not drop:
                return
            self._own_turn = None  # Nobody takes it back
            self._set_idle()
        turn.task.cancel()
        await asyncio.wait([turn.task])

    async def stop(self) -> None:
        """Stop reading, after a turn the CLI started on its own has finished."""
        if (turn := self._own_turn) is not None and not turn.followed:
            self.take_back(turn)  # Its run would wait for the caller's, and that for the CLI
            if turn.task is not None:
                turn.task.cancel()
        task, self._task = self._task, None
        if task is None:
            return
        try:
            async with asyncio.timeout(TURN_TIMEOUT_SECONDS):
                await self._idle.wait()
        except TimeoutError:
            logger.warning("Claude Code's own turn did not finish, starting the run anyway")
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _run(self, client: ClaudeSDKClient, shown: Message | None) -> None:
        """Read up to a turn for a run. ``shown`` began one that is only shown."""
        handed_over = False
        try:
            while True:
                await self._read_messages(client, shown)
                # No ``await`` from here on: nobody stops the watcher in between
                shown, self._begun = self._begun, None
                if shown is None:
                    return
                if self._task is not None:
                    self._own_turn = turn = OwnTurn(client, shown)
                    turn.task = self._agent._start_own_turn(turn)
                    handed_over = True
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Reading Claude Code's messages between runs failed")
        finally:
            if not handed_over:
                self._set_idle()

    async def _read_messages(self, client: ClaudeSDKClient, shown: Message | None) -> None:
        from agentpool.agents.claude_code_agent.stream_adapter import ClaudeCodeStreamedResponse

        agent = self._agent
        adapter = ClaudeCodeStreamedResponse(
            provider_name="claude_code",
            stream=self._messages(client, shown),
            agent_name=agent.name,
            session_id=agent._acting_session_id or "",
            on_rate_limit=agent.record_rate_limit,
            on_commands_changed=agent._register_cli_commands,
            on_request=agent._note_request,
        )
        async for event in adapter:
            await self._handle(event)

    async def _messages(
        self, client: ClaudeSDKClient, shown: Message | None
    ) -> AsyncIterator[Message]:
        """The client's messages, up to one that begins a turn for a run (``_begun``)."""
        async for message in _with_first(shown, client.receive_messages()):
            if self._cut_off:
                if client.session_state == "idle" or isinstance(
                    message, ResultSuccessMessage | ResultErrorMessage
                ):
                    self._cut_off = False
                elif _of_a_turn(message):
                    continue
            if client.session_state != "idle":
                self._set_busy()
                if self._turn is None and _of_a_turn(message):
                    if message is not shown and self._is_for_a_run():
                        self._begun = message
                        return
                    await self._begin_turn()
            elif isinstance(message, TaskNotificationSystemMessage):
                # The CLI reacts with a turn of its own; it reports "running" right after.
                self._set_busy()
                loop = asyncio.get_running_loop()
                self._expect_turn = loop.call_later(TURN_EXPECTED_SECONDS, self._set_idle)
            yield message
            # Resumed once the adapter has handled the message
            if isinstance(message, SessionStateChangedMessage) and message.state == "idle":
                await self._end_turn()
                self._set_idle()
                self._agent._on_cli_idle()

    def _is_for_a_run(self) -> bool:
        """Whether a run can follow the turn that begins (else it is only shown)."""
        stopping = self._task is None  # A run waits for the CLI
        compaction = self._agent._idle_compaction
        return not (stopping or (compaction and compaction.compacting))

    @property
    def busy(self) -> bool:
        """Whether the CLI is in a turn of its own (or a run's tail is still to be read)."""
        return not self._idle.is_set()

    def expect_turn(self) -> None:
        """A turn the agent starts outside a run (idle compaction) is about to begin."""
        self._set_busy()

    def _set_busy(self) -> None:
        self._cancel_expect_turn()
        self._idle.clear()

    def _set_idle(self) -> None:
        self._cancel_expect_turn()
        self._idle.set()

    def _cancel_expect_turn(self) -> None:
        if self._expect_turn is not None:
            self._expect_turn.cancel()
            self._expect_turn = None

    async def _begin_turn(self) -> None:
        if self._turn is not None:
            return
        agent = self._agent
        self._turn = MessageReconstructor(model_name=agent.model_name, provider_name="claude_code")
        started = RunStartedEvent(
            session_id=agent._acting_session_id or "",
            run_id=str(uuid.uuid4()),
            agent_name=agent.name,
        )
        await agent.emit_beside_turns(started)

    async def _handle(self, event: RichAgentStreamEvent[Any]) -> None:
        compaction = self._agent._idle_compaction
        if isinstance(event, CompactionEvent) and compaction and compaction.compacting:
            event = replace(event, trigger="auto")  # The CLI reports its /compact as manual
        if self._turn is not None:
            self._turn.observe(event)
        await self._agent.emit_beside_turns(event)

    async def _end_turn(self) -> None:
        turn, self._turn = self._turn, None
        if turn is None:
            return
        turn.flush()
        agent = self._agent
        message = ChatMessage[str](
            content=turn.text_content,
            role="assistant",
            name=agent.name,
            session_id=agent._acting_session_id,
            model_name=agent.model_name,
            messages=turn.model_messages,
            finish_reason="stop",
        )
        await agent.emit_beside_turns(StreamCompleteEvent[str](message=message))
