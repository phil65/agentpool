"""The user messages of a running Claude Code turn: its prompt and the ones steered into it.

The prompt and every steered message are sent with a ``uuid``, and the CLI names the
messages each result answers in ``user_message_uuids``. A run ends at the result that
answers the last of them: background work can keep the CLI busy past that point (a
background subagent, and the cycle the CLI starts on its own once it finishes, whose
result names none of the run's messages). That is a turn of its own, for which the idle
watcher starts a run: it ends at its result, unless a message steered into it is still open.
A CLI that does not name messages in results ends the run at ``idle`` as before.

A steered message goes in at the next step boundary (``priority`` next: after the running
tool call, folded into the same cycle) or at once (``now``: it ends the generation in
progress, whose cycle reports a result of its own). The CLI reports each message's progress
as ``command_lifecycle`` frames. A result names only the messages its cycle took in last: a
cycle a steer was folded into names the steer, not the prompt. So a result that names one of
the run's messages answers every message the CLI had taken in by then.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from clawd_code_sdk.models import ResultErrorMessage, ResultSuccessMessage

from agentpool.agents.events import SteerInsertedEvent
from agentpool.agents.prompt_injection import SteerHandle


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from clawd_code_sdk import ClaudeSDKClient, Message
    from clawd_code_sdk.models import CommandLifecycleMessage
    from clawd_code_sdk.models.messages import MessagePriority, ResultMessage

    from agentpool.agents.events.reconstructor import MessageReconstructor


@dataclass
class RunSteering:
    """The messages of one run that wait for an answer, and where steered ones join history."""

    client: ClaudeSDKClient
    """The client of the run (a fork client for runs that keep no history)."""

    reconstructor: MessageReconstructor
    """The run's history, which a steered message joins once the CLI takes it in."""

    unanswered: set[str] = field(default_factory=set)
    """Uuids of the run's messages (prompt and steered) that no result answered yet."""

    taken_in: set[str] = field(default_factory=set)
    """Uuids of the run's messages the CLI took in (the prompt, and steers once started)."""

    pending: dict[str, str] = field(default_factory=dict)
    """Text of the steered messages sent but not taken in yet, by uuid."""

    handles: dict[str, SteerHandle] = field(default_factory=dict)
    """Handles of the steered messages awaiting lifecycle resolution, by uuid."""

    by_itself: bool = False
    """The CLI started the turn itself: it answers no message, only those steered into it."""

    closed: bool = False
    """Whether the run got its last answer: later messages are not part of it."""

    async def send(self, message: str, *, priority: MessagePriority) -> SteerHandle:
        """Send ``message`` into the running query and return its tracking handle."""
        message_uuid = await self.client.steer(message, priority=priority)

        async def _withdraw() -> bool:
            if message_uuid not in self.pending:
                return False
            try:
                await self.client.cancel_async_message(message_uuid)
            except Exception:  # noqa: BLE001
                return False
            if message_uuid in self.taken_in:
                return False
            self.pending.pop(message_uuid, None)
            self.unanswered.discard(message_uuid)
            self.handles.pop(message_uuid, None)
            return True

        handle = SteerHandle(steer_id=message_uuid, withdraw=_withdraw)
        self.pending[message_uuid] = message
        self.handles[message_uuid] = handle
        self.unanswered.add(message_uuid)
        return handle

    def on_lifecycle(self, frame: CommandLifecycleMessage) -> SteerInsertedEvent | None:
        """Follow a steered message through the CLI's queue."""
        match frame.state:
            case "started":
                self.taken_in.add(frame.command_uuid)
                if (text := self.pending.pop(frame.command_uuid, None)) is not None:
                    self.reconstructor.add_user_prompt(text)
                    if (handle := self.handles.pop(frame.command_uuid, None)) is not None:
                        handle.mark_inserted()
                    return SteerInsertedEvent(steer_id=frame.command_uuid, text=text)
            case "cancelled" | "discarded" | "refused":
                # No result will answer it
                self.pending.pop(frame.command_uuid, None)
                self.unanswered.discard(frame.command_uuid)
                if (handle := self.handles.pop(frame.command_uuid, None)) is not None:
                    handle.mark_not_inserted()
            case "queued" | "completed":
                pass
        return None

    def answers_run(self, result: ResultMessage) -> bool:
        """Whether ``result`` answers the last unanswered message of the run."""
        named = set(result.user_message_uuids or [])
        if not named & (self.unanswered | self.taken_in):  # Not about the run's messages
            self.closed = self.by_itself and not self.unanswered
            return self.closed
        # Fallback for CLIs without command_lifecycle frames: a result naming a pending
        # steer confirms it was taken in.
        for message_uuid in named:
            if (text := self.pending.pop(message_uuid, None)) is not None:
                self.taken_in.add(message_uuid)
                self.reconstructor.add_user_prompt(text)
                if (handle := self.handles.pop(message_uuid, None)) is not None:
                    handle.mark_inserted()
        self.unanswered -= named | self.taken_in
        self.closed = not self.unanswered
        return self.closed

    def finish(self) -> None:
        """Resolve any steers still pending when the run ends without taking them in."""
        self.closed = True
        for handle in self.handles.values():
            handle.mark_not_inserted()
        self.handles.clear()
        self.pending.clear()


async def run_messages(
    client: ClaudeSDKClient, steering: RunSteering, *, first: Message | None = None
) -> AsyncIterator[Message]:
    """The CLI's messages of a run: up to the result that answers it, else up to ``idle``.

    ``first`` is the message that began it, if that was read already.
    """
    if first is not None:
        yield first
    async for message in client.receive_response():
        yield message
        match message:
            case ResultSuccessMessage() | ResultErrorMessage() if steering.answers_run(message):
                return
            case _:
                pass
