"""Per-session prompt delivery (steer / queue) coordinator for ACP v2.

Implements the ACP v2 prompt delivery rules (RFD #1261):
- ``steer`` inserts at the next safe point in the running turn (no ``idle`` in between);
  multiple steers waiting at the same safe point enter together in arrival order.
- ``queue`` holds until the running turn ends, emits ``idle``, then starts its own turn.
- If the turn ends before a steer reaches a safe point (for any reason, including
  ``session/cancel``), all waiting steers go into the next turn together after ``idle``,
  followed by queued messages each in their own turn.
- ``$/cancel_request`` withdraws a pending prompt before insertion (``-32800``, nothing
  inserted); after insertion begins, the prompt succeeds with its ``messageId``.
- Closing a session drops its pending prompts without inserting them. A connection that
  goes away leaves them queued: they belong to the session, which outlives it; a retry
  with the same ``idempotencyKey`` on the next connection waits for the same insertion.
- While ``requires_action``, steers are held until work resumes, then dispatched.
"""

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from aclientp.schema import v2

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Sequence

    from pydantic_ai import UserContent

    from agentpool.agents.prompt_injection import SteerHandle
    from agentpool.common_types import PathReference
    from agentpool_server.acp_server.session import ACPSession


logger = get_logger(__name__)

type SendUpdate = Callable[[v2.SessionUpdate], Awaitable[None]]


@dataclass(eq=False)  # Prompts compare (and hash) by identity
class PendingPrompt:
    """One accepted-but-not-yet-inserted ``session/prompt`` awaiting its delivery point."""

    message_id: str
    raw_blocks: Sequence[v2.ContentBlock]
    contents: list[UserContent | PathReference]
    delivery: v2.PromptDelivery
    record_claim: Callable[[str], Awaitable[None]]
    idempotency_key: str | None = None
    inserted: asyncio.Event = field(default_factory=asyncio.Event)
    steer_handle: SteerHandle | None = None
    committing: bool = False
    """True once insertion began: past the point of withdrawal."""
    cancelled: bool = False
    """Withdrawn via ``$/cancel_request`` before insertion."""
    withdraw_requested: bool = False
    """Client requested withdrawal while backend could not revoke (e.g. Codex ``turn/steer``)."""
    dropped: bool = False
    """Dropped because the session closed or backend did not insert a revoked steer."""

    @property
    def gone(self) -> bool:
        """Withdrawn or dropped: it won't be inserted."""
        return self.cancelled or self.dropped


class SessionDeliveryQueue:
    """Coordinates active turns, mid-turn steers, and queued prompts for one ACP session."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.turn_running = False
        """True while a foreground turn loop owns this session (from accept until idle)."""
        self.agent_streaming = False
        """True while ``session.run_turn`` is inside the agent's live stream."""
        self.waiting_steers: list[PendingPrompt] = []
        """Steers waiting to be dispatched mid-turn or to start the next turn together."""
        self.waiting_queue: deque[PendingPrompt] = deque()
        """Queued prompts waiting to start their own turn one by one after ``idle``."""
        self.in_flight_steers: dict[str, PendingPrompt] = {}
        """Steers handed to the backend's ``steer()``, keyed by ``SteerHandle.steer_id``."""
        self._keyed: dict[str, PendingPrompt] = {}
        """Pending prompts with an ``idempotencyKey``, until inserted or dropped."""
        self._inserting: set[asyncio.Task[None]] = set()
        self.turns_ended = 0
        """Turns ended so far: a steer handed over meanwhile missed the one it was for."""

    @property
    def empty(self) -> bool:
        """Whether no turn is running and nothing is pending."""
        return (
            not self.turn_running
            and not self.waiting_steers
            and not self.waiting_queue
            and not self.in_flight_steers
        )

    def _steerable_text(self, session: ACPSession, pending: PendingPrompt) -> str | None:
        """Return text if ``pending`` can be sent to ``agent.steer()`` mid-turn, else None.

        Multimodal prompts, local slash commands, and backends without ``native_steer``
        wait in ``waiting_steers`` and start the next turn together after ``idle``.
        """
        from agentpool_server.acp_server.session import split_commands

        if not session.agent.capabilities.native_steer:
            return None
        if not pending.contents or not all(isinstance(c, str) for c in pending.contents):
            return None
        commands, _ = split_commands(
            pending.contents, lambda name: session._command_store_for(name) is not None
        )
        if commands:
            return None
        return "\n\n".join(c for c in pending.contents if isinstance(c, str))

    async def enqueue_busy(
        self,
        session: ACPSession,
        pending: PendingPrompt,
        *,
        requires_action: bool,
        send_update: SendUpdate,
    ) -> None:
        """Add ``pending`` to a busy session according to its ``delivery`` mode."""
        if pending.idempotency_key is not None:
            self._keyed[pending.idempotency_key] = pending
        if pending.delivery == "queue":
            self.waiting_queue.append(pending)
            return
        try:
            # delivery == "steer": dispatch now if streaming, not awaiting user, and steerable
            if (
                self.agent_streaming
                and not requires_action
                and (text := self._steerable_text(session, pending)) is not None
                and await self._try_dispatch_steer(session, pending, text, send_update)
            ):
                return
        except BaseException:
            # Cancelled (or failed) while handing it to the backend: it is nowhere, so a
            # retry with its key must not wait for it
            if pending not in self.in_flight_steers.values() and not pending.inserted.is_set():
                self._forget_key(pending)
            raise
        self.waiting_steers.append(pending)

    async def _try_dispatch_steer(
        self,
        session: ACPSession,
        pending: PendingPrompt,
        text: str,
        send_update: SendUpdate,
    ) -> bool:
        """Hand a steer to the backend; returns True if accepted as in-flight.

        False: it waits for the next turn (the caller keeps it in ``waiting_steers``).
        """
        turns_ended = self.turns_ended
        handle = await session.agent.steer(
            text, session_id=self.session_id, fallback_to_queue=False
        )
        if handle.outcome == "inserted":
            # Backend already inserted it during the steer() await
            await self.commit_insert(pending, send_update)
            return True
        if pending.gone:  # Withdrawn while awaiting agent.steer()
            await handle.withdraw()
            return True
        if handle.outcome == "not_inserted" or self.turns_ended != turns_ended:
            # The backend didn't take it, or took it past ``reclaim_uninserted_steers``
            # (the turn ended: nothing reports its insertion any more). Like a steer that
            # missed its safe point it goes into the next turn, unless the client withdrew
            # it meanwhile
            if handle.outcome is None:
                await handle.withdraw()
            if pending.withdraw_requested:
                self.drop([pending])
                return True
            return False
        pending.steer_handle = handle
        self.in_flight_steers[handle.steer_id] = pending
        if pending.withdraw_requested:  # While the backend took it
            await self._revoke(pending)
        return True

    async def dispatch_waiting_steers(
        self,
        session: ACPSession,
        send_update: SendUpdate,
        *,
        requires_action: bool = False,
    ) -> None:
        """Forward eligible ``waiting_steers`` to the backend once streaming/work resumes."""
        if not self.agent_streaming or requires_action or not self.waiting_steers:
            return
        snapshot = list(self.waiting_steers)
        for pending in snapshot:
            if pending not in self.waiting_steers:
                continue
            if pending.cancelled or pending.dropped:
                self.waiting_steers.remove(pending)
                continue
            if (text := self._steerable_text(session, pending)) is None:
                continue
            # Remove before awaiting so order is preserved if dispatch succeeds
            self.waiting_steers.remove(pending)
            if not await self._try_dispatch_steer(session, pending, text, send_update):
                # Turn ended or backend rejected: put back in waiting_steers
                if not pending.cancelled and not pending.dropped:
                    self.waiting_steers.insert(0, pending)
                return

    async def commit_insert(self, pending: PendingPrompt, send_update: SendUpdate) -> bool:
        """Commit insertion of ``pending``: emit ``user_message``, record claim, wake waiter.

        Finished also if the caller is cancelled meanwhile: the message is in.

        Returns False if ``pending`` was already cancelled or dropped before commit.
        """
        if pending.cancelled or pending.dropped:
            return False
        pending.committing = True

        async def insert() -> None:
            message = v2.UserMessage(message_id=pending.message_id, content=pending.raw_blocks)
            try:
                await send_update(message)
                await pending.record_claim(pending.message_id)
            finally:
                pending.inserted.set()
                self._forget_key(pending)

        task = asyncio.create_task(insert())
        self._inserting.add(task)
        task.add_done_callback(self._inserting.discard)
        await asyncio.shield(task)
        return True

    def _forget_key(self, pending: PendingPrompt) -> None:
        key = pending.idempotency_key
        if key is not None and self._keyed.get(key) is pending:
            del self._keyed[key]

    def pending_with_key(self, key: str | None) -> PendingPrompt | None:
        """The prompt with ``idempotencyKey`` ``key`` still waiting for insertion, if any.

        Its ``session/prompt`` came on a connection that went away before the answer; a
        retry waits for it instead of inserting the message again.
        """
        if key is None or (pending := self._keyed.get(key)) is None:
            return None
        if pending.cancelled or pending.dropped or pending.inserted.is_set():
            self._forget_key(pending)
            return None
        return pending

    async def on_steer_inserted(self, steer_id: str, send_update: SendUpdate) -> None:
        """Handle an inline ``SteerInsertedEvent`` from the running turn stream."""
        pending = self.in_flight_steers.pop(steer_id, None)
        if pending is None:
            return
        # Even if withdraw_requested was set (backend couldn't revoke, e.g. Codex), the
        # backend DID insert the message into the conversation, so report it truthfully.
        await self.commit_insert(pending, send_update)

    def reclaim_uninserted_steers(self) -> None:
        """Move in-flight steers that missed a safe point back ahead of ``waiting_steers``.

        Called when a turn finishes, before emitting ``idle``. Any steer whose client
        requested withdrawal (on a backend that couldn't revoke mid-turn) is dropped
        instead of carried over to the next turn.
        """
        self.agent_streaming = False
        self.turns_ended += 1
        if not self.in_flight_steers:
            return
        carry: list[PendingPrompt] = []
        for pending in self.in_flight_steers.values():
            pending.steer_handle = None
            if pending.cancelled or pending.dropped:
                continue
            if pending.withdraw_requested:
                pending.dropped = True
                pending.inserted.set()
                continue
            carry.append(pending)
        self.in_flight_steers.clear()
        if carry:
            self.waiting_steers = [*carry, *self.waiting_steers]

    def pop_next_turn_batch(self) -> list[PendingPrompt]:
        """Synchronously select and lock the next turn's prompt(s), or finish the loop.

        All live ``waiting_steers`` go together as one turn; otherwise the oldest live
        ``waiting_queue`` prompt starts its own turn. Marks every selected item
        ``committing = True`` before returning so a concurrent ``$/cancel_request``
        cannot withdraw a prompt mid-commit.
        """
        # Drop any already-cancelled/dropped entries first
        live_steers = [p for p in self.waiting_steers if not p.cancelled and not p.dropped]
        self.waiting_steers.clear()
        if live_steers:
            for p in live_steers:
                p.committing = True
            return live_steers
        while self.waiting_queue:
            queued = self.waiting_queue.popleft()
            if not queued.cancelled and not queued.dropped:
                queued.committing = True
                return [queued]
        self.turn_running = False
        return []

    async def wait_or_withdraw(
        self, pending: PendingPrompt, *, keep_on_cancel: Callable[[], bool] = lambda: False
    ) -> str:
        """Wait for ``pending`` to be inserted; handle ``$/cancel_request`` and drops.

        Args:
            pending: The prompt whose ``session/prompt`` waits
            keep_on_cancel: True if a cancellation means the request's connection went
                away: the prompt stays queued (it belongs to the session), else it is
                withdrawn (``$/cancel_request``)

        Returns:
            ``pending.message_id`` once inserted.

        Raises:
            asyncio.CancelledError: Withdrawn before insertion, dropped on close, or the
                connection went away.
        """
        try:
            await pending.inserted.wait()
        except asyncio.CancelledError:
            if keep_on_cancel():
                raise
            if pending.committing or (pending.inserted.is_set() and not pending.gone):
                # Lost the race: insertion already committed (or is committing now)
                await asyncio.shield(pending.inserted.wait())
                if not pending.gone:
                    if (task := asyncio.current_task()) is not None:
                        task.uncancel()
                    return pending.message_id
                raise
            if pending.gone or self._withdraw_waiting(pending) or await self._revoke(pending):
                raise
            # Backend could not revoke (e.g. Codex turn/steer already accepted): wait to
            # learn whether it inserts during the turn or misses and gets dropped at turn end
            pending.withdraw_requested = True
            await asyncio.shield(pending.inserted.wait())
            if pending.gone:
                raise
            if (task := asyncio.current_task()) is not None:
                task.uncancel()
            return pending.message_id
        if pending.gone:  # Another attempt of it (same key) withdrew it, or it was dropped
            raise asyncio.CancelledError
        return pending.message_id

    async def withdraw(self, prompts: Collection[PendingPrompt]) -> None:
        """Withdraw those not inserted yet (their connection left the session).

        Their ``session/prompt`` ends like one withdrawn by ``$/cancel_request``. All are
        marked before anything awaits, so none starts a turn from here on. One the backend
        took and can't give back is dropped if the turn ends without it.
        """
        handed_over: list[PendingPrompt] = []
        for pending in prompts:
            if pending.committing or pending.gone or pending.inserted.is_set():
                continue
            if not self._withdraw_waiting(pending):
                pending.withdraw_requested = True
                handed_over.append(pending)
        for pending in handed_over:
            try:
                await self._revoke(pending)
            except Exception:
                logger.exception("Failed to withdraw an in-flight steer")

    def _withdraw_waiting(self, pending: PendingPrompt) -> bool:
        """Withdraw ``pending`` if it still waits here (not handed to the backend)."""
        if pending in self.waiting_steers:
            self.waiting_steers.remove(pending)
            self._withdrawn(pending)
            return True
        if pending in self.waiting_queue:
            self.waiting_queue.remove(pending)
            self._withdrawn(pending)
            return True
        return False

    async def _revoke(self, pending: PendingPrompt) -> bool:
        """Have the backend give back a steer it has not inserted yet."""
        if (handle := pending.steer_handle) is not None:
            withdrawn = await asyncio.shield(handle.withdraw())
            if pending.committing or pending.inserted.is_set():
                return False
            if withdrawn:
                self.in_flight_steers.pop(handle.steer_id, None)
                pending.steer_handle = None
                self._withdrawn(pending)
                return True
            return False
        return False

    def _withdrawn(self, pending: PendingPrompt) -> None:
        pending.cancelled = True
        pending.inserted.set()  # Wakes another attempt of it (same key) waiting too
        self._forget_key(pending)

    def drop(self, batch: Sequence[PendingPrompt]) -> None:
        """Drop prompts taken for a turn that won't run (they are in no queue any more)."""
        for pending in batch:
            pending.dropped = True
            pending.inserted.set()
            self._forget_key(pending)

    async def drop_all(self) -> None:
        """Drop every pending prompt (the session closes)."""
        self._keyed.clear()
        steers, self.waiting_steers = self.waiting_steers, []
        queued = list(self.waiting_queue)
        self.waiting_queue.clear()
        in_flight = list(self.in_flight_steers.values())
        self.in_flight_steers.clear()

        for pending in [*steers, *queued]:
            pending.dropped = True
            pending.inserted.set()
        for pending in in_flight:
            handle = pending.steer_handle
            pending.steer_handle = None
            if handle is not None:
                try:
                    await handle.withdraw()
                except Exception:
                    logger.exception("Failed to withdraw in-flight steer on close")
            pending.dropped = True
            pending.inserted.set()
