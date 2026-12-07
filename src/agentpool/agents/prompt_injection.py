"""Prompt injection, steering handles, and queuing manager for agents.

Provides unified handling for:
- Immediate injection (consumed by agent hooks mid-run)
- Tracked mid-turn steers (:class:`SteerHandle`, drained at safe points)
- Queued prompts (processed after current run completes)
- Fallback behavior (unconsumed injections become queued prompts unless opted out)
"""

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import inspect
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator

    from agentpool.common_types import PromptCompatible

logger = get_logger(__name__)

type SteerOutcome = Literal["inserted", "not_inserted", "withdrawn"]
"""Final disposition of a mid-turn steer request."""

_HELD_BACK: ContextVar[bool] = ContextVar("agentpool_injections_held_back", default=False)
"""Whether hooks in this context leave pending injections alone (see :func:`held_back`)."""


@contextmanager
def held_back(active: bool = True) -> Generator[None]:
    """Leave pending injections to the turn while the block runs (when ``active``).

    For a nested self-call: user input steered into the turn meanwhile is the turn's,
    not the nested run's (its tools' hooks would take it in otherwise). Restores the
    previous value by value, so leaving from another context can't fail.
    """
    if not active:
        yield
        return
    previous = _HELD_BACK.get()
    _HELD_BACK.set(True)
    try:
        yield
    finally:
        _HELD_BACK.set(previous)


class SteerHandle:
    """Tracks a mid-turn steer until inserted at a safe point, withdrawn, or turn end.

    Using an :class:`asyncio.Event` internally lets handles be constructed outside a
    running loop and awaited by multiple tasks without cancellation side effects.
    """

    def __init__(
        self,
        steer_id: str | None = None,
        *,
        withdraw: Callable[[], Awaitable[bool] | bool] | None = None,
        outcome: SteerOutcome | None = None,
    ) -> None:
        self.steer_id: str = steer_id or str(uuid4())
        self._withdraw = withdraw
        self._outcome: SteerOutcome | None = outcome
        self._event = asyncio.Event()
        if outcome is not None:
            self._event.set()

    @classmethod
    def resolved(cls, outcome: SteerOutcome, *, steer_id: str | None = None) -> SteerHandle:
        """Create an already-resolved handle."""
        return cls(steer_id=steer_id, outcome=outcome)

    @property
    def done(self) -> bool:
        """Whether the steer has reached a terminal outcome."""
        return self._outcome is not None

    @property
    def outcome(self) -> SteerOutcome | None:
        """The terminal outcome, or None while still pending."""
        return self._outcome

    @property
    def inserted(self) -> bool:
        """Whether the steered message was inserted into the running turn."""
        return self._outcome == "inserted"

    def resolve(self, outcome: SteerOutcome) -> bool:
        """Set the terminal outcome if not yet resolved.

        Returns:
            True if this call transitioned the handle, False if already resolved.
        """
        if self._outcome is not None:
            return False
        self._outcome = outcome
        self._event.set()
        return True

    def mark_inserted(self) -> bool:
        """Record that the steered message entered the conversation at a safe point."""
        return self.resolve("inserted")

    def mark_not_inserted(self) -> bool:
        """Record that the turn ended before the steer reached a safe point."""
        return self.resolve("not_inserted")

    def mark_withdrawn(self) -> bool:
        """Record that the steer was withdrawn before insertion."""
        return self.resolve("withdrawn")

    async def wait(self) -> SteerOutcome:
        """Wait until the steer is inserted, withdrawn, or the turn ends without it."""
        await self._event.wait()
        assert self._outcome is not None
        return self._outcome

    async def withdraw(self) -> bool:
        """Best-effort revoke before insertion.

        Returns:
            True if the steer was withdrawn and will not be inserted into the running
            turn. False if it was already inserted, already ended, or the backend cannot
            revoke an in-flight steer.
        """
        if self._outcome is not None:
            return self._outcome == "withdrawn"
        if self._withdraw is None:
            return False
        result = self._withdraw()
        if inspect.isawaitable(result):
            result = await result
        if result:
            self.resolve("withdrawn")
            return self._outcome == "withdrawn"
        return False

    def __repr__(self) -> str:
        return f"SteerHandle(steer_id={self.steer_id!r}, outcome={self._outcome!r})"


@dataclass(slots=True)
class _PendingInjection:
    message: str
    handle: SteerHandle
    fallback_to_queue: bool = True
    from_steer: bool = False


class PromptInjectionManager:
    """Manages prompt injection, mid-turn steers, and queuing for agents.

    This class handles three types of prompt scheduling:

    1. **Tool injections** (`inject(..., from_steer=False)`): Messages injected mid-run
       via post-tool hooks. If no tool executes, they fall back to queued prompts.
    2. **User steers** (`inject(..., from_steer=True)`): Messages steered into a running
       turn, drained together at the next safe point (e.g. before the next model request).
       With ``fallback_to_queue=False``, unconsumed steers resolve to ``"not_inserted"``
       when the turn ends instead of running inside the same stream.
    3. **Queued prompts** (`queue`): Prompts processed after the current run completes.
    """

    def __init__(self) -> None:
        """Initialize the injection manager."""
        self._pending_injections: list[_PendingInjection] = []
        self._queued_prompts: list[tuple[PromptCompatible, ...]] = []

    def inject(
        self,
        message: str,
        *,
        fallback_to_queue: bool = True,
        from_steer: bool = False,
    ) -> SteerHandle:
        """Queue a message for immediate injection or mid-turn steering.

        Args:
            message: Message to inject
            fallback_to_queue: Whether an unconsumed message falls back to the turn's
                internal queue when the iteration finishes
            from_steer: True for user steers (drained together at safe points), False for
                tool-originated injections (consumed in post-tool hooks)

        Returns:
            Handle tracking whether/when the message is inserted or withdrawn
        """
        entry: _PendingInjection

        def _withdraw() -> bool:
            try:
                self._pending_injections.remove(entry)
            except ValueError:
                return False
            logger.debug("Withdrew pending injection", steer_id=entry.handle.steer_id)
            return True

        handle = SteerHandle(withdraw=_withdraw)
        entry = _PendingInjection(
            message=message,
            handle=handle,
            fallback_to_queue=fallback_to_queue,
            from_steer=from_steer,
        )
        self._pending_injections.append(entry)
        logger.debug(
            "Queued injection",
            message_len=len(message),
            from_steer=from_steer,
            fallback_to_queue=fallback_to_queue,
        )
        return handle

    def queue(self, *prompts: PromptCompatible) -> None:
        """Queue prompts to be processed after current run completes.

        Args:
            *prompts: Prompts to queue (same format as run/run_stream)
        """
        self._queued_prompts.append(prompts)
        logger.debug("Queued prompt", num_parts=len(prompts))

    async def consume(self) -> str | None:
        """Consume the next pending tool injection (not user steers).

        Called by post-tool hooks to get the next tool-originated message to inject
        into the tool return. The message is wrapped in XML tags for clear delineation.

        Returns:
            The next injection message wrapped in XML tags, or None if none pending (or
            held back for the turn, see :func:`held_back`)
        """
        if _HELD_BACK.get():
            return None
        for idx, entry in enumerate(self._pending_injections):
            if not entry.from_steer:
                self._pending_injections.pop(idx)
                entry.handle.mark_inserted()
                logger.debug("Consumed injection", message_len=len(entry.message))
                return f"<injected-context>\n{entry.message}\n</injected-context>"
        return None

    async def consume_all(self) -> list[str]:
        """Consume all pending injections (both tool injections and steers).

        Returns:
            List of all pending injection messages wrapped in XML tags (may be empty)
        """
        if _HELD_BACK.get():
            return []
        entries = self._pending_injections
        self._pending_injections = []
        result: list[str] = []
        for entry in entries:
            entry.handle.mark_inserted()
            result.append(f"<injected-context>\n{entry.message}\n</injected-context>")
        if result:
            logger.debug("Consumed all injections", count=len(result))
        return result

    def consume_steers(self) -> list[tuple[str, SteerHandle]]:
        """Drain all pending user steers in arrival order at a safe point.

        Marks every drained handle as ``"inserted"``. Leaves tool injections
        (``from_steer=False``) untouched. Returns an empty list while
        :func:`held_back` is active.
        """
        if _HELD_BACK.get() or not self._pending_injections:
            return []
        steers: list[tuple[str, SteerHandle]] = []
        remaining: list[_PendingInjection] = []
        for entry in self._pending_injections:
            if entry.from_steer:
                entry.handle.mark_inserted()
                steers.append((entry.message, entry.handle))
            else:
                remaining.append(entry)
        self._pending_injections = remaining
        if steers:
            logger.debug("Consumed steers at safe point", count=len(steers))
        return steers

    def flush_pending_to_queue(self) -> None:
        """Move unconsumed fallback injections to queued prompts; mark others not inserted.

        Called at the end of each run iteration. Injections with
        ``fallback_to_queue=True`` become regular queued prompts; steers with
        ``fallback_to_queue=False`` resolve as ``"not_inserted"`` so callers (such as
        the ACP v2 server) can end the current turn cleanly and start the next turn
        with them.
        """
        if not self._pending_injections:
            return
        entries = self._pending_injections
        self._pending_injections = []
        queued = 0
        for entry in entries:
            entry.handle.mark_not_inserted()
            if entry.fallback_to_queue:
                self._queued_prompts.append((entry.message,))
                queued += 1
        if queued:
            logger.debug("Flushing unconsumed injections to queue", count=queued)

    def pop_queued(self) -> tuple[PromptCompatible, ...] | None:
        """Get the next queued prompt group.

        Returns:
            Tuple of prompts, or None if queue is empty
        """
        return self._queued_prompts.pop(0) if self._queued_prompts else None

    def insert_queued(self, prompts: tuple[PromptCompatible, ...]) -> None:
        """Insert prompts at the front of the queue.

        Used to add the initial prompts from run_stream.

        Args:
            prompts: Prompts to insert at front
        """
        self._queued_prompts.insert(0, prompts)

    def has_queued(self) -> bool:
        """Check if there are queued prompts waiting."""
        return bool(self._queued_prompts)

    def has_pending(self) -> bool:
        """Check if there are pending injections."""
        return bool(self._pending_injections)

    def clear(self) -> None:
        """Clear all pending injections and queued prompts, resolving pending handles.

        Called when run_stream exits (normally, cancelled, or on error).
        """
        for entry in self._pending_injections:
            entry.handle.mark_not_inserted()
        self._pending_injections.clear()
        self._queued_prompts.clear()

    def __repr__(self) -> str:
        return (
            f"PromptInjectionManager("
            f"pending={len(self._pending_injections)}, "
            f"queued={len(self._queued_prompts)})"
        )
