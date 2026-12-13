"""Turns that outlive the request that started them.

A turn can span several responses: one until it waits for the client (calls of its tools, or
questions to its user), the next once the client sent the answers. So it runs in its own
task; its events go into a queue, which each response streams from. A response ending while
the turn waits leaves it running; one cut off (the client went away) cancels it, and so does
a wait for the client's answers longer than the timeout (nobody reads the rest of the turn).
"""

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence
    from contextlib import AsyncExitStack

    from pydantic_ai import UserContent

    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool_server.served_turns.client_tools import ClientTools
    from agentpool_server.served_turns.conversations import Turn


logger = get_logger(__name__)

DEFAULT_TIMEOUT = 600.0
"""Seconds a turn waits for the client's results before it is cancelled."""


@dataclass(frozen=True)
class CallsWaiting:
    """A client tool call started waiting (the response may end here)."""


@dataclass(frozen=True)
class TurnEnded:
    """The turn is over; ``error`` if it failed."""

    error: BaseException | None = None


type TurnItem = RichAgentStreamEvent[Any] | CallsWaiting | TurnEnded


class LiveTurn:
    """A turn running in its own task, its events queued for the responses streaming it."""

    def __init__(
        self,
        turn: Turn,
        stack: AsyncExitStack,
        prompts: Sequence[UserContent],
        client_tools: ClientTools | None,
    ) -> None:
        """Prepare the turn (``start`` runs it).

        Args:
            turn: The turn, entered on ``stack`` (closed when the turn ends)
            stack: What the turn holds while it runs (its session)
            prompts: The turn's prompts
            client_tools: The turn's client tools, if the request had any
        """
        self.turn = turn
        self.client_tools = client_tools
        self.owner: object | None = None
        """The connection the turn belongs to, if only it may continue the turn."""
        self._stack = stack
        self._prompts = list(prompts)
        self._queue: asyncio.Queue[TurnItem] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._holds_stack = False
        """Whether the task has begun (and closes the stack, however it ends)."""
        self._cancelled = False
        self._end_callbacks: list[Callable[[], None]] = []

    def start(self) -> None:
        """Run the turn."""
        self._task = asyncio.create_task(self._run(), name=f"turn-{self.turn.session_id}")

    def on_end(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` once the turn is over."""
        self._end_callbacks.append(callback)

    def calls_waiting(self) -> None:
        """Note that a client tool call started waiting (called from the turn's task)."""
        self._queue.put_nowait(CallsWaiting())

    async def next_item(self, timeout: float | None = None) -> TurnItem | None:
        """The turn's next item (None: none came within ``timeout`` seconds)."""
        try:
            async with asyncio.timeout(timeout):
                return await self._queue.get()
        except TimeoutError:
            return None

    async def items(self) -> AsyncIterator[TurnItem]:
        """The turn's next items, until it ends (or the caller stops reading)."""
        while True:
            item = await self._queue.get()
            yield item
            if isinstance(item, TurnEnded):
                return

    @property
    def done(self) -> bool:
        """Whether the turn has ended."""
        return self._task is not None and self._task.done()

    def cancel(self) -> None:
        """Stop the turn (its response was cut off, or nobody waits for it anymore)."""
        if self._task is None or self._task.done():
            return
        self._cancelled = True
        # A task cancelled before its first step never runs at all: nothing would close the
        # stack. So one that has yet to begin stops itself.
        if self._holds_stack:
            self._task.cancel()

    async def stop(self) -> None:
        """Cancel the turn and wait until it has ended."""
        self.cancel()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _run(self) -> None:
        error: BaseException | None = None
        self._holds_stack = True
        try:
            async with self._stack:
                if self._cancelled:
                    raise asyncio.CancelledError  # noqa: TRY301
                async for event in self.turn.run_stream(self._prompts):
                    self._queue.put_nowait(event)
        except asyncio.CancelledError as e:
            error = e
            raise
        except Exception as e:
            logger.exception("Turn failed", session_id=self.turn.session_id)
            error = e
        finally:
            self._queue.put_nowait(TurnEnded(error))
            for callback in self._end_callbacks:
                callback()


class LiveTurns:
    """The live turns waiting for client tool results, by response id and call id."""

    def __init__(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        """Track turns waiting for the client.

        Args:
            timeout: Seconds a turn waits for the client's results before it is cancelled
        """
        self.timeout = timeout
        self._by_response: dict[str, LiveTurn] = {}
        self._by_call: dict[str, LiveTurn] = {}
        self._timers: dict[LiveTurn, asyncio.TimerHandle] = {}
        self._watched: set[LiveTurn] = set()
        """Turns whose end is watched (to forget them once they are over)."""

    def waiting(self, response_id: str, live: LiveTurn, call_ids: Sequence[str]) -> None:
        """``live`` waits for the results of ``call_ids``, asked for by ``response_id``."""
        self._by_response[response_id] = live
        for call_id in call_ids:
            self._by_call[call_id] = live
        if (earlier := self._timers.pop(live, None)) is not None:
            earlier.cancel()
        loop = asyncio.get_running_loop()
        self._timers[live] = loop.call_later(self.timeout, self._expire, live)
        if live not in self._watched:
            self._watched.add(live)
            live.on_end(lambda: self._ended(live))

    def for_response(self, response_id: str) -> LiveTurn | None:
        """The turn waiting since ``response_id``, if one is."""
        return self._by_response.get(response_id)

    def for_calls(self, call_ids: Sequence[str]) -> LiveTurn | None:
        """The one turn waiting for results among ``call_ids``, if there is one.

        Ids of no waiting call (earlier rounds a client replays) don't count.
        """
        turns = {live for call_id in call_ids if (live := self._by_call.get(call_id))}
        match list(turns):
            case [LiveTurn() as live]:
                return live
            case _:
                return None

    def resumed(self, live: LiveTurn) -> None:
        """``live`` got its results: it no longer waits."""
        if (timer := self._timers.pop(live, None)) is not None:
            timer.cancel()
        self._by_response = {k: v for k, v in self._by_response.items() if v is not live}
        self._by_call = {k: v for k, v in self._by_call.items() if v is not live}

    async def cancel(self, live: LiveTurn) -> None:
        """Stop waiting for ``live``'s results: cancel it (its connection closed)."""
        self.resumed(live)
        await live.stop()

    async def close(self) -> None:
        """Cancel the turns waiting for the client (the server stops)."""
        waiting = {*self._by_response.values(), *self._by_call.values()}
        for live in waiting:
            self.resumed(live)
        for live in waiting:
            await live.stop()

    def _expire(self, live: LiveTurn) -> None:
        logger.info(
            "Cancelled a turn: no results from the client",
            session_id=live.turn.session_id,
            timeout=self.timeout,
        )
        self.resumed(live)
        live.cancel()

    def _ended(self, live: LiveTurn) -> None:
        self._watched.discard(live)
        self.resumed(live)
