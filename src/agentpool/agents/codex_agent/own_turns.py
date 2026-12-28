"""Turns Codex starts on its own, without a ``turn/start`` of ours.

Codex goes on by itself with a thread's goal, and starts a turn for what the user asks
for in a voice session (see ``realtime``). No stream of ours waits for the events of such
a turn: codexed passes them to its listeners. :class:`OwnTurns` collects them, and the
agent runs the turn like one of its own (``SessionRuntime.run_stream(backend_turn=...)``),
so approvals, interrupts, steering and the history work as for any other.
"""

import asyncio
from dataclasses import dataclass, field
from html import unescape
import re
from typing import TYPE_CHECKING, Any

from codexed.models import (
    ErrorMessage,
    ItemCompletedEvent,
    ItemStartedEvent,
    ThreadItemContextCompaction,
    ThreadItemUserMessage,
    TurnCompletedEvent,
    TurnStartedEvent,
)
from codexed.models.v2_protocol import TextUserInput


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from codexed.models import CodexEvent


CONNECTION_CHECK_SECONDS = 5.0
"""How often a turn without events looks whether the app-server is still there."""

_DELEGATION = re.compile(
    r"\s*<realtime_delegation>\s*(?P<rest><source>transcript_tail_flush</source>)?"
    r".*?<input>(?P<input>.*?)</input>.*</realtime_delegation>\s*",
    re.DOTALL,
)


def spoken_request(text: str) -> str | None:
    """What the user asked for by voice, if ``text`` is how Codex passes that to its model.

    Empty for what Codex only notes down: the rest of the conversation when a call ends.
    """
    if (match := _DELEGATION.fullmatch(text)) is None:
        return None
    return "" if match["rest"] else unescape(match["input"]).strip()


def user_text(item: ThreadItemUserMessage) -> str:
    """The text of a user message (of one spoken, only the request)."""
    text = "\n".join(part.text for part in item.content if isinstance(part, TextUserInput))
    spoken = spoken_request(text)
    return text if spoken is None else spoken


def is_spoken(item: ThreadItemUserMessage) -> bool:
    """Whether a user message came from a voice session."""
    texts = [part.text for part in item.content if isinstance(part, TextUserInput)]
    return len(texts) == 1 and spoken_request(texts[0]) is not None


def turn_of(event: CodexEvent) -> str | None:
    """The turn an event names (None: it names none)."""
    params: Any = getattr(event, "params", None)
    if (turn := getattr(params, "turn", None)) is not None:
        return turn.id
    return getattr(params, "turn_id", None)


def _is_work(event: CodexEvent) -> bool:
    """Whether an event shows that a turn does something for the user.

    Compacting the thread is a turn for Codex too, and so is noting down the rest of a call,
    but they are nothing to show as one.
    """
    if not isinstance(event, ItemStartedEvent | ItemCompletedEvent):
        return False
    match event.params.item:
        case ThreadItemContextCompaction():
            return False
        case ThreadItemUserMessage() as message:
            return bool(user_text(message)) or not is_spoken(message)
        case _:
            return True


def _ends_turn(event: CodexEvent) -> bool:
    match event:
        case TurnCompletedEvent():
            return True
        case ErrorMessage(params=data):
            return not data.will_retry
        case _:
            return False


@dataclass(kw_only=True, eq=False)
class OwnTurn:
    """A turn Codex started on its own."""

    thread_id: str
    turn_id: str
    task: asyncio.Task[None] | None = None
    """Runs it as a turn of its session."""
    request: ThreadItemUserMessage | None = None
    """The message it answers (None: it has none, e.g. a goal's next turn)."""
    ended: bool = False
    """Codex reported its end."""
    _events: asyncio.Queue[CodexEvent] = field(default_factory=asyncio.Queue)

    def put(self, event: CodexEvent) -> None:
        if (
            self.request is None
            and self.task is None
            and isinstance(event, ItemStartedEvent | ItemCompletedEvent)
            and isinstance(event.params.item, ThreadItemUserMessage)
        ):
            self.request = event.params.item
        self.ended = self.ended or _ends_turn(event)
        self._events.put_nowait(event)

    def drain(self) -> list[CodexEvent]:
        """The events nobody read yet."""
        return [self._events.get_nowait() for _ in range(self._events.qsize())]

    async def stream(self, lost: Callable[[], Exception | None]) -> AsyncIterator[CodexEvent]:
        """Its events, from the first to its end.

        Args:
            lost: Tells why the connection to the app-server ended, once it did
        """
        while True:
            try:
                async with asyncio.timeout(CONNECTION_CHECK_SECONDS):
                    event = await self._events.get()
            except TimeoutError:
                if (error := lost()) is not None:
                    raise error from None
                continue
            yield event
            if _ends_turn(event):
                return


@dataclass
class OwnTurns:
    """The turns Codex started on its own, by thread (one runs per thread)."""

    start: Callable[[OwnTurn], asyncio.Task[None]]
    """Starts running a turn that does something."""
    _turns: dict[str, OwnTurn] = field(default_factory=dict)
    _tasks: set[asyncio.Task[None]] = field(default_factory=set)
    """Those that run turns, also past the end Codex reported."""

    def get(self, thread_id: str) -> OwnTurn | None:
        """The turn running on a thread, if Codex started it."""
        return self._turns.get(thread_id)

    def handle(self, thread_id: str, event: CodexEvent) -> None:
        """Take an event of a thread of ours that belongs to no turn we started."""
        if isinstance(event, TurnStartedEvent):
            self._turns[thread_id] = OwnTurn(thread_id=thread_id, turn_id=event.params.turn.id)
        turn = self._turns.get(thread_id)
        if turn is None or turn_of(event) != turn.turn_id:
            return
        turn.put(event)
        if _is_work(event):
            self.run(turn)
        if turn.ended:
            del self._turns[thread_id]

    def run(self, turn: OwnTurn) -> asyncio.Task[None]:
        """Run ``turn`` as one of its session, unless that is done already."""
        if turn.task is None:
            turn.task = self.start(turn)
            self._tasks.add(turn.task)
            turn.task.add_done_callback(self._tasks.discard)
        return turn.task

    def join(self, thread_id: str, event: CodexEvent) -> list[CodexEvent]:
        """What came before ``event`` of a turn of ours, if Codex had started that turn.

        Codex puts a prompt into the turn it is just starting instead of starting one for
        it: both are one turn then, the prompt's, and it isn't run on its own any more.
        """
        turn = self._turns.get(thread_id)
        if turn is None or turn_of(event) != turn.turn_id:
            return []
        del self._turns[thread_id]
        if turn.task is not None:
            turn.task.cancel()  # It waits for the prompt's turn to end
        return turn.drain()

    async def clear(self) -> None:
        """Forget them all, and stop running them."""
        tasks = list(self._tasks)
        self._turns.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
