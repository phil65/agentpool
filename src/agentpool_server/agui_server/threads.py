"""AG-UI threads: which session a run continues.

Each request brings the whole conversation, as the client has it. Our sessions hold more
than that (thinking signatures, a backend's own session), so a run continues the thread's
session as long as the request agrees with it: it starts with the messages of a turn we
answered, and adds what the user said since. A client that went back in the conversation
gets a fork from there. One whose conversation we don't know (another server's, or ours
before a restart) or that changed it gets a new session, starting with what it sent.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
from typing import TYPE_CHECKING, Any

from ag_ui.core import (
    ActivityMessage,
    AssistantMessage,
    DeveloperMessage,
    SystemMessage,
    UserMessage,
)

from agentpool.agents.agui_agent.thread import dump_messages


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ag_ui.core import Message

    type Atom = tuple[str, str]

MAX_THREADS = 1024
"""Threads whose sessions are remembered (a forgotten one starts over with its messages)."""


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _atoms(message: Message) -> list[Atom]:
    """What identifies a message: what was said, and the calls made.

    Not its id, nor how the agent's words and calls are grouped into messages: clients
    differ there. Reasoning, results and instructions may be left out or differ as well.
    """
    match message:
        case UserMessage(content=str(text)):
            return [("user", _digest(text))]
        case UserMessage():
            parts = dump_messages([message])[0]["content"]
            return [("user", _digest(json.dumps(parts, sort_keys=True)))]
        case AssistantMessage(subagent_run_id=None, content=content, tool_calls=calls):
            said = [("assistant", _digest(content))] if content else []
            return [*said, *(("call", call.id) for call in calls or [])]
        case _:
            return []


def conversation(messages: Sequence[Message]) -> list[Message]:
    """The messages that are the conversation (not instructions, or a subagent's)."""
    return [
        message
        for message in messages
        if not isinstance(message, SystemMessage | DeveloperMessage | ActivityMessage)
        and message.subagent_run_id is None
    ]


def instructions_of(messages: Sequence[Message]) -> list[str]:
    """The application's instructions among ``messages``."""
    return [
        message.content
        for message in messages
        if isinstance(message, SystemMessage | DeveloperMessage) and message.content
    ]


@dataclass
class ThreadLog:
    """What we know of a thread: its messages, and where our turns ended in them."""

    atoms: list[Atom] = field(default_factory=list)
    turns: list[tuple[int, str]] = field(default_factory=list)
    """The length of the conversation after each turn, and the reference to its answer."""
    state: Any = None
    """The application's state after the last turn."""

    def extended(self, messages: Sequence[Message], reference: str, state: Any = None) -> ThreadLog:
        """The log after a turn that left the conversation at ``messages``."""
        atoms = [atom for message in messages for atom in _atoms(message)]
        turns = [turn for turn in self.turns if turn[0] < len(atoms)]
        return ThreadLog(atoms, [*turns, (len(atoms), reference)], state)


@dataclass(frozen=True)
class Continuation:
    """Where a request goes on."""

    reference: str | None
    """The answer it goes on from (None: a conversation we don't know)."""
    log: ThreadLog
    """The thread up to there."""
    before: list[Message]
    """Messages the session doesn't have, before the user's last word."""
    prompt: list[UserMessage]
    """What the user said last."""


class ThreadLogs:
    """The logs of the threads served lately."""

    def __init__(self, max_threads: int = MAX_THREADS) -> None:
        self._max_threads = max_threads
        self._logs: OrderedDict[tuple[str, str], ThreadLog] = OrderedDict()

    def record(self, agent: str, thread_id: str, log: ThreadLog) -> None:
        """Remember ``log`` as where the thread stands."""
        self._logs[agent, thread_id] = log
        self._logs.move_to_end((agent, thread_id))
        while len(self._logs) > self._max_threads:
            self._logs.popitem(last=False)

    def find(self, agent: str, thread_id: str, messages: Sequence[Message]) -> Continuation:
        """Where a request with ``messages`` goes on: after the latest turn it agrees with."""
        talk = conversation(messages)
        atoms: list[Atom] = []
        ends: list[int] = []  # How many atoms there are up to each message
        for message in talk:
            atoms += _atoms(message)
            ends.append(len(atoms))
        log = self._logs.get((agent, thread_id), ThreadLog())
        known = 0
        for mine, theirs in zip(log.atoms, atoms, strict=False):
            if mine != theirs:
                break
            known += 1
        turns = [turn for turn in log.turns if turn[0] <= known]
        length, reference = turns[-1] if turns else (0, None)
        rest = [m for m, end in zip(talk, ends, strict=True) if end > length]
        split = len(rest)
        while split and isinstance(rest[split - 1], UserMessage):
            split -= 1
        return Continuation(
            reference=reference,
            log=ThreadLog(log.atoms[:length], turns, log.state if turns else None),
            before=rest[:split],
            prompt=[m for m in rest[split:] if isinstance(m, UserMessage)],
        )


def agrees(log: ThreadLog, messages: Sequence[Message]) -> bool:
    """Whether ``messages`` go on from where ``log`` stands."""
    atoms = [atom for message in conversation(messages) for atom in _atoms(message)]
    return atoms[: len(log.atoms)] == log.atoms
