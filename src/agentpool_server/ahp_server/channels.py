"""The channels of the host: their states, the order of actions, who is subscribed.

Every action gets the next ``serverSeq``, is reduced into its channel's state and goes to the
channel's subscribers. The latest actions are kept, so a client that reconnects gets those it
missed instead of whole states.
"""

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from agentpool.utils.time_utils import now_ms
from agentpool_server.ahp_server.models import ChatState, RootState, SessionState
from agentpool_server.ahp_server.reducers import reduce_chat, reduce_root, reduce_session
from agentpool_server.ahp_server.wire import ROOT, NotFoundError, dump


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from pydantic import BaseModel

    from agentpool_server.ahp_server.wire import Json


type ChannelState = RootState | SessionState | ChatState

REPLAY_SIZE = 10_000
"""How many actions are kept for clients that reconnect."""


@dataclass(frozen=True, slots=True)
class Origin:
    """The client an action comes from, and its number there."""

    client_id: str
    client_seq: int


@dataclass(frozen=True, slots=True)
class Envelope:
    """An action with its place in the order of all actions, as sent."""

    channel: str
    action_type: str
    server_seq: int
    data: Json


class Subscriber(Protocol):
    """A connection, as the channels see it."""

    def send_action(self, envelope: Envelope) -> None:
        """Send an action of a subscribed channel (never waits for the client)."""

    def notify(self, method: str, params: Json) -> None:
        """Send a notification of a subscribed channel (never waits for the client)."""


def _envelope(channel: str, action: Json, seq: int, origin: Origin | None) -> Envelope:
    data: Json = {"channel": channel, "action": action, "serverSeq": seq}
    if origin is not None:
        data["origin"] = {"clientId": origin.client_id, "clientSeq": origin.client_seq}
    return Envelope(channel, action["type"], seq, data)


class Channels:
    """All channels with a state, and their subscribers."""

    def __init__(self, root: RootState, *, replay_size: int = REPLAY_SIZE) -> None:
        """Start with the root channel.

        Args:
            root: State of the root channel
            replay_size: How many actions to keep for clients that reconnect
        """
        # From the clock, so a number of an earlier run of the server is never taken for one
        # of this run: its clients get new snapshots
        self.seq = now_ms()
        self._replayable_from = self.seq
        """The last number after which every action is still kept."""
        self._log: deque[Envelope] = deque()
        self._replay_size = replay_size
        self._states: dict[str, ChannelState] = {ROOT: root}
        self._subscribers: dict[str, set[Subscriber]] = {}

    # --- states --------------------------------------------------------------------------

    def __contains__(self, channel: object) -> bool:
        return channel in self._states

    def open(self, channel: str, state: SessionState | ChatState) -> None:
        """Add a channel."""
        self._states[channel] = state

    def close(self, channel: str) -> None:
        """Remove a channel, with its subscriptions."""
        self._states.pop(channel, None)
        self._subscribers.pop(channel, None)

    @property
    def root(self) -> RootState:
        """The root channel's state."""
        state = self._states[ROOT]
        assert isinstance(state, RootState)
        return state

    def session(self, channel: str) -> SessionState:
        """A session channel's state."""
        state = self._states[channel]
        assert isinstance(state, SessionState)
        return state

    def chat(self, channel: str) -> ChatState:
        """A chat channel's state."""
        state = self._states[channel]
        assert isinstance(state, ChatState)
        return state

    def replace(self, channel: str, state: SessionState | ChatState) -> None:
        """Set a state without an action: subscribers learn of the change in another way."""
        assert channel in self._states
        self._states[channel] = state

    def snapshot(self, channel: str) -> Json:
        """A channel's state now.

        Raises:
            NotFoundError: There is no such channel
        """
        if (state := self._states.get(channel)) is None:
            raise NotFoundError(f"No channel {channel}")
        return {"resource": channel, "state": dump(state), "fromSeq": self.seq}

    # --- actions -------------------------------------------------------------------------

    def apply(self, channel: str, action: BaseModel, origin: Origin | None = None) -> None:
        """Reduce an action into its channel's state and send it to the subscribers."""
        match self._states[channel]:
            case RootState() as root:
                self._states[channel] = reduce_root(root, action)
            case SessionState() as session:
                self._states[channel] = reduce_session(session, action)
            case ChatState() as chat:
                self._states[channel] = reduce_chat(chat, action)
        self.seq += 1
        envelope = _envelope(channel, dump(action), self.seq, origin)
        self._log.append(envelope)
        while len(self._log) > self._replay_size:
            self._replayable_from = self._log.popleft().server_seq
        for subscriber in list(self._subscribers.get(channel, ())):
            subscriber.send_action(envelope)

    def rejection(self, channel: str, action: Json, origin: Origin, reason: str) -> Json:
        """A refused action (as it came), for the client it is from: the others never saw it."""
        self.seq += 1
        envelope = _envelope(channel, action, self.seq, origin)
        return {**envelope.data, "rejectionReason": reason}

    def missed(self, since: int, channels: Collection[str]) -> list[Envelope] | None:
        """The actions of ``channels`` after ``since``, or None if not all are kept."""
        if not self._replayable_from <= since <= self.seq:
            return None
        return [e for e in self._log if e.server_seq > since and e.channel in channels]

    def notify(self, channel: str, method: str, params: Json) -> None:
        """Send a notification to a channel's subscribers."""
        for subscriber in list(self._subscribers.get(channel, ())):
            subscriber.notify(method, {"channel": channel, **params})

    # --- subscriptions -------------------------------------------------------------------

    def subscribe(self, channel: str, subscriber: Subscriber) -> None:
        """Send a channel's actions and notifications to ``subscriber`` from now on."""
        self._subscribers.setdefault(channel, set()).add(subscriber)

    def unsubscribe(self, subscriber: Subscriber, channels: Iterable[str] | None = None) -> None:
        """End subscriptions (without ``channels``: all of the subscriber's)."""
        for channel in list(self._subscribers) if channels is None else channels:
            self._subscribers.get(channel, set()).discard(subscriber)
