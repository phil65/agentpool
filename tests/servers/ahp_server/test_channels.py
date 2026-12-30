"""The order of actions, what is kept of them, and what clients that come back get."""

from typing import TYPE_CHECKING, Any

import pytest

from agentpool_server.ahp_server.channels import Channels, Envelope, Origin
from agentpool_server.ahp_server.models import RootActiveSessionsChangedAction, RootState
from agentpool_server.ahp_server.wire import ROOT, NotFoundError


if TYPE_CHECKING:
    from agentpool_server.ahp_server.wire import Json


class Recorder:
    """A subscriber that keeps what it gets."""

    def __init__(self) -> None:
        self.envelopes: list[Envelope] = []
        self.notifications: list[tuple[str, Json]] = []

    def send_action(self, envelope: Envelope) -> None:
        self.envelopes.append(envelope)

    def notify(self, method: str, params: Json) -> None:
        self.notifications.append((method, params))


def counted(count: int) -> RootActiveSessionsChangedAction:
    return RootActiveSessionsChangedAction(active_sessions=count)


def channels(**options: Any) -> Channels:
    return Channels(RootState(agents=[], active_sessions=0), **options)


def test_actions_are_numbered_reduced_and_sent() -> None:
    store, recorder = channels(), Recorder()
    start = store.seq
    store.subscribe(ROOT, recorder)
    store.apply(ROOT, counted(1), Origin("me", 7))
    store.unsubscribe(recorder)
    store.apply(ROOT, counted(2))
    (envelope,) = recorder.envelopes
    assert envelope.data == {
        "channel": ROOT,
        "action": {"type": "root/activeSessionsChanged", "activeSessions": 1},
        "serverSeq": start + 1,
        "origin": {"clientId": "me", "clientSeq": 7},
    }
    snapshot = store.snapshot(ROOT)
    assert (snapshot["state"]["activeSessions"], snapshot["fromSeq"]) == (2, start + 2)


def test_missed_actions_are_replayed_while_kept() -> None:
    store = channels(replay_size=3)
    start = store.seq
    for count in range(1, 6):
        store.apply(ROOT, counted(count))
    missed = store.missed(start + 2, {ROOT})
    assert missed is not None
    assert [e.server_seq for e in missed] == [start + 3, start + 4, start + 5]
    assert store.missed(start + 1, {ROOT}) is None  # One of them is gone
    assert store.missed(start + 5, {ROOT}) == []
    assert store.missed(start + 6, {ROOT}) is None  # Not of this run of the server
    assert store.missed(start + 3, set()) == []


def test_unknown_channels_have_no_snapshot() -> None:
    with pytest.raises(NotFoundError):
        channels().snapshot("x:/1")
