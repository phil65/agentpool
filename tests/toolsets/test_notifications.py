"""Tests for NotificationsTools provider."""

import asyncio
from typing import Any
from unittest.mock import Mock

import apprise
import pytest

from agentpool_config.toolsets import NotificationsToolsetConfig
from agentpool_toolsets import notifications
from agentpool_toolsets.notifications import NotificationsTools


@pytest.fixture
def sample_channels() -> dict[str, str | list[str]]:
    """Create sample notification channels for testing."""
    return {
        "team_slack": "slack://TokenA/TokenB/TokenC/",
        "personal_telegram": "tgram://bottoken/ChatID",
        "ops_alerts": ["slack://ops-channel/", "mailto://ops@company.com"],
    }


@pytest.fixture
def notifications_provider(sample_channels: dict[str, str | list[str]]) -> NotificationsTools:
    """Create NotificationsTools provider with sample channels."""
    return NotificationsTools(channels=sample_channels)


async def test_get_tools_returns_send_notification(notifications_provider: NotificationsTools):
    """Test that get_tools returns the send_notification tool."""
    tools = await notifications_provider.get_tools()
    assert len(tools) == 1
    assert tools[0].name == "send_notification"


async def test_tool_schema_includes_channel_enum(notifications_provider: NotificationsTools):
    """Test that tool schema includes enum for channels."""
    tools = await notifications_provider.get_tools()
    schema = tools[0].schema["function"]
    channel_prop = schema["parameters"]["properties"]["channel"]
    assert "enum" in channel_prop
    assert set(channel_prop["enum"]) == {"ops_alerts", "personal_telegram", "team_slack"}


async def test_tool_schema_message_is_required(notifications_provider: NotificationsTools):
    """Test that message is required in tool schema."""
    tools = await notifications_provider.get_tools()
    schema = tools[0].schema["function"]
    assert "message" in schema["parameters"]["required"]


async def test_tool_schema_no_tag_property(notifications_provider: NotificationsTools):
    """Test that simplified schema has no tag property."""
    tools = await notifications_provider.get_tools()
    schema = tools[0].schema["function"]
    assert "tag" not in schema["parameters"]["properties"]


class _Outbox:
    """Takes the place of the services: ``(host of the URL, title, body)`` of what was sent."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str]] = []
        self.outcomes: dict[str, bool | Exception] = {}
        """What sending to a host does, if not succeed."""


@pytest.fixture
def outbox(monkeypatch: pytest.MonkeyPatch) -> _Outbox:
    outbox = _Outbox()

    async def async_notify(self: Any, body: str, title: str = "", **kwargs: Any) -> bool:
        await asyncio.sleep(0)
        outbox.sent.append((self.host, title, body))
        outcome = outbox.outcomes.get(self.host, True)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(apprise.NotifyBase, "async_notify", async_notify)
    return outbox


@pytest.mark.parametrize(
    ("channel", "other"),
    [
        ("ops alerts", "dev alerts"),
        ("ops,alerts", "alerts"),
        ("ops", "always"),
        ("all", "private"),
        ("ops", "dev"),
    ],
)
async def test_a_channel_gets_only_its_own_messages(
    outbox: _Outbox, channel: str, other: str
) -> None:
    urls: dict[str, str | list[str]] = {
        channel: ["json://one", "json://two"],
        other: "json://other",
    }
    provider = NotificationsTools(urls)
    result = await provider.send_notification("Body", title="Title", channel=channel)
    assert result["success"] is True
    assert channel in result["target"]
    assert sorted(outbox.sent) == [("one", "Title", "Body"), ("two", "Title", "Body")]


async def test_send_notification_to_all(outbox: _Outbox) -> None:
    provider = NotificationsTools({"a b": "json://one", "all": "json://two", "none": []})
    result = await provider.send_notification("Body")
    assert result["success"] is True
    assert "all" in result["target"]
    assert sorted(outbox.sent) == [("one", "", "Body"), ("two", "", "Body")]


async def test_an_invalid_url_is_reported(outbox: _Outbox, monkeypatch: pytest.MonkeyPatch) -> None:
    error = Mock()
    monkeypatch.setattr(notifications.logger, "error", error)
    provider = NotificationsTools({"ops": "json://one", "typo": ["slak://secret/b", "json://two"]})
    error.assert_called_once()
    assert "typo" in str(error.call_args)
    assert "secret" not in str(error.call_args)
    result = await provider.send_notification("Body")
    assert result["success"] is False
    assert result["channels_with_an_invalid_url"] == ["typo"]
    assert "failed_channels" not in result
    assert sorted(host for host, *_ in outbox.sent) == ["one", "two"]
    assert (await provider.send_notification("Body", channel="ops"))["success"] is True


async def test_send_notification_unknown_channel(notifications_provider: NotificationsTools):
    """Test sending to unknown channel returns error."""
    result = await notifications_provider.send_notification(message="Test", channel="nonexistent")
    assert result["success"] is False
    assert "Unknown channel" in result["error"]
    assert "available_channels" in result


@pytest.mark.parametrize("outcome", [False, OSError("Network error")], ids=["refused", "raises"])
async def test_send_notification_failure(outbox: _Outbox, outcome: bool | Exception) -> None:
    """The others still get it, and the result names the channel."""
    outbox.outcomes["down"] = outcome
    provider = NotificationsTools({"a": "json://down", "b": "json://up"})
    result = await provider.send_notification("Body")
    assert result["success"] is False
    assert result["failed_channels"] == ["a"]
    assert sorted(host for host, *_ in outbox.sent) == ["down", "up"]


async def test_sending_does_not_block_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apprise's services block: they have to run in threads."""
    import threading

    threads: list[threading.Thread] = []

    def send(self: Any, *args: Any, **kwargs: Any) -> bool:
        threads.append(threading.current_thread())
        return True

    service = apprise.Apprise.instantiate("json://one")
    monkeypatch.setattr(type(service), "send", send)
    provider = NotificationsTools({"a": "json://one", "b": "json://two"})
    assert (await provider.send_notification("Body"))["success"] is True
    assert len(threads) == 2
    assert threading.current_thread() not in threads


async def test_an_error_of_apprise_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    async def async_notify(self: Any, **kwargs: Any) -> bool:
        raise TypeError("No such type")

    monkeypatch.setattr(apprise.Apprise, "async_notify", async_notify)
    result = await NotificationsTools({"a": "json://one"}).send_notification("Body")
    assert result["success"] is False
    assert result["error"] == "No such type"


def test_config_creates_provider(sample_channels: dict[str, str | list[str]]):
    """Test that config correctly creates provider."""
    config = NotificationsToolsetConfig(channels=sample_channels)
    provider = config.get_provider()
    assert isinstance(provider, NotificationsTools)
    assert provider.channels == sample_channels


async def test_empty_channels():
    """Test provider with no channels configured."""
    provider = NotificationsTools(channels={})
    tools = await provider.get_tools()
    assert len(tools) == 1
    schema = tools[0].schema["function"]
    # Should not have enum constraints when empty
    channel_prop = schema["parameters"]["properties"]["channel"]
    assert "enum" not in channel_prop
