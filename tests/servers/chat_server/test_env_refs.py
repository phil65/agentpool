"""``${VAR}`` references in tokens reach the platforms as the variables' values."""

from typing import TYPE_CHECKING, Any, Self
from unittest.mock import Mock

from agentpool_config.chat_channels import DiscordChannelConfig
from agentpool_config.storage import T3StorageConfig
from agentpool_server.chat_server.channels.discord import DiscordChannel
from agentpool_storage.t3_provider import T3StorageProvider, provider as t3_module


if TYPE_CHECKING:
    import pytest


async def test_token_env_refs_are_expanded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_BOT_TOKEN", "real-token")
    monkeypatch.setenv("MY_T3_TOKEN", "real-t3-token")

    channel = DiscordChannel(DiscordChannelConfig(token="${MY_BOT_TOKEN}"), Mock())
    assert channel.connect_payload()["d"]["token"] == "real-token"

    class FakeClient:
        async def __aenter__(self) -> Self:
            return self

        async def aclose(self) -> None:
            pass

    signed_in: dict[str, Any] = {}

    def connect(**kwargs: Any) -> FakeClient:
        signed_in.update(kwargs)
        return FakeClient()

    async def no_folders(*args: Any, **kwargs: Any) -> dict[str, str]:
        return {}

    monkeypatch.setattr(t3_module.threads, "connect", connect)
    monkeypatch.setattr(t3_module.threads, "project_folders", no_folders)
    config = T3StorageConfig(url="http://localhost:1", token="${MY_T3_TOKEN}")
    async with T3StorageProvider(config):
        assert signed_in["token"] == "real-t3-token"
