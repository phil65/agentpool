"""ACP storage provider: listing sessions of an agent that can't list them."""

from typing import Any

from aclientp import RequestError
import pytest

from agentpool_storage.acp_provider import provider as provider_module
from agentpool_storage.acp_provider.provider import ACPStorageProvider
from agentpool_storage.models import QueryFilters


class _Connection:
    def __init__(self, error: Exception) -> None:
        self.error = error

    async def list_sessions(self, _request: Any) -> Any:
        raise self.error


class _Logger:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def debug(self, *_args: Any, **_kwargs: Any) -> None:
        self.calls.append("debug")

    def exception(self, *_args: Any, **_kwargs: Any) -> None:
        self.calls.append("exception")


@pytest.mark.parametrize(
    ("error", "logged"),
    [
        (RequestError.method_not_found("session/list"), "debug"),
        (RequestError.internal_error(), "exception"),
        (RuntimeError("connection lost"), "exception"),
    ],
)
async def test_list_without_support_is_quiet(
    monkeypatch: pytest.MonkeyPatch, error: Exception, logged: str
) -> None:
    """``-32601`` (v1 agents without ``sessionCapabilities.list``) is no failure."""
    logger = _Logger()
    monkeypatch.setattr(provider_module, "logger", logger)
    provider = ACPStorageProvider(connection=_Connection(error))  # type: ignore[arg-type]
    assert await provider.get_sessions(QueryFilters()) == []
    assert logger.calls == [logged]
