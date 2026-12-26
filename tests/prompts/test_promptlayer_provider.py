"""Tests for the PromptLayer prompt provider."""

from types import SimpleNamespace
from typing import Any

from pydantic import SecretStr
import pytest


pytest.importorskip("promptlayer")

from agentpool.prompts.manager import PromptManager
from agentpool_config.prompt_hubs import PromptLayerConfig
from agentpool_config.system_prompts import PromptLibraryConfig


@pytest.mark.parametrize(
    ("reference", "expected_params"),
    [
        ("promptlayer:review", None),
        ("promptlayer:review@2", {"version": 2}),
        ("promptlayer:review@v2", {"version": 2}),
        ("promptlayer:review@V12", {"version": 12}),
        ("promptlayer:review@production", {"label": "production"}),
        ("promptlayer:review@v2-beta", {"label": "v2-beta"}),
    ],
)
async def test_version_of_the_reference_is_requested(
    monkeypatch: pytest.MonkeyPatch,
    reference: str,
    expected_params: dict[str, Any] | None,
) -> None:
    calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        calls.append((name, params))
        return {"prompt_template": {"content": "Review this."}}

    client = SimpleNamespace(templates=SimpleNamespace(get=get))
    monkeypatch.setattr(
        "agentpool_prompts.promptlayer_provider.PromptLayer", lambda **kwargs: client
    )
    config = PromptLibraryConfig(providers=[PromptLayerConfig(api_key=SecretStr("k"))])

    assert await PromptManager(config).get(reference) == "Review this."
    assert calls == [("review", expected_params)]
