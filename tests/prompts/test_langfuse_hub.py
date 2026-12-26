"""Tests for Langfuse prompt hub provider."""

from types import SimpleNamespace
from typing import Any

from pydantic import SecretStr
import pytest


pytest.importorskip("langfuse")

from agentpool_config.prompt_hubs import LangfuseConfig
from agentpool_prompts.langfuse_hub import LangfusePromptHub


def _make_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LangfusePromptHub, list[dict[str, Any]], list[int | None]]:
    get_calls: list[dict[str, Any]] = []
    list_pages: list[int | None] = []

    class FakePrompt:
        prompt = "Review this."

        def compile(self, **kwargs: Any) -> str:
            return f"Review {kwargs}"

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get_prompt(self, name: str, **kwargs: Any) -> FakePrompt:
            get_calls.append({"name": name, **kwargs})
            return FakePrompt()

    class FakePromptsAPI:
        def list(self, *, page: int | None = None, **kwargs: Any) -> Any:
            list_pages.append(page)
            cur = page or 1
            total = 120
            size = 50
            start = (cur - 1) * size
            end = min(start + size, total)
            items = [SimpleNamespace(name=f"p{i}") for i in range(start, end)]
            meta = SimpleNamespace(page=cur, limit=size, total_items=total, total_pages=3)
            return SimpleNamespace(data=items, meta=meta)

    class FakeAPI:
        def __init__(self, **kwargs: Any) -> None:
            self.prompts = FakePromptsAPI()

    import langfuse.api.client

    monkeypatch.setattr("agentpool_prompts.langfuse_hub.Langfuse", FakeClient)
    monkeypatch.setattr(langfuse.api.client, "LangfuseAPI", FakeAPI)
    config = LangfuseConfig(secret_key=SecretStr("s"), public_key=SecretStr("p"))
    return LangfusePromptHub(config), get_calls, list_pages


@pytest.mark.parametrize(
    ("raw_version", "expected_version", "expected_label"),
    [
        (None, None, None),
        ("2", 2, None),
        ("v2", 2, None),
        ("V12", 12, None),
        ("production", None, "production"),
        ("v2-beta", None, "v2-beta"),
    ],
)
async def test_get_prompt_handles_numeric_v_prefix_and_labels(
    monkeypatch: pytest.MonkeyPatch,
    raw_version: str | None,
    expected_version: int | None,
    expected_label: str | None,
) -> None:
    hub, get_calls, _ = _make_hub(monkeypatch)
    result = await hub.get_prompt("review", version=raw_version)
    assert result == "Review this."
    assert len(get_calls) == 1
    assert get_calls[0]["version"] == expected_version
    assert get_calls[0].get("label") == expected_label


async def test_list_prompts_reads_all_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    hub, _, list_pages = _make_hub(monkeypatch)
    prompts = await hub.list_prompts()
    assert len(prompts) == 120
    assert prompts[0] == "p0"
    assert prompts[-1] == "p119"
    assert list_pages == [1, 2, 3]


async def test_list_prompts_keeps_the_pages_read_before_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page that fails doesn't hide the prompts of the pages before it."""
    hub, _, _ = _make_hub(monkeypatch)
    read_page = hub._api_client.prompts.list

    def failing(*, page: int | None = None, **kwargs: Any) -> Any:
        if page == 2:
            msg = "too many requests"
            raise RuntimeError(msg)
        return read_page(page=page, **kwargs)

    monkeypatch.setattr(hub._api_client.prompts, "list", failing)
    assert await hub.list_prompts() == [f"p{i}" for i in range(50)]
