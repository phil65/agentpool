"""Prompts stored in Braintrust are data: their variables are filled in, nothing runs."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest


pytest.importorskip("braintrust")

from agentpool_config.prompt_hubs import BraintrustConfig
from agentpool_prompts import braintrust_hub


if TYPE_CHECKING:
    from pathlib import Path


def _hub(monkeypatch: pytest.MonkeyPatch, content: str, kind: str = "chat") -> Any:
    def load_prompt(**kwargs: Any) -> Any:
        if kind == "completion":
            block = SimpleNamespace(type="completion", content=content)
        else:
            block = SimpleNamespace(type="chat", messages=[SimpleNamespace(content=content)])
        return SimpleNamespace(prompt=block)

    monkeypatch.setattr(braintrust_hub, "init_logger", lambda **kwargs: None)
    monkeypatch.setattr(braintrust_hub, "load_prompt", load_prompt)
    return braintrust_hub.BraintrustPromptHub(BraintrustConfig(project="p"))


async def test_template_code_in_a_stored_prompt_does_not_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Whoever can edit the Braintrust project must not run code here."""
    marker = tmp_path / "pwned"
    code = f"open({str(marker)!r}, 'w').write('1')"
    hub = _hub(monkeypatch, '{{ "' + code + '" | evaluate }} hi {{ name }}')
    text = await hub.get_prompt("p", variables={"name": "Ada"})
    assert not marker.exists()
    assert text.endswith(" hi Ada")


async def test_variables_are_filled_in_mustache_style(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = _hub(monkeypatch, "Dear {{name}}, re {{ topic.title }} ({{{raw}}}, {{missing}}).")
    variables = {"name": "Ada", "topic": {"title": "<engines>"}, "raw": [1, 2]}
    text = await hub.get_prompt("p", variables=variables)
    assert text == "Dear Ada, re <engines> ([1, 2], )."


async def test_completion_prompts_and_no_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = _hub(monkeypatch, "Summarize {{text}}", kind="completion")
    assert await hub.get_prompt("p") == "Summarize {{text}}"
    assert await hub.get_prompt("p", variables={"text": "this"}) == "Summarize this"


async def test_list_prompts_reads_a_successful_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 200 answer was raised as "Failed to list prompts"."""
    import httpx2

    obj = {"id": "1", "name": "greet", "slug": "greet", "project_id": "p", "org_id": "o"}

    def answer(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"objects": [obj]})

    client_type = httpx2.AsyncClient
    transport = httpx2.MockTransport(answer)
    monkeypatch.setattr(httpx2, "AsyncClient", lambda: client_type(transport=transport))
    hub = _hub(monkeypatch, "")
    hub.api_key = "key"
    assert await hub.list_prompts() == ["greet"]


async def test_list_prompts_returns_slugs_for_get_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """list_prompts returns slugs (what get_prompt passes to load_prompt), not display names."""
    import httpx2

    obj = {
        "id": "1",
        "name": "Code Review",
        "slug": "code-review",
        "project_id": "p",
        "org_id": "o",
    }

    def answer(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"objects": [obj]})

    client_type = httpx2.AsyncClient
    transport = httpx2.MockTransport(answer)
    monkeypatch.setattr(httpx2, "AsyncClient", lambda: client_type(transport=transport))
    hub = _hub(monkeypatch, "")
    hub.api_key = "key"
    assert await hub.list_prompts() == ["code-review"]
    assert hub.get_prompt_metadata("code-review") is not None
