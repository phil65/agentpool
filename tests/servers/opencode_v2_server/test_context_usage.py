"""Context usage endpoints (OpenCode 2.5.1) and the 403 answers of secrets and MCP Apps."""

from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter
import pytest

from agentpool_server.opencode_v2_server.context_usage import (
    classify_tool_call,
    context_raw,
    context_usage,
)
from opencode_v2_sdk.models import (
    ModelRef,
    SessionContextUsageInfo,
    SessionContextUsageRawInfo,
    SessionMessageAssistant,
    SessionMessageCompactionCompleted,
    SessionMessageShell,
    SessionMessageUser,
)

from .conftest import create_session, prompt_and_wait


if TYPE_CHECKING:
    from httpx2 import AsyncClient


SESSION = "ses_test"


def user(message_id: str, text: str) -> SessionMessageUser:
    return SessionMessageUser.model_validate({
        "id": message_id,
        "time": {"created": 1},
        "text": text,
    })


def assistant(
    message_id: str,
    text: str,
    *,
    input_tokens: int,
    cache_read: int = 0,
    output: int = 10,
    model_id: str = "m",
    provider_id: str = "p",
) -> SessionMessageAssistant:
    return SessionMessageAssistant.model_validate({
        "id": message_id,
        "time": {"created": 1},
        "agent": "helper",
        "model": {"id": model_id, "providerID": provider_id},
        "content": [{"type": "text", "text": text}],
        "tokens": {
            "input": input_tokens,
            "output": output,
            "reasoning": 0,
            "cache": {"read": cache_read, "write": 0},
        },
    })


def compaction(message_id: str, summary: str) -> SessionMessageCompactionCompleted:
    return SessionMessageCompactionCompleted.model_validate({
        "id": message_id,
        "time": {"created": 1},
        "reason": "auto",
        "summary": summary,
    })


def test_steps_measure_the_prompt_and_calibrate_the_estimates() -> None:
    messages: list[Any] = [
        user("msg_1", "x" * 400),  # ~100 estimated tokens
        assistant("msg_2", "y" * 400, input_tokens=500),
        user("msg_3", "z" * 400),
        # The provider says the prompt grew by 300; the estimate was 100 + 100.
        assistant("msg_4", "done", input_tokens=200, cache_read=600),
    ]
    info = context_usage(SESSION, 7, messages)
    assert [s.prompt for s in info.steps] == [500, 800]
    assert [s.delta for s in info.steps] == [500, 300]
    assert info.window.measured == 800
    assert info.window.last_output == 10
    assert info.window.model is not None
    assert info.window.model.provider_id == "p"
    # Up to the last step: the first user message unscaled, then 300 spread over the two
    # items added since (assistant reply and second user message).
    chat = next(b for b in info.buckets if b.id == "chat")
    assert chat.tokens == 100 + 300
    assert info.estimated_total == 400
    assert info.cache.session.input == 700
    assert info.cache.session.cache_read == 600
    assert info.cache.misses == 0
    assert info.through_seq == 7
    assert not info.compacted


def test_epoch_starts_at_the_last_compaction() -> None:
    messages: list[Any] = [
        user("msg_1", "old " * 100),
        assistant("msg_2", "old reply", input_tokens=900),
        compaction("msg_3", "s" * 80),
        user("msg_4", "new question"),
    ]
    info = context_usage(SESSION, 1, messages)
    assert info.compacted
    assert info.compaction_count == 1
    assert info.steps == []  # the step before the compaction is not part of the epoch
    assert {b.id for b in info.buckets} == {"compaction", "chat"}
    raw = context_raw(SESSION, 1, messages)
    assert [p.category for p in raw.parts] == ["compaction", "chat"]
    assert raw.parts[1].offset_tokens == raw.parts[0].tokens
    assert raw.measured_prompt == 0


@pytest.mark.parametrize(
    ("name", "tool_input", "expected"),
    [
        ("read", {"path": "a.py"}, ("files", "a.py", False)),
        ("bash", {"command": "ls  -la"}, ("shell", "ls -la", False)),
        ("task", {"description": "look"}, ("agents", "look", False)),
        ("add", {"a": 1}, ("codemode", "add", True)),
    ],
)
def test_classify_tool_call(name: str, tool_input: Any, expected: tuple[str, str, bool]) -> None:
    assert classify_tool_call(name, tool_input, None) == expected


async def test_context_usage_of_a_session(client: AsyncClient) -> None:
    sid = await create_session(client)
    await prompt_and_wait(client, sid, "hello")
    response = await client.get(f"/api/experimental/session/{sid}/context/usage")
    assert response.status_code == 200
    info = TypeAdapter(SessionContextUsageInfo).validate_python(response.json()["data"])
    assert info.session_id == sid
    assert info.through_seq > 0
    assert len(info.steps) == 2  # tool step and text step
    assert all(step.seq > 0 for step in info.steps)
    assert info.window.measured == info.steps[-1].prompt
    assert info.prompt.source == "estimated"
    assert "codemode" in {b.id for b in info.buckets}  # the ``add`` tool call

    response = await client.get(
        f"/api/experimental/session/{sid}/context/raw", params={"includePrompt": "true"}
    )
    assert response.status_code == 200
    raw = TypeAdapter(SessionContextUsageRawInfo).validate_python(response.json()["data"])
    assert raw.parts[0].role == "user"
    assert raw.parts[0].title == "hello"
    assert [p.index for p in raw.parts] == list(range(len(raw.parts)))


@pytest.mark.parametrize(
    "params", [{"topItems": "0"}, {"topItems": "51"}, {"topItems": "x"}, {"includeText": "yes"}]
)
async def test_context_usage_rejects_bad_queries(
    client: AsyncClient, params: dict[str, str]
) -> None:
    sid = await create_session(client)
    response = await client.get(f"/api/experimental/session/{sid}/context/usage", params=params)
    assert response.status_code == 400


async def test_context_usage_of_an_unknown_session(client: AsyncClient) -> None:
    response = await client.get("/api/experimental/session/ses_missing/context/usage")
    assert response.status_code == 404


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/experimental/secret"),
        ("PUT", "/api/experimental/secret"),
        ("DELETE", "/api/experimental/secret"),
        ("POST", "/api/experimental/mcp/server/app/call"),
        ("POST", "/api/experimental/mcp/server/app/resource"),
        ("POST", "/api/experimental/location/scratch"),
    ],
)
async def test_secrets_and_mcp_apps_are_off(client: AsyncClient, method: str, path: str) -> None:
    response = await client.request(method, path)
    assert response.status_code == 403
    assert response.json()["_tag"] == "ForbiddenError"


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/experimental/session/ses_1/asset"),
        ("PATCH", "/api/experimental/automation/auto_1"),
        ("POST", "/api/experimental/generate/speech"),
        ("POST", "/api/experimental/generate/transcription"),
    ],
)
async def test_v2_6_unsupported_routes_return_503(
    client: AsyncClient, method: str, path: str
) -> None:
    response = await client.request(method, path)
    assert response.status_code == 503
    assert response.json()["_tag"] == "ServiceUnavailableError"


def test_a_failed_tool_call_counts_its_error() -> None:
    message = SessionMessageAssistant.model_validate({
        "id": "msg_1",
        "time": {"created": 1},
        "agent": "helper",
        "model": {"id": "m", "providerID": "p"},
        "content": [
            {
                "type": "tool",
                "id": "call_1",
                "name": "bash",
                "time": {"created": 1},
                "state": {
                    "status": "error",
                    "input": {"command": "make"},
                    "error": {"type": "ToolError", "message": "e" * 700},
                },
            }
        ],
    })
    raw = context_raw(SESSION, 1, [message])
    assert [(p.role, p.category) for p in raw.parts] == [("assistant", "shell"), ("tool", "shell")]
    assert raw.parts[1].chars > 700


def test_background_shells_are_not_counted() -> None:
    shell = SessionMessageShell.model_validate({
        "id": "msg_1",
        "time": {"created": 1},
        "metadata": {"background": True},
        "shellID": "sh_1",
        "command": "sleep 100",
        "status": "exited",
    })
    assert context_raw(SESSION, 1, [shell]).parts == []


def test_model_before_the_epoch_and_the_session_default() -> None:
    messages: list[Any] = [
        user("msg_1", "hi"),
        assistant("msg_2", "hello", input_tokens=50),
        compaction("msg_3", "summary"),
    ]
    info = context_usage(SESSION, 1, messages)
    assert info.window.model is not None
    assert info.window.model.id == "m"
    default = ModelRef(id="d", provider_id="q")
    assert context_raw(SESSION, 1, [user("msg_1", "hi")], default_model=default).model == default


def test_model_switch_resets_step_baseline_without_cache_miss() -> None:
    messages: list[Any] = [
        user("msg_1", "first"),
        assistant("msg_2", "a1", input_tokens=500, model_id="m1"),
        user("msg_3", "second"),
        assistant("msg_4", "a2", input_tokens=600, cache_read=0, model_id="m2"),
    ]
    info = context_usage(SESSION, 4, messages)
    assert [s.delta for s in info.steps] == [500, 600]
    assert info.cache.misses == 0
