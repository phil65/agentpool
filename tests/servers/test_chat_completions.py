"""`/v1/chat/completions` takes what OpenAI clients send (roles, content parts, options)."""

import base64
import json
from typing import TYPE_CHECKING, Any

from httpx2 import ASGITransport, AsyncClient
from pydantic import BaseModel
from pydantic_ai import BinaryContent, ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentPool
from agentpool.models.manifest import AgentsManifest
from agentpool_server.openai_api_server.server import OpenAIAPIServer


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 16).decode()
ASSISTANT = {"role": "assistant", "content": "x"}
FILE_BY_ID = {"type": "file", "file": {"file_id": "x"}}
PDF = base64.b64encode(b"%PDF-1.4 test").decode()


class Recorder:
    """A model that records what it was sent and answers "ok"."""

    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    def _record(self, messages: list[ModelMessage]) -> None:
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        self.requests.append(last)

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self._record(messages)
        return ModelResponse(parts=[TextPart("ok")])

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        self._record(messages)
        yield "ok"

    def model(self) -> FunctionModel:
        return FunctionModel(self.respond, stream_function=self.stream)


@pytest.fixture
async def served() -> AsyncIterator[tuple[OpenAIAPIServer, Recorder]]:
    recorder = Recorder()
    async with AgentPool(AgentsManifest.model_validate({})) as pool:
        await pool.add_agent(Agent(name="helper", model=recorder.model()))
        yield OpenAIAPIServer(pool), recorder


def client_for(server: OpenAIAPIServer) -> AsyncClient:
    transport = ASGITransport(app=server.app, raise_app_exceptions=False)
    return AsyncClient(transport=transport, base_url="http://localhost:8000")


def sse_data(text: str) -> list[str]:
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


def _prompt_content(request: ModelRequest) -> list[Any]:
    contents: list[Any] = []
    for part in request.parts:
        match part.part_kind:
            case "user-prompt":
                content = part.content
                contents.extend([content] if isinstance(content, str) else content)
            case _:
                pass
    return contents


async def test_an_openai_sdk_request_is_accepted(served: tuple[OpenAIAPIServer, Recorder]) -> None:
    """Fields the server doesn't use are ignored; ``developer`` messages are instructions."""
    server, recorder = served
    body = {
        "model": "helper",
        "messages": [
            {"role": "developer", "content": [{"type": "text", "text": "Answer briefly."}]},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "user": "someone",
        "seed": 1,
        "max_completion_tokens": 100,
        "tool_choice": {"type": "function", "function": {"name": "f"}},
        "stream_options": {"include_usage": True},
        "response_format": {"type": "text"},
        "tools": [],
    }
    async with client_for(server) as client:
        response = await client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "ok"
    request = recorder.requests[-1]
    assert "hi" in _prompt_content(request)
    assert "Answer briefly." in (request.instructions or "")


async def test_images_and_files_of_the_prompt_reach_the_model(
    served: tuple[OpenAIAPIServer, Recorder],
) -> None:
    server, recorder = served
    content = [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
        {"type": "file", "file": {"file_data": f"data:application/pdf;base64,{PDF}"}},
        {"type": "file", "file": {"file_data": PDF, "filename": "doc.pdf"}},
    ]
    body = {"model": "helper", "messages": [{"role": "user", "content": content}]}
    async with client_for(server) as client:
        response = await client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    binaries = [c for c in _prompt_content(recorder.requests[-1]) if isinstance(c, BinaryContent)]
    assert [b.media_type for b in binaries] == ["image/png", "application/pdf", "application/pdf"]
    assert binaries[1].data == base64.b64decode(PDF)


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"n": 2}, "n"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
        (
            {"messages": [{"role": "user", "content": [FILE_BY_ID]}]},
            "messages",
        ),
        ({"messages": [{"role": "user", "content": "hi"}, ASSISTANT]}, "messages"),
    ],
)
async def test_options_that_change_the_answer_are_rejected(
    served: tuple[OpenAIAPIServer, Recorder], extra: dict[str, Any], param: str
) -> None:
    server, _ = served
    body = {"model": "helper", "messages": [{"role": "user", "content": "hi"}], **extra}
    async with client_for(server) as client:
        response = await client.post("/v1/chat/completions", json=body)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == param


async def test_a_stream_ends_with_usage_when_asked(
    served: tuple[OpenAIAPIServer, Recorder],
) -> None:
    server, _ = served
    body = {
        "model": "helper",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with client_for(server) as client:
        response = await client.post("/v1/chat/completions", json=body)
    data = sse_data(response.text)
    assert data[-1] == "[DONE]"
    chunks = [json.loads(d) for d in data[:-1]]
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["total_tokens"] > 0


async def test_a_failing_stream_ends_with_an_error_object() -> None:
    def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("model exploded")

    async def broken_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError("model exploded")
        yield ""  # An async generator

    async with AgentPool(AgentsManifest.model_validate({})) as pool:
        agent = Agent(name="broken", model=FunctionModel(broken, stream_function=broken_stream))
        await pool.add_agent(agent)
        body = {"model": "broken", "messages": [{"role": "user", "content": "hi"}], "stream": True}
        async with client_for(OpenAIAPIServer(pool)) as client:
            response = await client.post("/v1/chat/completions", json=body)
    chunks = [json.loads(d) for d in sse_data(response.text)]
    assert "model exploded" in chunks[-1]["error"]["message"]
    finished = [c for c in chunks if c.get("choices") and c["choices"][0]["finish_reason"]]
    assert not finished


async def test_a_structured_answer_is_sent_as_json() -> None:
    class City(BaseModel):
        name: str

    agent = Agent(
        name="city", model=TestModel(custom_output_args={"name": "Rome"}), output_type=City
    )
    chat = {"model": "city", "messages": [{"role": "user", "content": "Where?"}]}
    responses = {"model": "city", "input": "Where?"}
    async with AgentPool(AgentsManifest.model_validate({})) as pool:
        await pool.add_agent(agent)
        async with client_for(OpenAIAPIServer(pool)) as client:
            plain = (await client.post("/v1/chat/completions", json=chat)).json()
            streamed_chat = await client.post("/v1/chat/completions", json={**chat, "stream": True})
            plain_response = (await client.post("/v1/responses", json=responses)).json()
            streamed_response = await client.post(
                "/v1/responses", json={**responses, "stream": True}
            )
    assert json.loads(plain["choices"][0]["message"]["content"]) == {"name": "Rome"}
    chunks = [json.loads(d) for d in sse_data(streamed_chat.text) if d != "[DONE]"]
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert json.loads(streamed) == {"name": "Rome"}
    assert plain_response["status"] == "completed"
    assert json.loads(plain_response["output"][0]["content"][0]["text"]) == {"name": "Rome"}
    events = [json.loads(d) for d in sse_data(streamed_response.text)]
    deltas = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert json.loads(deltas) == {"name": "Rome"}


async def test_chat_requests_get_knowledge_even_with_client_history(tmp_path: Path) -> None:
    from agentpool_config.knowledge import Knowledge

    path = tmp_path / "facts.txt"
    path.write_text("BANANA")
    recorder = Recorder()
    async with AgentPool(AgentsManifest.model_validate({})) as pool:
        agent = Agent(name="helper", model=recorder.model(), knowledge=Knowledge(paths=[str(path)]))
        await pool.add_agent(agent)
        path.unlink()
        async with client_for(OpenAIAPIServer(pool)) as client:
            prior = [{"role": "user", "content": "earlier"}, ASSISTANT]
            for history in ([], prior):
                messages = [*history, {"role": "user", "content": "hi"}]
                body = {"model": "helper", "messages": messages}
                response = await client.post("/v1/chat/completions", json=body)
                assert response.status_code == 200, response.text
    assert [str(_prompt_content(r)).count("BANANA") for r in recorder.requests] == [1, 1]
