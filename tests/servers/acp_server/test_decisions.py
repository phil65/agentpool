"""Decision models over ACP (``_io.github.phil65/decisions/*``)."""

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from aclientp import RequestError
from aclientp.schema import v2
import httpx2
from pydantic_ai.models import infer_model
from pydantic_ai.models.decision import (
    DecisionModel,
    DecisionResponse,
    NoulAnswer,
    ScoreAnswer,
)
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.usage import RequestUsage
import pytest

from agentpool import Agent, AgentPool, AgentsManifest
from agentpool_cli.serve_acp import _decision_model
from agentpool_server.acp_server import decisions
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic_ai.models.decision import DecisionRequest


QUESTIONS = {
    "empty": {"type": "noul", "instructions": "Nobody lives here."},
    "total": {"type": "extract_number", "criteria": {"unit": "USD"}},
}
ANSWER = {
    "model": "liquid/d1.2",
    "answers": {
        "empty": {"type": "noul", "noul": 0.9},
        "total": {"type": "extract_number", "value": 12, "span": [0, 2]},
    },
    "usage": {"input_tokens": 10, "output_tokens": 0, "cost": 0.000001},
}


@pytest.fixture
def openrouter(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[httpx2.Request]]:
    """OpenRouter answering with ``respond``; returns the requests it gets."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")

    def serve(respond: Callable[[httpx2.Request], httpx2.Response]) -> list[httpx2.Request]:
        seen: list[httpx2.Request] = []

        def handle(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return respond(request)

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
        provider = OpenRouterProvider(api_key="sk-test", http_client=client)
        monkeypatch.setattr("agentpool.llm.inference.openrouter_provider", lambda: provider)
        return seen

    return serve


async def test_openrouter_gets_the_request_as_it_is(openrouter: Any) -> None:
    seen = openrouter(lambda _: httpx2.Response(200, json=ANSWER))
    decider = decisions.create_decider("openrouter-decisions:liquid/d1.2")
    params = {"state": "12 houses", "questions": QUESTIONS, "reference_date": "2026-01-01"}
    assert await decider.create({**params, "_meta": {"mine": 1}}) == ANSWER
    assert seen[0].url == "https://openrouter.ai/api/v1/decisions"
    assert seen[0].headers["authorization"] == "Bearer sk-test"
    assert json.loads(seen[0].content) == {**params, "model": "liquid/d1.2"}
    await decider.create({**params, "model": "typesafe/jev-1.14"})
    assert json.loads(seen[1].content)["model"] == "typesafe/jev-1.14"


async def test_openrouter_errors_name_the_accepted_types(openrouter: Any) -> None:
    error = {
        "code": 400,
        "message": "no extract_number",
        "metadata": {"accepted_question_types": ["noul"]},
    }
    openrouter(lambda _: httpx2.Response(400, json={"error": error}))
    decider = decisions.create_decider("openrouter-decisions:liquid/d1.2")
    with pytest.raises(RequestError, match="no extract_number") as info:
        await decider.create({"state": "x", "questions": QUESTIONS})
    assert info.value.code == -32400
    assert info.value.data == {"accepted_question_types": ["noul"]}


async def test_openrouter_models(openrouter: Any) -> None:
    judgments, values = "/api/v1/decisions", "/api/alpha/extractions"
    both = {"id": "liquid/d1.2", "endpoints": [judgments, values], "pricing": {"prompt": "0.5"}}

    def respond(request: httpx2.Request) -> httpx2.Response:
        if "output_modalities" in request.url.params:
            return httpx2.Response(200, json={"data": [both]})
        odd = {"prompt": None, "completion": "inf"}
        extract = {"id": "scaledown/extract", "endpoints": [values], "pricing": odd}
        return httpx2.Response(200, json={"data": [both, extract]})

    openrouter(respond)
    decider = decisions.create_decider("openrouter-decisions:liquid/d1.2")
    models = (await decider.models())["models"]
    assert [(m["id"], m["answers"]) for m in models] == [
        ("liquid/d1.2", ["judgments", "values"]),
        ("scaledown/extract", ["values"]),
    ]
    assert models[0]["pricing"] == {"prompt": 0.5}
    assert "pricing" not in models[1]


class FakeDecisionModel(DecisionModel[Any]):
    """Answers every request alike."""

    asked: DecisionRequest | None = None

    def __init__(self, name: str = "fake-1", *, provider: Any = None) -> None:
        super().__init__()
        self._name = name
        self._provider = provider

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def system(self) -> str:
        return "fake"

    @property
    def client(self) -> Any:
        return None

    async def decide(self, request: DecisionRequest, model_settings: Any) -> DecisionResponse:
        self.asked = request
        score = ScoreAnswer(score=1.5, confidence=0.5, probabilities={1: 0.5, 2: 0.5})
        answers = {"sure": NoulAnswer(noul=0.7), "level": score}
        usage = RequestUsage(input_tokens=5)
        return DecisionResponse(answers=answers, model_name=self._name, usage=usage)


async def test_other_backends_answer_judgments(monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeDecisionModel()
    monkeypatch.setattr("agentpool.llm.infer_model", lambda _: model)
    decider = decisions.create_decider("fake:fake-1")
    questions = {
        "sure": {"type": "predicate", "instructions": "It is."},
        "level": {"type": "score", "criteria": ["a", "b", "c"]},
    }
    result = await decider.create({"state": {"a": 1}, "questions": questions})
    wire = json.loads(json.dumps(result))
    assert wire["model"] == "fake-1"
    assert wire["answers"]["sure"]["noul"] == 0.7
    assert wire["answers"]["level"]["probabilities"] == {"1": 0.5, "2": 0.5}
    assert model.asked is not None
    assert model.asked.state == {"a": 1}

    for wrong in (
        {"questions": {}},
        {"questions": QUESTIONS},  # A value question
        {"questions": questions, "assets": {}},
        {"questions": questions, "model": 1},
    ):
        with pytest.raises(RequestError) as info:
            await decider.create(wrong)
        assert info.value.code == -32602
    with pytest.raises(RequestError):
        await decider.models()


async def test_another_model_has_the_servers_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OpenRouterProvider(api_key="sk-test")
    monkeypatch.setattr("agentpool.llm.infer_model", lambda _: FakeDecisionModel(provider=provider))
    made: list[Any] = []
    init = FakeDecisionModel.__init__

    def record(self: Any, name: str = "fake-1", *, provider: Any = None) -> None:
        made.append((name, provider))
        init(self, name, provider=provider)

    decider = decisions.create_decider("fake:fake-1")
    monkeypatch.setattr(FakeDecisionModel, "__init__", record)
    questions = {"sure": {"type": "noul"}, "level": {"type": "score", "criteria": ["a", "b"]}}
    result = await decider.create({"model": "@cf/acme/clef-2.1", "questions": questions})
    assert result["model"] == "@cf/acme/clef-2.1"
    assert made == [("@cf/acme/clef-2.1", provider)]
    # Names that a web page could reach other things with: Python imports, other URLs
    for name in ("a,import:os", "../../workers", "a/../b", "a//b", "a?b", "a#b", "a%2e", "a\nb"):
        with pytest.raises(RequestError) as info:
            await decider.create({"model": name, "questions": questions})
        assert info.value.code == -32602
    assert len(made) == 1


@pytest.mark.parametrize("name", ["openrouter-decisions:", "liquid"])
def test_a_model_has_to_be_named(name: str) -> None:
    with pytest.raises(ValueError, match="names no model"):
        decisions.create_decider(name)


async def test_a_response_that_is_no_json(openrouter: Any) -> None:
    headers = {"content-type": "application/json"}
    openrouter(lambda _: httpx2.Response(200, content=b"", headers=headers))
    decider = decisions.create_decider("openrouter-decisions:liquid/d1.2")
    with pytest.raises(RequestError) as info:
        await decider.create({"state": "x", "questions": QUESTIONS})
    assert info.value.code == -32603


def test_only_decision_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentpool.llm.infer_model", lambda _: infer_model("test"))
    with pytest.raises(ValueError, match="not a decision model"):
        decisions.create_decider("openai:gpt-6-luna")


def test_the_command_has_one_with_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert _decision_model(None) == decisions.DEFAULT_MODEL
    assert _decision_model("google-decisions:x") == "google-decisions:x"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert _decision_model(None) is None
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        decisions.create_decider(decisions.DEFAULT_MODEL)


async def test_the_provider_is_made_when_needed_and_closed(openrouter: Any) -> None:
    openrouter(lambda _: httpx2.Response(200, json=ANSWER))
    decider = decisions.create_decider(decisions.DEFAULT_MODEL)
    assert isinstance(decider, decisions.OpenRouterDecider)
    async with decider:
        assert decider._provider is None
        await decider.create({"state": "x", "questions": QUESTIONS})
        assert decider._provider is not None
    assert decider._provider is None


async def test_offered_only_with_a_model(openrouter: Any) -> None:
    openrouter(lambda _: httpx2.Response(200, json=ANSWER))
    request = v2.InitializeRequest(
        protocol_version=2, info=v2.Implementation(name="t", version="1")
    )
    async with AgentPool(AgentsManifest()) as pool:
        agent = Agent(name="a", model="test", agent_pool=pool)
        pool.register("a", agent)
        without = AgentPoolACPAgent(conn=AsyncMock(), default_agent=agent)
        response = await without.initialize(request)
        assert decisions.CAPABILITY not in str(v2.to_wire(response))
        with pytest.raises(RequestError):
            await without.ext_method(decisions.CREATE, {"questions": QUESTIONS})

        decider = decisions.create_decider("openrouter-decisions:liquid/d1.2")
        server = AgentPoolACPAgent(conn=AsyncMock(), default_agent=agent, decider=decider)
        wire = v2.to_wire(await server.initialize(request))
        assert wire["capabilities"]["_meta"] == {decisions.CAPABILITY: {"models": {}}}
        params = {"state": "x", "questions": QUESTIONS}
        assert await server.ext_method(decisions.CREATE, params) == ANSWER
