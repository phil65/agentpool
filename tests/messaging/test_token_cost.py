"""What runs cost: genai-prices' prices, and no cost where the price isn't known."""

from decimal import Decimal
from typing import TYPE_CHECKING, Any

from genai_prices import UpdatePrices, calc_price
from pydantic_ai import (
    Agent as PydanticAgent,
    ModelResponse,
    RequestUsage,
    RunUsage,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent, AgentPool, AgentsManifest, Team, TeamRun
from agentpool.messaging import ChatMessage, MessageHistory, TokenCost
from agentpool.utils import pricing


if TYPE_CHECKING:
    from pathlib import Path

    from pydantic_ai import ModelMessage


USAGE = RunUsage(input_tokens=10_000, cache_read_tokens=8_000, output_tokens=100)


def _price(provider: str, model: str) -> Decimal:
    return calc_price(USAGE, model_ref=model, provider_id=provider).total_price


SONNET = ("anthropic", "claude-sonnet-4-5")
ROUTED = "anthropic/claude-sonnet-4.5"


@pytest.mark.parametrize(
    ("model", "provider", "priced_as"),
    [
        ("claude-sonnet-4-5", "anthropic", SONNET),
        ("anthropic:claude-sonnet-4-5", None, SONNET),
        (
            "openrouter:anthropic/claude-sonnet-4.5",
            None,
            ("openrouter", "anthropic/claude-sonnet-4.5"),
        ),
        # pydantic-ai's names for a provider
        ("gemini-2.5-flash", "google-gla", ("google", "gemini-2.5-flash")),
        ("gemini-2.5-flash", "google-cloud", ("google", "gemini-2.5-flash")),
        # No provider: the price of the model's maker
        ("claude-sonnet-4-5", None, SONNET),
        ("anthropic/claude-sonnet-4-5", None, SONNET),
        # A colon of the model's own name
        ("gpt-4o:extended", None, ("openrouter", "openai/gpt-4o:extended")),
        ("openai/gpt-4o:extended", "openrouter", ("openrouter", "openai/gpt-4o:extended")),
    ],
)
def test_the_price_of_a_model(model: str, provider: str | None, priced_as: tuple[str, str]) -> None:
    cost = TokenCost.from_usage(USAGE, model, provider)
    assert cost is not None
    assert cost.total_cost == _price(*priced_as) > 0


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("no-such-model", "openai"),
        ("no-such-model", None),
        ("someprovider:no-such-model", None),
        ("claude-sonnet-4-5", "openai"),  # Not priced like another provider's
        ("", None),
        # Run locally or by a host without known prices: not the maker's
        ("deepseek-r1", "ollama"),
        ("ollama:deepseek-r1", None),
        ("ollama/deepseek-r1", None),
        ("gpt-5", "vllm"),
        ("ft:gpt-4o", None),  # A fine-tuned model costs more than its base
    ],
)
def test_an_unknown_price_is_no_cost_instead_of_zero(model: str, provider: str | None) -> None:
    assert TokenCost.from_usage(USAGE, model, provider) is None


def test_a_long_context_price_is_for_single_requests() -> None:
    """Five requests of 70k tokens aren't one of 350k, which costs twice as much."""
    one = RunUsage(requests=1, input_tokens=70_000, output_tokens=1_000)
    five = RunUsage(requests=5, input_tokens=350_000, output_tokens=5_000)
    single = TokenCost.from_usage(one, "gpt-5.4", "openai")
    cost = TokenCost.from_usage(five, "gpt-5.4", "openai")
    assert single is not None
    assert cost is not None
    assert cost.total_cost == 5 * single.total_cost


def _step(messages: list[ModelMessage], reported: list[float] | None) -> ModelResponse:
    """A tool call, then the answer, each with 150k tokens of input."""
    step = sum(isinstance(message, ModelResponse) for message in messages)
    return ModelResponse(
        parts=[ToolCallPart("look", {})] if step == 0 else [TextPart("done")],
        usage=RequestUsage(input_tokens=150_000, output_tokens=1_000),
        provider_details={"cost": reported[step]} if reported else None,
    )


@pytest.mark.parametrize("reported", [None, [0.25, 0.5]])
async def test_a_run_costs_what_its_requests_cost(reported: list[float] | None) -> None:
    """Reported costs were those of the last request, calculated ones of one big request."""

    def look() -> str:
        return "seen"

    model = FunctionModel(lambda messages, _info: _step(messages, reported), model_name="gpt-5.4")
    result = await PydanticAgent(model, tools=[look]).run("hi")
    message = await ChatMessage.from_run_result(result, response_time=0)
    if reported:
        expected = Decimal("0.75")
    else:
        usage = RequestUsage(input_tokens=150_000, output_tokens=1_000)
        expected = 2 * calc_price(usage, model_ref="gpt-5.4", provider_id="openai").total_price
    assert message.cost_info == TokenCost(total_cost=expected)


def test_local_test_models_cost_nothing() -> None:
    for model in ("test", "function::stream"):
        assert TokenCost.from_usage(USAGE, model) == TokenCost(total_cost=Decimal(0))


def test_a_failing_lookup_does_not_fail_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("bug")

    monkeypatch.setattr("genai_prices.calc_price", broken)
    assert pricing.price_of(USAGE, "claude-sonnet-4-5", "anthropic") is None


def test_the_total_is_of_the_known_costs() -> None:
    costs = [TokenCost(total_cost=Decimal(1)), None, TokenCost(total_cost=Decimal(2))]
    assert TokenCost.total(costs) == TokenCost(total_cost=Decimal(3))
    assert TokenCost.total([None, None]) is None
    assert costs[0] == TokenCost(total_cost=Decimal(1))


def test_tokens_are_those_used_also_without_a_cost() -> None:
    """They used to be estimated from the text for messages without a cost."""
    used = ChatMessage(content="hi", role="assistant", usage=RunUsage(input_tokens=500))
    history = MessageHistory(messages=[used])
    assert history.chat_messages.get_history_tokens() == 500
    assert used.cost_info is None


async def test_a_team_of_models_without_a_price_has_no_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(TokenCost, "from_response", lambda response: None)
    async with AgentPool() as pool:
        agents = [Agent(name=name, model=TestModel()) for name in ("a", "b")]
        for agent in agents:
            await pool.add_agent(agent)
        for team in (Team(agents), TeamRun(agents)):
            message = await team.run("hi")
            assert message.cost_info is None
            assert message.usage.total_tokens > 0


@pytest.mark.parametrize("enabled", [True, False])
async def test_the_pool_keeps_prices_updated_while_it_runs(
    enabled: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(UpdatePrices, "start", lambda self: calls.append("start"))
    monkeypatch.setattr(UpdatePrices, "stop", lambda self: calls.append("stop"))
    async with AgentPool(AgentsManifest(update_prices=enabled)):
        assert calls == (["start"] if enabled else [])
    assert calls == (["start", "stop"] if enabled else [])
