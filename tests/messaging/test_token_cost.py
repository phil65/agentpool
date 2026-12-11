"""``TokenCost.from_usage``: the tokonomics fallback for models genai-prices doesn't know."""

from typing import Any

from pydantic_ai import RunUsage
import pytest

from agentpool.messaging import messages
from agentpool.messaging.messages import TokenCost


PRICES = {
    "input_cost_per_token": 1e-6,
    "output_cost_per_token": 2e-6,
    "cache_read_input_token_cost": 1e-7,
    "cache_creation_input_token_cost": 1.25e-6,
}


@pytest.fixture
def litellm_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """genai-prices has no price for the model; LiteLLM's (via tokonomics) has ``PRICES``."""
    import tokonomics.core

    def unknown(*args: Any, **kwargs: Any) -> Any:
        raise LookupError("Unknown model")

    async def model_costs(model: str, **kwargs: Any) -> dict[str, float]:
        return PRICES

    monkeypatch.setattr(messages, "calc_price", unknown)
    monkeypatch.setattr(tokonomics.core, "get_model_costs", model_costs)


@pytest.mark.usefixtures("litellm_only")
async def test_fallback_bills_cached_input_at_the_cache_prices() -> None:
    usage = RunUsage(
        input_tokens=1000, cache_read_tokens=800, cache_write_tokens=100, output_tokens=10
    )
    cost = await TokenCost.from_usage(usage, "someprovider:new-model")
    assert cost is not None
    expected = 100 * 1e-6 + 800 * 1e-7 + 100 * 1.25e-6 + 10 * 2e-6
    assert float(cost.total_cost) == pytest.approx(expected)


@pytest.mark.usefixtures("litellm_only")
async def test_fallback_without_cache_tokens() -> None:
    cost = await TokenCost.from_usage(RunUsage(input_tokens=100, output_tokens=10), "x:new")
    assert cost is not None
    assert float(cost.total_cost) == pytest.approx(100 * 1e-6 + 10 * 2e-6)
