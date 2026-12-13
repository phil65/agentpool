"""What a model request costs, from `genai-prices <https://github.com/pydantic/genai-prices>`_."""

import functools
from typing import TYPE_CHECKING

from pydantic_ai import RunUsage

from agentpool.llm.discovery import provider_name
from agentpool.log import get_logger


if TYPE_CHECKING:
    from decimal import Decimal

    from genai_prices.types import ModelPrice


logger = get_logger(__name__)


def price_of(usage: RunUsage, model: str, provider: str | None = None) -> Decimal | None:
    """What ``usage`` of ``model`` costs in USD, or None if its price isn't known.

    Some prices go up for requests with a long context. Usage of several requests is priced
    as that many average ones then; price the requests one by one where they are known.

    Args:
        usage: Tokens used, cached ones included in the input tokens
        model: Model name, also with its provider (``openrouter:google/gemini-3-pro``)
        provider: Provider of the model. Without one (also in ``model``) it is the price of
            the model's maker. Only a provider: not, say, the type of the agent that ran it.
    """
    from genai_prices import calc_price

    provider_id, model_ref = _reference(model, provider)
    try:
        price = calc_price(usage, model_ref=model_ref, provider_id=provider_id)
        if usage.requests > 1 and _has_tiers(price.model_price):
            average = _average_request(usage)
            price = calc_price(average, model_ref=model_ref, provider_id=provider_id)
            return price.total_price * usage.requests
    except LookupError, ValueError:  # Unknown model, or usage that can't be priced
        return None
    except Exception:  # A price must never fail a run
        logger.exception("Failed to calculate a price", model=model, provider=provider)
        return None
    return price.total_price


def _reference(model: str, provider: str | None) -> tuple[str | None, str]:
    """Provider (None: the model's maker) and model name to look a price up by.

    A provider is taken at its word: a model it has no price for is unknown, rather than
    priced like its maker's (local models, or other hosts of open ones).
    """
    if provider:
        return provider_name(provider), model.removeprefix(f"{provider}:")
    for separator in (":", "/"):  # A model's own name can have both (``some/model:free``)
        prefix, found, name = model.partition(separator)
        if found and _is_provider(provider_name(prefix)):
            return provider_name(prefix), name
    return None, model


@functools.lru_cache(maxsize=512)
def _is_provider(name: str) -> bool:
    """Whether pydantic-ai or the price data has a provider called exactly that."""
    from genai_prices.data_snapshot import get_snapshot
    from pydantic_ai.providers import infer_provider_class

    if any(provider.id == name for provider in get_snapshot().providers):
        return True
    try:
        infer_provider_class(name)
    except ValueError:
        return False
    except ImportError:
        pass  # Known, but its package isn't installed
    return True


def _has_tiers(price: ModelPrice) -> bool:
    from genai_prices.types import TieredPrices

    return any(isinstance(value, TieredPrices) for value in vars(price).values())


def _average_request(usage: RunUsage) -> RunUsage:
    requests = usage.requests
    details = {name: count // requests for name, count in usage.details.items()}
    tokens = {
        name: value // requests
        for name, value in vars(usage).items()
        if isinstance(value, int) and name not in {"requests", "tool_calls"}
    }
    return RunUsage(requests=1, details=details, **tokens)
