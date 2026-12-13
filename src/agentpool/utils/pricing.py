"""What a model request costs, from `genai-prices <https://github.com/pydantic/genai-prices>`_."""

from typing import TYPE_CHECKING

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Iterator
    from decimal import Decimal

    from genai_prices.data_snapshot import DataSnapshot
    from pydantic_ai import RunUsage


logger = get_logger(__name__)


def price_of(usage: RunUsage, model: str, provider: str | None = None) -> Decimal | None:
    """What ``usage`` of ``model`` costs in USD, or None if its price isn't known.

    Args:
        usage: Tokens used, cached ones included in the input tokens
        model: Model name, also with its provider (``openrouter:google/gemini-3-pro``)
        provider: Provider of the model. A name that isn't one (e.g. an agent's type, for
            agents that don't report a provider) finds the price of the model's maker.
    """
    from genai_prices import calc_price
    from genai_prices.data_snapshot import get_snapshot

    for provider_id, model_ref in _references(get_snapshot(), model, provider):
        try:
            return calc_price(usage, model_ref=model_ref, provider_id=provider_id).total_price
        except LookupError, ValueError:  # Unknown model, or usage that can't be priced
            continue
        except Exception:  # A price must never fail a run
            logger.exception("Failed to calculate a price", model=model, provider=provider)
            return None
    return None


def _references(
    snapshot: DataSnapshot, model: str, provider: str | None
) -> Iterator[tuple[str | None, str]]:
    """Provider and model names to look ``model`` up by.

    A provider in the price data is taken at its word: a model it has no price for is
    unknown, rather than priced like another provider's.
    """
    prefix, separator, name = model.partition(":")
    named = [(prefix, name)] if separator else []
    if provider:  # First: a model's own name can have a colon (``some/model:free``)
        named.insert(0, (provider, model))
    if known := [ref for ref in named if _is_provider(snapshot, ref[0])]:
        yield from known
        return
    model_ref = name or model
    maker, slash, own_name = model_ref.partition("/")
    if slash and _is_provider(snapshot, maker):
        yield maker, own_name
    yield None, model_ref


def _is_provider(snapshot: DataSnapshot, provider_id: str) -> bool:
    try:
        snapshot.find_provider(None, provider_id, None)
    except LookupError:
        return False
    return True
