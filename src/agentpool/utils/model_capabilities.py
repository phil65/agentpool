"""Model capability utilities."""

import functools


async def supports_vision(model_name: str | None) -> bool:
    """Whether a model takes images.

    Args:
        model_name: Model with its provider (``openai:gpt-6``) or without. If that provider
            doesn't list it (any more), or none is given, what any provider says counts.
    """
    from agentpool.llm.discovery import MODELS_DEV, OLLAMA
    from agentpool.llm.model_catalog import discover_models, find_model

    if not model_name:
        return False
    provider, separator, model_id = model_name.partition(":")
    models = await discover_models([OLLAMA if provider == OLLAMA else MODELS_DEV])
    if separator and (model := find_model(models, model_name)) is not None:
        return "image" in model.input_modalities
    names = {model_name, model_id}
    return any(m.id in names and "image" in m.input_modalities for m in models)


@functools.lru_cache(maxsize=512)
def context_window_of(model_name: str) -> int | None:
    """Context window of a model in tokens, from the bundled price data (no network).

    ``model_name`` as pydantic-ai names models (``openai:gpt-4o``) or bare
    (``claude-sonnet-4-5-20250929``). Dated and aliased names match their model. None
    when the data doesn't know the model or its window.
    """
    from genai_prices import data_snapshot

    provider_id, _, model_ref = model_name.rpartition(":")
    snapshot = data_snapshot.get_snapshot()
    for provider in (provider_id or None, None):
        try:
            _, model = snapshot.find_provider_model(model_ref, None, provider, None)
        except LookupError:
            continue
        return model.context_window
    return None
