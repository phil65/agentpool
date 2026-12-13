"""The models of providers: from models.dev's catalogue, and what a local Ollama has.

`models.dev <https://models.dev>`_ lists the models of all providers with their limits and
prices, so no provider's own API (and key) is needed. Models only an account can see, like
fine-tuned ones, are not in it. :mod:`agentpool.llm.model_catalog` keeps the results.
"""

import asyncio
from datetime import datetime
import os
from typing import TYPE_CHECKING, Any

from agentpool.llm.model_info import ModelInfo, ModelPricing
from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Sequence, Set as AbstractSet

    from agentpool.llm.model_info import Modality


logger = get_logger(__name__)

MODELS_DEV = "models.dev"
"""Names all providers of the catalogue, where a provider is expected."""

OLLAMA = "ollama"

_API_URL = "https://models.dev/api.json"
_HTTP_CACHE_TTL = 24 * 3600
"""Seconds models.dev's catalogue (7 MB) is kept on disk."""

_PROVIDER_NAMES = {
    "amazon-bedrock": "bedrock",
    "cloudflare-workers-ai": "cloudflare",
    "fireworks-ai": "fireworks",
    "google-vertex": "google-cloud",
    "snowflake-cortex": "snowflake",
    "togetherai": "together",
}
"""pydantic-ai's names of providers models.dev names differently."""

_FORMER_NAMES = {
    "copilot": "github-copilot",
    "gemini": "google",
    "google-gla": "google",
    "grok": "xai",
    "novita": "novita-ai",
    "vercel-gateway": "vercel",
}
"""Names providers had here before, in configs (``model_providers``) and model IDs."""

_MODALITIES: dict[str, Modality] = {
    "text": "text",
    "image": "image",
    "audio": "audio",
    "video": "video",
    "pdf": "file",
    "file": "file",
}


def provider_name(name: str) -> str:
    """pydantic-ai's name of a provider, given by any name it has or had."""
    name = _FORMER_NAMES.get(name, name)
    return _PROVIDER_NAMES.get(name, name)


async def fetch_models(providers: Sequence[str]) -> list[ModelInfo]:
    """The models of ``providers`` that answer prompts (no embedding models).

    A source that can't be reached is logged and has no models.

    Args:
        providers: Provider names, or ``"models.dev"`` for all it lists
    """
    sources = []
    if from_catalogue := {provider_name(p) for p in providers} - {OLLAMA}:
        sources.append(_models_dev(from_catalogue))
    if OLLAMA in providers:
        sources.append(_ollama())
    models: list[ModelInfo] = []
    for result in await asyncio.gather(*sources, return_exceptions=True):
        if isinstance(result, list):
            models += [model for model in result if not model.is_embedding]
        elif isinstance(result, Exception):
            logger.warning("Failed to fetch models", error=str(result) or type(result).__name__)
        else:
            raise result
    return models


async def _models_dev(providers: AbstractSet[str]) -> list[ModelInfo]:
    from anyenv import get_json

    data = await get_json(_API_URL, cache=True, cache_ttl=_HTTP_CACHE_TTL, return_type=dict)
    # All of them are some 10k models, a few hundred ms to read: not on the event loop
    models = await asyncio.to_thread(parse_models_dev, data, providers)
    if missing := providers - {MODELS_DEV} - {m.provider for m in models}:
        logger.warning("No models known of these providers", providers=sorted(missing))
    return models


def parse_models_dev(data: dict[str, Any], providers: AbstractSet[str]) -> list[ModelInfo]:
    """The models of ``providers`` in models.dev's ``api.json``."""
    models: list[ModelInfo] = []
    for provider_id, provider in data.items():
        for model_id, model in provider.get("models", {}).items():
            try:
                name = _provider_of(provider_id, model_id, model)
                if name and (MODELS_DEV in providers or name in providers):
                    models.append(_parse_models_dev_model(model_id, model, name))
            except (ValueError, TypeError, AttributeError) as exc:
                logger.warning(
                    "Unreadable model", provider=provider_id, model=model_id, error=str(exc)
                )
    return models


def _provider_of(provider_id: str, model_id: str, data: dict[str, Any]) -> str | None:
    """pydantic-ai's provider that can call a model, None if there is none.

    Some providers serve models with several APIs, of which pydantic-ai's provider speaks
    one. models.dev names the AI SDK package of a model that needs another one.
    """
    package = (data.get("provider") or {}).get("npm")
    match provider_id, package:
        case "amazon-bedrock", "@ai-sdk/amazon-bedrock/mantle":
            return "bedrock-mantle" if model_id.startswith("openai.") else None
        case "azure", "@ai-sdk/anthropic":
            return None
        case "google-vertex", str() if package != "@ai-sdk/google-vertex":
            return None  # Claude, Mistral and open models: not with Gemini's API
        case _:
            return provider_name(provider_id)


def _parse_models_dev_model(model_id: str, data: dict[str, Any], provider: str) -> ModelInfo:
    modalities = data.get("modalities") or {}
    limit = data.get("limit") or {}
    released = data.get("release_date")
    return ModelInfo(
        id=model_id,
        name=data.get("name") or model_id,
        provider=provider,
        description=data.get("description"),
        pricing=_pricing(cost) if (cost := data.get("cost")) else None,
        context_window=limit.get("context") or None,
        max_output_tokens=limit.get("output") or None,
        is_deprecated=data.get("status") == "deprecated",
        is_embedding="embed" in model_id.lower(),
        input_modalities=_modalities(modalities.get("input")),
        output_modalities=_modalities(modalities.get("output")),
        created_at=_release_date(released) if released else None,
    )


def _pricing(cost: dict[str, Any]) -> ModelPricing:
    def per_token(key: str) -> float | None:
        price = cost.get(key)
        return price / 1_000_000 if price is not None else None

    return ModelPricing(
        prompt=per_token("input"),
        completion=per_token("output"),
        input_cache_read=per_token("cache_read"),
        input_cache_write=per_token("cache_write"),
    )


def _modalities(names: Sequence[str] | None) -> set[Modality]:
    return {_MODALITIES[name] for name in names or () if name in _MODALITIES} or {"text"}


def _release_date(date: str) -> datetime | None:
    """``2026-09-22``, or only its year or month."""
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(date, fmt)
        except ValueError:
            continue
    return None


async def _ollama() -> list[ModelInfo]:
    """The models pulled on the Ollama server (``OLLAMA_BASE_URL``, else the local one)."""
    import anyenv

    url = os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
    url = url.rstrip("/").removesuffix("/v1")  # pydantic-ai's has the OpenAI API's path

    async def details(name: str) -> ModelInfo:
        body = {"model": name}
        shown = await anyenv.post_json(f"{url}/api/show", json_data=body, return_type=dict)
        capabilities = shown.get("capabilities") or []
        info = shown.get("model_info") or {}
        windows = [v for key, v in info.items() if key.endswith(".context_length")]
        return ModelInfo(
            id=name,
            name=name,
            provider=OLLAMA,
            owned_by=(shown.get("details") or {}).get("family"),
            context_window=windows[0] if windows else None,
            is_embedding="embedding" in capabilities and "completion" not in capabilities,
            input_modalities={"text", "image"} if "vision" in capabilities else {"text"},
        )

    listed = await anyenv.get_json(f"{url}/api/tags", return_type=dict)
    return list(await asyncio.gather(*(details(m["name"]) for m in listed.get("models") or [])))
