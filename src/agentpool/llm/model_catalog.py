"""Process-wide cache of the model catalogue native agents pick their models from.

:mod:`agentpool.llm.discovery` reads whole sources (about 10k models for models.dev).
Agents ask for them on hot paths, so each is kept here once, shared by all agents, with
providers and the release-date cut-off (``max_age``) chosen as it is read. A model picker
can leave out old models, and those of providers that can't run here (most of
models.dev's), while a lookup still finds them.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
import time
from typing import TYPE_CHECKING, Literal
import weakref

from agentpool.llm.discovery import MODELS_DEV, OLLAMA, current_model_id, provider_name
from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import timedelta

    from agentpool.llm.inference import ProviderStatus
    from agentpool.llm.model_info import ModelInfo


logger = get_logger(__name__)

type _Source = Literal["models.dev", "ollama"]

CATALOG_TTL_SECONDS = 3600.0
"""How long a fetched catalogue is reused before it is fetched again."""

FAILED_FETCH_TTL_SECONDS = 60.0
"""How long an empty (failed) fetch is remembered before the next caller retries.

Without it every caller retried at once: offline, each one waited for its own
timeout.
"""

OLLAMA_TTL_SECONDS = 60.0
"""How long the list of the local Ollama's models is reused."""


@dataclass(frozen=True, slots=True)
class _Entry:
    models: list[ModelInfo]
    fetched_at: float


_clock = time.monotonic
_cache: dict[_Source, _Entry] = {}
_provider_status: dict[str, ProviderStatus] = {}
"""Whether each provider's models can run, checked again when models.dev is fetched."""
# An asyncio.Lock binds to the loop it first waits in, so locks are per loop.
_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[_Source, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)


async def discover_models(
    providers: Sequence[str],
    max_age: timedelta | None = None,
) -> list[ModelInfo]:
    """Return the models of ``providers``, fetching them at most once per TTL.

    Concurrent callers share one fetch. An empty result (a source that failed has no
    models, e.g. without network) is kept only for ``FAILED_FETCH_TTL_SECONDS``, so a
    later caller retries.

    Args:
        providers: Provider names, or ``"models.dev"`` for all it lists (which a local
            ``"ollama"`` is not part of).
        max_age: Only current models, for a picker: released within this duration (or
            without a release date) and not deprecated. None for all.

    Returns:
        A new list with the discovered models; callers may modify it.
    """
    names = {provider_name(provider) for provider in providers}
    sources: list[_Source] = []
    if names - {OLLAMA}:
        sources.append(MODELS_DEV)
    if OLLAMA in names:
        sources.append(OLLAMA)
    fetched = await asyncio.gather(*(_models_of(source) for source in sources))
    models = [model for found in fetched for model in found]
    if MODELS_DEV not in names:
        models = [model for model in models if model.provider in names]
        if models and (unknown := names - {OLLAMA} - {model.provider for model in models}):
            logger.warning("No models known of these providers", providers=sorted(unknown))
    if max_age is None:
        return models
    cutoff = datetime.now() - max_age
    recent = [m for m in models if m.created_at is None or m.created_at >= cutoff]
    return [m for m in recent if not m.is_deprecated]


async def discover_runnable_models(
    providers: Sequence[str],
    max_age: timedelta | None = None,
) -> list[ModelInfo]:
    """The models of :func:`discover_models` that can run here: their provider has a key.

    Without a key for any provider, those of all providers that are supported.
    """
    models = await discover_models(providers, max_age)
    # A model of each provider not checked yet (checking imports SDKs: not on the loop)
    unchecked = {m.provider: m.pydantic_ai_id for m in models if m.provider}
    unchecked = {p: model for p, model in unchecked.items() if p not in _provider_status}
    if unchecked:
        _provider_status.update(await asyncio.to_thread(_check_providers, unchecked))
    statuses = [(m, _provider_status.get(m.provider, "ready")) for m in models]
    ready = [m for m, status in statuses if status == "ready"]
    return ready or [m for m, status in statuses if status != "unsupported"]


def _check_providers(models: dict[str, str]) -> dict[str, ProviderStatus]:
    """Status of each provider, by a model ID of it."""
    from agentpool.llm.inference import provider_status

    return {provider: provider_status(model) for provider, model in models.items()}


async def _models_of(source: _Source) -> list[ModelInfo]:
    """All models of a source, fetched if those kept are too old."""
    from agentpool.llm import discovery

    if (models := _fresh(source)) is not None:
        return models
    loop_locks = _locks.setdefault(asyncio.get_running_loop(), {})
    async with loop_locks.setdefault(source, asyncio.Lock()):
        if (models := _fresh(source)) is None:  # Else fetched while we waited
            models = await discovery.fetch_models(source)
            _cache[source] = _Entry(models=models, fetched_at=_clock())
            if source == MODELS_DEV:
                _provider_status.clear()
    return models


def find_model(models: Sequence[ModelInfo], name: str) -> ModelInfo | None:
    """The model called ``name``, with its provider (``openai:gpt-5``) or without."""
    wanted = current_model_id(name)
    if (found := next((m for m in models if m.pydantic_ai_id == wanted), None)) is not None:
        return found
    return next((m for m in models if m.id == name), None)


def clear_model_catalog() -> None:
    """Drop all cached catalogues, so the next lookup fetches again."""
    _cache.clear()
    _provider_status.clear()


def _fresh(source: _Source) -> list[ModelInfo] | None:
    entry = _cache.get(source)
    if entry is None:
        return None
    ttl = CATALOG_TTL_SECONDS if entry.models else FAILED_FETCH_TTL_SECONDS
    if source == OLLAMA:  # Changes with every ``ollama pull``
        ttl = min(ttl, OLLAMA_TTL_SECONDS)
    if _clock() - entry.fetched_at > ttl:
        return None
    return entry.models
