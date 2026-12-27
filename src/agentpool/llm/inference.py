"""Model inference from string identifiers."""

import os
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ImportString
from pydantic_ai.models import infer_model as infer_model_


if TYPE_CHECKING:
    from pydantic_ai.models import Model
    from pydantic_ai.providers import Provider


_APP_URL = "https://github.com/phil65/agentpool"

_OPENAI_COMPATIBLE = "use a model config of `type: openai-compatible` with its base_url"
_REMOVED_PREFIXES = {
    "grok": "use `xai:` (needs pydantic-ai's `xai` extra)",
    "copilot": "use `github-copilot:` (token in GITHUB_COPILOT_API_KEY)",
    "zen": f"{_OPENAI_COMPATIBLE} (https://opencode.ai/zen/v1)",
    "perplexity": f"{_OPENAI_COMPATIBLE} (https://api.perplexity.ai)",
    "lm-studio": f"{_OPENAI_COMPATIBLE} (http://localhost:1234/v1)",
    "input": "no replacement (the human-input model is gone)",
    "remote_model": "no replacement (the remote proxy model is gone)",
    "remote_input": "no replacement (the remote human-input model is gone)",
}
"""Prefixes that used to be resolved here, and what replaces each."""

_RENAMED_PREFIXES = {"gemini": "google", "google-gla": "google", "google-vertex": "google-cloud"}
"""Prefixes pydantic-ai v2 renamed, and their names now."""

ProviderStatus = Literal["ready", "not_set_up", "unsupported"]
"""Whether models of a provider can run: yes, not without its key (or package), or never."""


def provider_status(model: str) -> ProviderStatus:
    """Whether models of ``model``'s provider (``provider:model``) can run here.

    Imports the provider's SDK, so the first check of a provider can take a while.
    """
    from pydantic_ai.providers import infer_provider_class

    try:
        infer_model(model)
    except Exception:  # noqa: BLE001  (each provider has its own for a missing key)
        provider = model.split(":", 1)[0]
        try:
            infer_provider_class(_RENAMED_PREFIXES.get(provider, provider))
        except ValueError:
            return "unsupported"
        except ImportError:
            pass  # Its package is missing
        return "not_set_up"
    return "ready"


def infer_model(model: str | Model) -> Model:
    """Extended infer_model from pydantic-ai with fallback support.

    For fallback models, use comma-separated model names.
    Example: "openai:gpt-4,openai:gpt-3.5-turbo"
    """
    from pydantic_ai.models.fallback import FallbackModel

    # If model is already a Model instance or something else not string
    if not isinstance(model, str):
        return model

    # Check for comma-separated model list (fallback case)
    if "," in model:
        model_names = [name.strip() for name in model.split(",")]
        if len(model_names) <= 1:
            # Shouldn't happen with the comma check, but just to be safe
            return _infer_single_model(model)

        # Create fallback model chain
        default_model = _infer_single_model(model_names[0])
        fallback_models = [_infer_single_model(m) for m in model_names[1:]]
        return FallbackModel(default_model, *fallback_models)

    # Regular single model case
    return _infer_single_model(model)


def _infer_single_model(model: str | Model) -> Model:
    """Extended infer_model from pydantic-ai."""
    if not isinstance(model, str):
        return model

    if replacement := _REMOVED_PREFIXES.get(model.split(":", 1)[0]):
        msg = f"Model prefix {model.split(':', 1)[0]!r} was removed: {replacement}"
        raise ValueError(msg)
    if model.startswith("import:"):

        class Importer(BaseModel):
            model: ImportString[Any]

        imported = Importer(model=model.removeprefix("import:")).model
        return imported() if isinstance(imported, type) else imported  # type: ignore[no-any-return]
    if model == "test":
        from pydantic_ai.models.test import TestModel

        return TestModel()
    if model.startswith("test:"):
        from pydantic_ai.models.test import TestModel

        return TestModel(custom_output_text=model.removeprefix("test:"))
    prefix, sep, name = model.partition(":")
    if sep and prefix in _RENAMED_PREFIXES:
        model = f"{_RENAMED_PREFIXES[prefix]}:{name}"
    return infer_model_(model, _infer_provider) if prefix == "openrouter" else infer_model_(model)


def _infer_provider(name: str) -> Provider[Any]:
    from pydantic_ai.providers import infer_provider

    return openrouter_provider() if name == "openrouter" else infer_provider(name)


def openrouter_provider() -> Provider[Any]:
    """OpenRouter, with the app its activity page names (it says "Unknown" otherwise).

    ``OPENROUTER_APP_URL`` and ``OPENROUTER_APP_TITLE`` name another one.
    """
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    if os.getenv("OPENROUTER_APP_URL"):  # Not our name for an app with its own URL
        return OpenRouterProvider()
    title = os.getenv("OPENROUTER_APP_TITLE") or "agentpool"
    return OpenRouterProvider(app_url=_APP_URL, app_title=title)
