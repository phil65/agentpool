"""Model inference from string identifiers."""

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ImportString
from pydantic_ai.models import infer_model as infer_model_


if TYPE_CHECKING:
    from pydantic_ai.models import Model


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
    # pydantic-ai v2 renamed google-gla -> google and google-vertex -> google-cloud
    if model.startswith(("gemini:", "google-gla:")):
        model = "google:" + model.split(":", maxsplit=1)[1]
    elif model.startswith("google-vertex:"):
        model = "google-cloud:" + model.removeprefix("google-vertex:")
    return infer_model_(model)
