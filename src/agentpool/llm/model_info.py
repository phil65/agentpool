"""What is known about a model: its name, provider, limits and prices."""

from dataclasses import dataclass, field
from datetime import datetime  # noqa: TC003
from typing import Any, Literal


Modality = Literal["text", "image", "audio", "video", "file"]


@dataclass
class ModelPricing:
    """List prices of a model, in USD per token.

    For display. What runs cost is calculated by :mod:`agentpool.utils.pricing`.
    """

    prompt: float | None = None
    """Input tokens."""
    completion: float | None = None
    """Output tokens."""
    input_cache_read: float | None = None
    """Input tokens read from the prompt cache."""
    input_cache_write: float | None = None
    """Input tokens written to the prompt cache."""


@dataclass
class ModelInfo:
    """A model an agent can use."""

    id: str
    """Identifier of the model at its provider."""
    name: str
    """Display name."""
    provider: str = ""
    """Provider serving the model, as pydantic-ai names it (``openai``, ``openrouter``)."""
    description: str | None = None
    pricing: ModelPricing | None = None
    owned_by: str | None = None
    """Organization (or model family) the model is from."""
    context_window: int | None = None
    """Most tokens of a request, output included."""
    max_output_tokens: int | None = None
    is_deprecated: bool = False
    is_embedding: bool = False
    """Whether the model creates embeddings instead of answers."""
    input_modalities: set[Modality] = field(default_factory=lambda: {"text"})
    output_modalities: set[Modality] = field(default_factory=lambda: {"text"})
    created_at: datetime | None = None
    """When the model was released."""
    metadata: dict[str, Any] = field(default_factory=dict)
    """Details only some agents' models have."""
    id_override: str | None = None
    """ID to select the model with, for agents with their own (``opus``)."""

    @property
    def pydantic_ai_id(self) -> str:
        """ID to select the model with: ``id_override``, else ``provider:id``."""
        if self.id_override is not None:
            return self.id_override
        return f"{self.provider}:{self.id}" if self.provider else self.id
