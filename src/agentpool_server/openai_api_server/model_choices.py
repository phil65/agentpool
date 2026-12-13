"""The served agent's model choices: what `/v1/models` lists and what `model` may name."""

import asyncio
from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, Any

from agentpool.llm.discovery import current_model_id
from agentpool.log import get_logger


if TYPE_CHECKING:
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.llm.model_info import ModelInfo


logger = get_logger(__name__)

CACHE_TTL = 300.0
"""Seconds a discovered model list is reused (discovery can be a network request)."""


class UnknownModelError(ValueError):
    """A request named a model that isn't one of the served agent's choices."""

    def __init__(self, model: str, agent_name: str) -> None:
        self.model = model
        super().__init__(
            f"Model {model!r} is not available for agent {agent_name!r}: "
            "GET /v1/models lists the choices"
        )


@dataclass(frozen=True)
class ModelChoice:
    """One selectable model."""

    id: str
    """The id clients send as ``model`` (provider-qualified, e.g. ``openai:gpt-5``)."""

    target: str
    """What the agent's model is set to for it."""

    description: str | None = None
    owned_by: str = "agentpool"


@dataclass(frozen=True)
class _Discovered:
    choices: dict[str, ModelChoice]
    fetched_at: float


class ModelChoices:
    """The models a served agent offers, discovered once and cached.

    The agent's own name always works and means its configured model. Its configured
    model is always a choice, even when discovery doesn't list it (test or fallback
    models, custom ids).
    """

    def __init__(self, agent: BaseAgent[Any, Any]) -> None:
        """Offer the models of ``agent``.

        Args:
            agent: The served agent
        """
        self.agent = agent
        self.configured_model = agent.model_name
        """The agent's model at startup: what its name and an omitted ``model`` mean."""
        self._discovered: _Discovered | None = None
        self._lock = asyncio.Lock()

    async def all(self) -> list[ModelChoice]:
        """The agent itself (its configured model), then its model choices."""
        own = ModelChoice(
            id=self.agent.name,
            target=self.configured_model or "",
            description=self.agent.description or f"Agent {self.agent.name!r}",
        )
        choices = await self._choices()
        return [own, *(c for c in choices.values() if c.id != own.id)]

    async def resolve(self, model: str | None) -> str | None:
        """The model to run a turn with: None for the configured one.

        Args:
            model: The request's ``model`` (None, or the agent's name: its configured model)

        Raises:
            UnknownModelError: ``model`` is not one of the choices
        """
        if model is None or model == self.agent.name:
            return None
        choices = await self._choices()
        choice = choices.get(model) or choices.get(current_model_id(model))
        if choice is None:
            raise UnknownModelError(model, self.agent.name)
        return None if choice.target == self.configured_model else choice.target

    async def _choices(self) -> dict[str, ModelChoice]:
        cached = self._discovered
        if cached is not None and time.monotonic() - cached.fetched_at < CACHE_TTL:
            return cached.choices
        async with self._lock:
            cached = self._discovered
            if cached is not None and time.monotonic() - cached.fetched_at < CACHE_TTL:
                return cached.choices
            discovered = _Discovered(await self._discover(), time.monotonic())
            self._discovered = discovered
            return discovered.choices

    async def _discover(self) -> dict[str, ModelChoice]:
        try:
            models = await self.agent.get_available_models() or []
        except Exception:
            logger.warning("Model discovery failed", agent=self.agent.name, exc_info=True)
            models = []
        choices: dict[str, ModelChoice] = {}
        for model in models:
            if model.is_embedding:
                continue
            choice = _choice(model)
            choices.setdefault(choice.id, choice)
        if (configured := self.configured_model) and configured not in {
            c.target for c in choices.values()
        }:
            choices[configured] = ModelChoice(id=configured, target=configured)
        return choices


def _choice(model: ModelInfo) -> ModelChoice:
    target = model.pydantic_ai_id
    return ModelChoice(
        id=target,
        target=target,
        description=model.description or model.name,
        owned_by=model.owned_by or model.provider,
    )
