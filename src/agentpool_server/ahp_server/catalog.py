"""The agents of the pool as AHP shows them: providers, their models, session settings.

An agent is an AHP *provider*. VS Code takes the provider of a session from the scheme of its
URI, so provider IDs are URI schemes (``my_agent`` becomes ``my-agent``). A model's effort
levels go with the model (``configSchema``, chosen in the model picker), the agent's other
settings with the session (``SessionState.config``).

Teams aren't offered: what their members do would need chats of its own.
"""

import asyncio
from dataclasses import dataclass, field
import re
import time
from typing import TYPE_CHECKING, Any

from agentpool.log import get_logger
from agentpool_server.ahp_server.models import (
    AgentInfo,
    ConfigPropertySchema,
    ConfigSchema,
    ModelSelection,
    SessionConfigPropertySchema,
    SessionConfigSchema,
    SessionConfigState,
    SessionModelInfo,
)
from agentpool_server.ahp_server.wire import ProviderNotFoundError


if TYPE_CHECKING:
    from collections.abc import Mapping

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.agents.modes import ModeCategory
    from agentpool.delegation import AgentPool
    from agentpool.llm.model_info import ModelInfo
    from agentpool.sessions import Session


logger = get_logger(__name__)

CACHE_TTL = 300.0
"""Seconds an agent's models and settings are kept."""

EFFORT_CATEGORIES = ("thought_level", "effort")
"""Settings that are a model's effort levels."""

EFFORT_KEY = "reasoningEffort"
"""The model option for it (VS Code's model picker knows this name)."""

CONFIG_PREFIX = "agentpool."
"""Prefix of the agent's settings: VS Code gives names such as ``mode`` a meaning of its own."""


def provider_id(name: str) -> str:
    """An agent's name as a URI scheme."""
    scheme = re.sub(r"[^a-z0-9+.-]", "-", name.lower())
    return scheme if scheme[:1].isalpha() and scheme.isascii() else f"agent-{scheme}"


@dataclass(frozen=True)
class AgentOptions:
    """What can be chosen for an agent."""

    models: tuple[SessionModelInfo, ...]
    effort_category: str | None
    """The setting that a model's effort is."""
    settings: tuple[ModeCategory, ...]
    """The other settings."""
    fetched_at: float = field(default_factory=time.monotonic)

    def config(self, current: Mapping[str, Any] | None = None) -> SessionConfigState | None:
        """The session settings, with their values (``current`` before the agent's own)."""
        if not self.settings:
            return None
        properties = {
            f"{CONFIG_PREFIX}{category.id}": SessionConfigPropertySchema(
                type="string",
                title=category.name,
                enum=[str(mode.value) for mode in category.available_modes],
                enum_labels=[mode.name for mode in category.available_modes],
                enum_descriptions=[mode.description for mode in category.available_modes],
                default=str(category.current_mode_id),
                session_mutable=True,
            )
            for category in self.settings
        }
        values = {key: schema.default for key, schema in properties.items()}
        chosen = {k: v for k, v in (current or {}).items() if k in properties}
        schema = SessionConfigSchema(properties=properties)
        return SessionConfigState(schema_=schema, values=values | chosen)


def _model_info(
    agent: BaseAgent[Any, Any], provider: str, info: ModelInfo, effort: ConfigSchema | None
) -> SessionModelInfo:
    return SessionModelInfo(
        id=info.pydantic_ai_id,
        provider=provider,
        name=info.name or info.id,
        max_context_window=info.context_window,
        max_output_tokens=info.max_output_tokens,
        supports_vision="image" in info.input_modalities,
        config_schema=effort,
        vendor=info.provider,
    )


def _effort_schema(category: ModeCategory) -> ConfigSchema:
    levels = category.available_modes
    schema = ConfigPropertySchema(
        type="string",
        title=category.name,
        enum=[str(level.value) for level in levels],
        enum_labels=[level.name for level in levels],
        enum_descriptions=[level.description for level in levels],
        default=str(category.current_mode_id),
    )
    return ConfigSchema(properties={EFFORT_KEY: schema})


class Catalog:
    """The providers of a pool."""

    def __init__(self, pool: AgentPool[Any]) -> None:
        """Offer the agents of ``pool``."""
        self.pool = pool
        self._options: dict[str, AgentOptions] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def providers(self) -> dict[str, BaseAgent[Any, Any]]:
        """The agents by their provider ID, the main one first (clients preselect it)."""
        main = self.pool.main_agent
        agents = [main, *(a for a in self.pool.all_agents.values() if a is not main)]
        providers: dict[str, BaseAgent[Any, Any]] = {}
        for agent in agents:
            base = provider_id(agent.name)
            key, number = base, 2
            while key in providers:
                key, number = f"{base}-{number}", number + 1
            providers[key] = agent
        return providers

    def agent(self, provider: str) -> BaseAgent[Any, Any]:
        """A provider's agent.

        Raises:
            ProviderNotFoundError: There is none
        """
        if (agent := self.providers().get(provider)) is None:
            raise ProviderNotFoundError(f"No agent {provider!r}")
        return agent

    def provider_of(self, agent_name: str) -> str | None:
        """The provider ID of a pool agent (None: there is no such agent)."""
        providers = self.providers().items()
        return next((key for key, agent in providers if agent.name == agent_name), None)

    # --- options -------------------------------------------------------------------------

    async def options(self, provider: str) -> AgentOptions:
        """The models and settings of a provider's agent.

        Raises:
            ProviderNotFoundError: There is no such provider
        """
        agent = self.agent(provider)
        async with self._locks.setdefault(provider, asyncio.Lock()):
            known = self._options.get(provider)
            if known is None or time.monotonic() - known.fetched_at > CACHE_TTL:
                known = self._options[provider] = await self._discover(agent, provider)
            return known

    async def _discover(self, agent: BaseAgent[Any, Any], provider: str) -> AgentOptions:
        try:
            categories = await agent.get_modes()
        except Exception:
            logger.exception("Could not read the agent's settings", agent=agent.name)
            categories = []
        try:
            found = await agent.get_available_models() or []
        except Exception:
            logger.exception("Could not read the agent's models", agent=agent.name)
            found = []
        effort = next((c for c in categories if c.id in EFFORT_CATEGORIES), None)
        schema = _effort_schema(effort) if effort is not None else None
        models = {
            info.pydantic_ai_id: _model_info(agent, provider, info, schema)
            for info in found
            if not info.is_embedding
        }
        # The agent's own first: clients preselect it. Discovery may not list it (a custom
        # or test model), and an agent without models to choose from still needs one
        own = agent.model_name or agent.name
        first = models.pop(own, None) or SessionModelInfo(
            id=own, provider=provider, name=own, config_schema=schema
        )
        settings = [c for c in categories if c is not effort and c.id != "model"]
        return AgentOptions(
            models=(first, *models.values()),
            effort_category=effort.id if effort is not None else None,
            settings=tuple(settings),
        )

    def agent_infos(self) -> list[AgentInfo]:
        """All providers, with the models found so far (at first only each agent's own)."""
        infos: list[AgentInfo] = []
        for provider, agent in self.providers().items():
            own = agent.model_name or agent.name
            known = self._options.get(provider)
            models = [SessionModelInfo(id=own, provider=provider, name=own)]
            infos.append(
                AgentInfo(
                    provider=provider,
                    display_name=agent.display_name,
                    description=agent.description or "",
                    models=models if known is None else list(known.models),
                )
            )
        return infos

    # --- applying choices ----------------------------------------------------------------

    async def select_model(
        self, agent: BaseAgent[Any, Any], session: Session | None, selection: ModelSelection
    ) -> None:
        """Use a model (and its effort) from now on: for ``session``, else for the agent.

        Raises:
            ValueError: The agent has no such model or effort
        """
        provider = self.provider_of(agent.name)
        assert provider is not None
        options = await self.options(provider)
        if selection.id not in {model.id for model in options.models}:
            raise ValueError(f"{agent.name} has no model {selection.id!r}")
        own = selection.id == (agent.model_name or agent.name)
        if session is not None:
            override = None if own else selection.id
            if session.overrides.model != override:
                update = {"model": override}
                session.overrides = session.overrides.model_copy(update=update)
                await agent._save_session_overrides(session)  # Kept across a restart
        elif not own:
            await agent.set_model(selection.id)
        effort = (selection.config or {}).get(EFFORT_KEY)
        if options.effort_category is not None and isinstance(effort, str):
            with agent.use_session(session):
                await agent.set_mode(effort, category_id=options.effort_category)

    async def apply_settings(
        self, agent: BaseAgent[Any, Any], session: Session | None, values: Mapping[str, Any]
    ) -> None:
        """Change settings of the agent: for ``session``, else for all its sessions.

        Settings of others (VS Code sends its own along) are skipped.

        Raises:
            ValueError: The agent doesn't take a value
        """
        provider = self.provider_of(agent.name)
        assert provider is not None
        known = {f"{CONFIG_PREFIX}{c.id}": c for c in (await self.options(provider)).settings}
        with agent.use_session(session):
            for key, value in values.items():
                if (category := known.get(key)) is None:
                    continue
                mode = next((m for m in category.available_modes if str(m.value) == value), None)
                if mode is None:
                    raise ValueError(f"{category.name} can't be {value!r}")
                await agent.set_mode(mode.value, category_id=category.id)
