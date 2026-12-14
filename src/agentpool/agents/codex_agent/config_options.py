"""Config options of the Codex agent."""

from typing import TYPE_CHECKING, Any, cast

from agentpool.agents.modes import ConfigOption, ModeInfo, ModelOption


if TYPE_CHECKING:
    from codexed import ModeKind, Personality, SandboxMode
    from codexed.models.v2_protocol import ReasoningEffortOption as CodexEffortOption

    from agentpool.agents.codex_agent.codex_agent import CodexAgent
    from agentpool.models.codex_agents import ApprovalPolicy

    type AnyCodexAgent = CodexAgent[Any, Any]


class ApprovalPolicyOption(ConfigOption["AnyCodexAgent"]):
    """When Codex asks before running tools."""

    id = "mode"
    name = "Tool Approval"
    category = "mode"

    async def choices(self, agent: AnyCodexAgent) -> list[ModeInfo]:
        from agentpool.agents.codex_agent.static_info import POLICY_MODES

        return POLICY_MODES

    def current(self, agent: AnyCodexAgent) -> str:
        return agent._approval_policy

    async def _apply(self, agent: AnyCodexAgent, value: str) -> None:
        agent._approval_policy = cast("ApprovalPolicy", value)


class CollaborationModeOption(ConfigOption["AnyCodexAgent"]):
    """Whether Codex does the work or plans it first (apart from what it may run)."""

    id = "collaboration_mode"
    name = "Collaboration Mode"
    category = "other"

    async def choices(self, agent: AnyCodexAgent) -> list[ModeInfo]:
        from agentpool.agents.codex_agent.static_info import COLLABORATION_MODES

        return COLLABORATION_MODES

    def current(self, agent: AnyCodexAgent) -> str:
        return agent._collaboration_mode

    async def _apply(self, agent: AnyCodexAgent, value: str) -> None:
        agent._collaboration_mode = cast("ModeKind", value)


def to_effort_mode(option: CodexEffortOption) -> ModeInfo:
    """An effort level as the model advertises it."""
    from agentpool.agents.codex_agent.static_info import EFFORT_MODES

    value = option.reasoning_effort
    known = next((mode for mode in EFFORT_MODES if mode.value == value), None)
    name = known.name if known is not None else f"{value.capitalize()} Effort"
    return ModeInfo(
        value=value, name=name, description=option.description, category_id="thought_level"
    )


class ReasoningEffortOption(ConfigOption["AnyCodexAgent"]):
    """Reasoning effort, with the levels of the selected model."""

    id = "thought_level"
    name = "Reasoning Effort"
    category = "thought_level"

    async def choices(self, agent: AnyCodexAgent) -> list[ModeInfo]:
        from agentpool.agents.codex_agent.static_info import EFFORT_MODES

        await agent._load_models()
        if (model := agent._model_info()) is None:
            return EFFORT_MODES
        return [to_effort_mode(option) for option in model.supported_reasoning_efforts]

    def current(self, agent: AnyCodexAgent) -> str:
        if (effort := agent._current_effort) is not None:
            return effort
        model = agent._model_info()
        return model.default_reasoning_effort if model is not None else "medium"

    async def _apply(self, agent: AnyCodexAgent, value: str) -> None:
        agent._current_effort = value


class SandboxOption(ConfigOption["AnyCodexAgent"]):
    """File system access of the sandbox."""

    id = "sandbox"
    name = "Sandbox Mode"
    category = "other"

    async def choices(self, agent: AnyCodexAgent) -> list[ModeInfo]:
        from agentpool.agents.codex_agent.static_info import SANDBOX_MODES

        return SANDBOX_MODES

    def current(self, agent: AnyCodexAgent) -> str:
        return agent._current_sandbox or "workspace-write"

    async def _apply(self, agent: AnyCodexAgent, value: str) -> None:
        agent._current_sandbox = cast("SandboxMode", value)


class PersonalityOption(ConfigOption["AnyCodexAgent"]):
    """Personality preset, offered for the models that have one."""

    id = "personality"
    name = "Personality"
    category = "other"

    async def choices(self, agent: AnyCodexAgent) -> list[ModeInfo]:
        from agentpool.agents.codex_agent.static_info import PERSONALITY_MODES

        await agent._load_models()
        model = agent._model_info()
        return PERSONALITY_MODES if model is None or model.supports_personality else []

    def current(self, agent: AnyCodexAgent) -> str:
        return agent._current_personality or "none"

    async def _apply(self, agent: AnyCodexAgent, value: str) -> None:
        agent._current_personality = cast("Personality", value)


class CodexModelOption(ModelOption["AnyCodexAgent"]):
    """Model selection; Codex accepts models outside its list."""

    async def _apply(self, agent: AnyCodexAgent, value: str) -> None:
        agent._current_model = value
        await agent._load_models()
        # An effort the new model lacks would fail its turns: take the model's own
        if (effort := agent._current_effort) is None or (model := agent._model_info()) is None:
            return
        levels = [option.reasoning_effort for option in model.supported_reasoning_efforts]
        if effort not in levels:
            agent._current_effort = model.default_reasoning_effort
            await agent.update_state(
                config_id=ReasoningEffortOption.id, value_id=model.default_reasoning_effort
            )


CONFIG_OPTIONS: tuple[ConfigOption[AnyCodexAgent], ...] = (
    ApprovalPolicyOption(),
    CollaborationModeOption(),
    ReasoningEffortOption(),
    SandboxOption(),
    PersonalityOption(),
    CodexModelOption(),
)
"""Options of every Codex agent, in display order."""
