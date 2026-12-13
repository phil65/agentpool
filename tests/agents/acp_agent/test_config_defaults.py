"""ACP nodes: config option defaults, persisted picker values, options before the first prompt.

Issue #82 findings #2 (no model / thought level config, picker changes not kept) and #3
(no options at ``session/new``, a picker change before the first prompt failed).
"""

from typing import TYPE_CHECKING, Any, cast

from aclientp.schema.v2 import (
    BooleanSessionConfigOption,
    InitialConfigOptionBoolean,
    InitialConfigOptionId,
    NewSessionRequest,
    NewSessionResponse,
    ResumeSessionRequest,
    ResumeSessionResponse,
    SelectSessionConfigOption,
    SessionConfigSelectOption,
    SetConfigOptionBooleanRequest,
    SetConfigOptionIdRequest,
    SetSessionConfigOptionResponse,
    is_set,
)
from pydantic import ValidationError
import pytest

from agentpool.agents.acp_agent import ACPAgent
from agentpool.agents.exceptions import UnknownModeError
from agentpool.models.acp_agents import ACPAgentConfig
from agentpool.sessions import Session
from agentpool.storage import StorageManager
from agentpool_storage.memory_provider import MemoryStorageProvider


if TYPE_CHECKING:
    from aclientp.schema.v2 import SessionConfigOption


def _select(config_id: str, category: str | None, values: list[str]) -> SelectSessionConfigOption:
    return SelectSessionConfigOption(
        config_id=config_id,
        name=config_id.title(),
        category=category,
        current_value=values[0],
        options=[SessionConfigSelectOption(value=v, name=v.upper()) for v in values],
    )


def _offered() -> list[SessionConfigOption]:
    """The options the fake agent offers on each session (first value current)."""
    return [
        _select("model", "model", ["sonnet", "opus", "haiku"]),
        _select("effort", "thought_level", ["low", "medium", "high"]),
        _select("mode", "mode", ["ask", "code"]),
        _select("_sandbox", None, ["off", "strict"]),
        BooleanSessionConfigOption(config_id="fast", name="Fast", current_value=False),
    ]


def _offers(option: SessionConfigOption, value: object) -> bool:
    match option:
        case SelectSessionConfigOption():
            return any(
                isinstance(o, SessionConfigSelectOption) and o.value == value
                for o in option.options
            )
        case BooleanSessionConfigOption():
            return isinstance(value, bool)
        case _:
            return False


class FakeAgent:
    """The connection to an ACP agent: records requests, keeps each session's options."""

    def __init__(self, *, takes_initial: bool = True, offered: Any = _offered) -> None:
        self.takes_initial = takes_initial
        self.offered = offered
        self.requests: list[Any] = []
        self.options: dict[str, list[SessionConfigOption]] = {}

    def _open(self, session_id: str, initial: Any) -> list[SessionConfigOption]:
        options = self.offered()
        if self.takes_initial and is_set(initial):  # Ignoring unknown options and values
            values = {o.config_id: o.value for o in initial}
            options = [
                o.model_copy(update={"current_value": values[o.config_id]})
                if o.config_id in values and _offers(o, values[o.config_id])
                else o
                for o in options
            ]
        self.options[session_id] = options
        return options

    async def new_session(self, request: NewSessionRequest) -> NewSessionResponse:
        self.requests.append(request)
        session_id = f"acp-{len(self.options) + 1}"
        options = self._open(session_id, request.config_options)
        return NewSessionResponse(session_id=session_id, config_options=options)

    async def resume_session(self, request: ResumeSessionRequest) -> ResumeSessionResponse:
        self.requests.append(request)
        options = self._open(request.session_id, request.config_options)
        return ResumeSessionResponse(config_options=options)

    async def set_session_config_option(
        self, request: SetConfigOptionIdRequest | SetConfigOptionBooleanRequest
    ) -> SetSessionConfigOptionResponse:
        self.requests.append(request)
        self.options[request.session_id] = [
            o.model_copy(update={"current_value": request.value})
            if o.config_id == request.config_id
            else o
            for o in self.options[request.session_id]
        ]
        return SetSessionConfigOptionResponse(config_options=self.options[request.session_id])

    def sets(self) -> list[tuple[str, str, str | bool]]:
        """The ``session/set_config_option`` requests: (session, option, value)."""
        return [
            (r.session_id, r.config_id, r.value)
            for r in self.requests
            if isinstance(r, SetConfigOptionIdRequest | SetConfigOptionBooleanRequest)
        ]

    def current(self, session_id: str) -> dict[str, str | bool]:
        return {
            o.config_id: o.current_value
            for o in self.options[session_id]
            if isinstance(o, SelectSessionConfigOption | BooleanSessionConfigOption)
        }


def _node(fake: FakeAgent, **config: Any) -> ACPAgent[None]:
    agent = ACPAgent.from_config(ACPAgentConfig(name="node", command="true", **config))
    agent._connection = cast("Any", fake)
    return agent


async def _connect(agent: ACPAgent[None]) -> str:
    """Create the node's own session, as connecting does; returns its ACP session ID."""
    await agent._create_session()
    assert agent._sdk_session_id is not None
    return agent._sdk_session_id


# --- Config ---------------------------------------------------------------------------


def test_config_takes_defaults_by_category_and_options_by_id() -> None:
    config = ACPAgentConfig.model_validate({
        "command": "agy",
        "defaults": {"model": "opus", "thought_level": "high", "model_config": "1m"},
        "config_options": {"_sandbox": "strict", "fast": True},
    })
    assert config.defaults.by_category() == {
        "model": "opus",
        "thought_level": "high",
        "model_config": "1m",
    }
    agent = ACPAgent.from_config(config)
    assert agent._config_defaults.by_category == config.defaults.by_category()
    assert agent._config_defaults.by_id == {"_sandbox": "strict", "fast": True}


def test_config_rejects_unknown_categories() -> None:
    with pytest.raises(ValidationError):
        ACPAgentConfig.model_validate({"command": "agy", "defaults": {"modle": "opus"}})


def test_config_schema_lists_the_categories() -> None:
    schema = ACPAgentConfig.model_json_schema()
    properties = schema["$defs"]["ACPConfigDefaults"]["properties"]
    assert list(properties) == ["mode", "model", "model_config", "speed", "thought_level"]


# --- Defaults on create and resume ----------------------------------------------------


@pytest.mark.parametrize("takes_initial", [True, False])
async def test_defaults_are_applied_to_new_sessions(takes_initial: bool) -> None:
    fake = FakeAgent(takes_initial=takes_initial)
    agent = _node(
        fake,
        defaults={"model": "opus", "thought_level": "high"},
        config_options={"_sandbox": "strict", "fast": True},
    )
    own = await _connect(agent)
    wanted = {"model": "opus", "effort": "high", "mode": "ask", "_sandbox": "strict", "fast": True}
    assert fake.current(own) == wanted
    first = fake.requests[0]
    assert isinstance(first, NewSessionRequest)
    # Before any session, only values by ID can be sent (categories need the options)
    assert first.config_options == [
        InitialConfigOptionId(config_id="_sandbox", value="strict"),
        InitialConfigOptionBoolean(config_id="fast", value=True),
    ]

    session = Session.create("node")
    with agent.use_session(session):
        await agent._create_session()
        child = agent._sdk_session_id
    assert child is not None
    assert fake.current(child) == wanted
    request = next(r for r in reversed(fake.requests) if isinstance(r, NewSessionRequest))
    assert request.config_options == [
        InitialConfigOptionId(config_id="model", value="opus"),
        InitialConfigOptionId(config_id="effort", value="high"),
        InitialConfigOptionId(config_id="_sandbox", value="strict"),
        InitialConfigOptionBoolean(config_id="fast", value=True),
    ]
    # Agents that take initial options need no extra requests for the child
    child_sets = [s for s in fake.sets() if s[0] == child]
    set_later = [(child, c, v) for c, v in wanted.items() if c != "mode"]
    assert child_sets == ([] if takes_initial else set_later)


@pytest.mark.parametrize("takes_initial", [True, False])
async def test_defaults_are_applied_to_resumed_sessions(takes_initial: bool) -> None:
    fake = FakeAgent(takes_initial=takes_initial)
    agent = _node(fake, defaults={"model": "haiku"})
    await _connect(agent)
    session = Session.create("node")
    with agent.use_session(session):
        await agent._load_acp_session("acp-old", replay=False)
    request = next(r for r in fake.requests if isinstance(r, ResumeSessionRequest))
    assert request.config_options == [InitialConfigOptionId(config_id="model", value="haiku")]
    assert fake.current("acp-old")["model"] == "haiku"
    assert session.sdk_session_id == "acp-old"


async def test_ambiguous_category_is_skipped_with_a_warning() -> None:
    def offered() -> list[SessionConfigOption]:
        return [
            _select("model", "model", ["sonnet", "opus"]),
            _select("small_model", "model", ["haiku", "sonnet"]),
        ]

    fake = FakeAgent(offered=offered)
    agent = _node(fake, defaults={"model": "opus"}, config_options={"small_model": "sonnet"})
    own = await _connect(agent)
    assert fake.current(own) == {"model": "sonnet", "small_model": "sonnet"}
    [warning] = agent._config_warnings  # Logged
    assert "options model, small_model all have category 'model'" in warning


async def test_invalid_values_are_skipped_naming_the_valid_ones() -> None:
    fake = FakeAgent()
    agent = _node(
        fake,
        defaults={"model": "gpt-5", "thought_level": "high", "speed": "fast"},
        config_options={"_sandbox": "maybe", "_missing": "x"},
    )
    own = await _connect(agent)
    assert fake.current(own)["model"] == "sonnet"  # The agent's own
    assert fake.current(own)["effort"] == "high"
    assert fake.current(own)["_sandbox"] == "off"
    warnings = sorted(agent._config_warnings)  # Each logged once per agent
    assert warnings == [
        (
            "Config option _missing='x' skipped: the agent has no such option "
            "(options: _sandbox, effort, fast, mode, model)"
        ),
        "Config option _sandbox='maybe' skipped: option '_sandbox' takes off, strict",
        "Default model='gpt-5' skipped: option 'model' takes sonnet, opus, haiku",
        (
            "Default speed='fast' skipped: the agent has no config option of category "
            "'speed' (categories: mode, model, thought_level)"
        ),
    ]


# --- Picker values: kept on the session, stored, winning on resume ----------------------


async def test_picker_change_is_stored_and_wins_over_defaults_on_resume() -> None:
    storage = StorageManager(providers=[MemoryStorageProvider()])
    fake = FakeAgent()
    agent = _node(fake, defaults={"model": "haiku", "thought_level": "low"})
    agent._storage = storage  # Normally the pool's
    await _connect(agent)
    session = Session.create("node", storage=storage)
    await storage.save_session(session.data)
    with agent.use_session(session):
        await agent._create_session()
        acp_id = agent._sdk_session_id
        await agent.set_mode("opus", category_id="model")
    assert acp_id is not None
    assert fake.current(acp_id)["model"] == "opus"
    assert session.overrides.modes == {"model": "opus"}

    # A restart: a new node, the session restored from storage, its ACP session resumed
    stored = await storage.load_session(session.session_id)
    assert stored is not None
    restored = Session.from_session_data(stored.model_copy(update={"sdk_session_id": acp_id}))
    assert restored.overrides.modes == {"model": "opus"}
    fake2 = FakeAgent(takes_initial=False)  # Forgot everything; set after the resume
    agent2 = _node(fake2, defaults={"model": "haiku", "thought_level": "low"})
    await _connect(agent2)
    with agent2.use_session(restored):
        await agent2._load_acp_session(acp_id, replay=False)
        assert agent2.model_name == "opus"
    assert fake2.current(acp_id) == {
        "model": "opus",
        "effort": "low",
        "mode": "ask",
        "_sandbox": "off",
        "fast": False,
    }
    request = next(r for r in fake2.requests if isinstance(r, ResumeSessionRequest))
    assert InitialConfigOptionId(config_id="model", value="opus") in list(request.config_options)


async def test_invalid_picker_value_is_refused() -> None:
    agent = _node(FakeAgent())
    await _connect(agent)
    with agent.use_session(Session.create("node")), pytest.raises(UnknownModeError):
        await agent.set_mode("gpt-5", category_id="model")


# --- Before the session's ACP session exists (#3) --------------------------------------


async def test_options_and_picker_before_the_first_prompt() -> None:
    fake = FakeAgent()
    agent = _node(fake, defaults={"thought_level": "medium"})
    await _connect(agent)
    session = Session.create("node")
    with agent.use_session(session):
        # The node's own session's options, with the values the session will get
        modes = {c.id: c.current_mode_id for c in await agent.get_modes()}
        assert modes == {
            "model": "sonnet",
            "effort": "medium",
            "mode": "ask",
            "_sandbox": "off",
            "fast": "false",
        }
        await agent.set_mode("haiku", category_id="model")
        await agent.set_mode(True, category_id="fast")
        assert agent._sdk_session_id is None  # Kept, nothing sent yet
        assert agent.model_name == "haiku"
        assert {c.id: c.current_mode_id for c in await agent.get_modes()}["fast"] == "true"
        assert [s for s in fake.sets() if s[0] != "acp-1"] == []
        await agent._create_session()  # What the first prompt does
        child = agent._sdk_session_id
    assert child is not None
    assert session.overrides.modes == {"model": "haiku", "fast": "true"}
    assert fake.current(child)["model"] == "haiku"
    assert fake.current(child)["fast"] is True
    assert fake.current(child)["effort"] == "medium"
    request = fake.requests[-1]
    assert isinstance(request, NewSessionRequest)
    assert InitialConfigOptionBoolean(config_id="fast", value=True) in list(request.config_options)
