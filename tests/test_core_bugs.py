"""Messages and tool calls of the core (#72.2, #72.3, #72.9)."""

from decimal import Decimal
from typing import TYPE_CHECKING, cast

from pydantic_ai import ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent
from agentpool.messaging import ChatMessage
from agentpool.messaging.messages import TokenCost


if TYPE_CHECKING:
    from collections.abc import Callable

    from agentpool.messaging.messages import FormatStyle


@pytest.mark.parametrize("style", ["detailed", "markdown"])
def test_formatting_with_costs_shows_tokens_and_cost(style: FormatStyle) -> None:
    """#72.2: the templates read the tokens from the message's usage."""
    message = ChatMessage(
        content="hi", role="assistant", cost_info=TokenCost(total_cost=Decimal("0.001"))
    )
    message.usage.input_tokens = 1200
    message.usage.output_tokens = 34

    text = message.format(style, show_costs=True)

    assert "1,234" in text
    assert "0.001000" in text


@pytest.mark.parametrize("name", ["ctx", "tool_input", "execute_fn", "func", "use_thread"])
async def test_tool_arguments_may_have_any_name(name: str) -> None:
    """#72.3: a tool argument named like a parameter of the wrapper reaches the tool."""
    seen: list[object] = []
    namespace: dict[str, object] = {"seen": seen}
    exec(  # A tool with a parameter of that name
        f"def my_tool({name}: int) -> str:\n"
        f'    """Record the argument."""\n'
        f"    seen.append({name})\n"
        f'    return "done"\n',
        namespace,
    )
    model = TestModel(call_tools=["my_tool"], custom_output_text="ok")
    tool = cast("Callable[..., str]", namespace["my_tool"])
    async with Agent(name="a", model=model, tools=[tool]) as agent:
        result = await agent.run("call the tool")

    assert result.content == "ok"
    assert seen == [0]


def test_a_request_keeps_its_session_id() -> None:
    """#72.9: from_pydantic_ai passes the session id for requests too."""
    request = ModelRequest(parts=[UserPromptPart(content="hello")])
    message = ChatMessage.from_pydantic_ai("hello", request, session_id="ses-123")
    assert message.session_id == "ses-123"


def test_structured_tool_returns_become_request_content() -> None:
    """#72.9: a tool return that is no text or media is kept, as text."""
    returned = ToolReturnPart(tool_name="t", content={"answer": 42}, tool_call_id="1")
    message = ChatMessage(content="", role="assistant", messages=[ModelRequest(parts=[returned])])

    [part] = message.to_request().messages[0].parts

    assert isinstance(part, UserPromptPart)
    assert "42" in str(part.content[0])


async def test_an_agent_recovers_its_stored_session() -> None:
    """#72.4: the messages of ``session=`` end up in the agent's conversation."""
    from agentpool.storage import StorageManager
    from agentpool_config.storage import MemoryStorageConfig, StorageConfig

    storage = StorageManager(config=StorageConfig(providers=[MemoryStorageConfig()]))
    stored = ChatMessage(content="earlier", role="user", name="a", session_id="s1")
    await storage.log_message(stored)

    async with Agent(name="a", model="test", session="s1", storage=storage) as agent:
        history = agent.conversation.get_history()

    assert [m.content for m in history] == ["earlier"]
