"""The list of chat messages of a conversation."""

from agentpool import Agent
from agentpool.messaging import ChatMessage, ChatMessageList


async def test_temporary_state_restores_a_chat_message_list() -> None:
    agent = Agent(name="a", model="test")
    message = ChatMessage(content="before", role="user")
    agent.conversation.add_chat_messages([message])
    async with agent.conversation.temporary_state(["temporary"]):
        assert len(agent.conversation.chat_messages) == 2
    restored = agent.conversation.chat_messages
    assert isinstance(restored, ChatMessageList)
    assert restored == [message]
    assert restored.last_message is message
