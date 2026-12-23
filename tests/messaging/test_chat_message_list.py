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


async def test_each_list_has_its_own_filesystem() -> None:
    first, second = ChatMessageList(), ChatMessageList()
    assert first.fs is not second.fs  # equal content when the filesystems were created
    second.append(ChatMessage(content="only in the second", role="user"))
    assert await first.fs._ls("/messages", detail=False) == []
    assert len(await second.fs._ls("/messages", detail=False)) == 2
