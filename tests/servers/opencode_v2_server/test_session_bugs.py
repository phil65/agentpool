"""Session operations and permissions of the OpenCode V2 server (#70)."""

import asyncio
import base64
from typing import TYPE_CHECKING, Any

from pydantic_ai import ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agentpool import Agent
from agentpool_server.opencode_v2_server.interactions import PermissionRegistry

from .conftest import create_session, messages, prompt_and_wait, wait_for


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from httpx2 import AsyncClient
    from pydantic_ai import ModelMessage

    from agentpool_server.opencode_v2_server.state import ServerState


async def test_generate_sees_the_sessions_history(
    client: AsyncClient, state: ServerState, pool: Any
) -> None:
    """#70.1: generate runs on the session's pool session, not the agent's own."""
    seen: list[int] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(len(messages))
        yield f"saw {len(messages)} msgs"

    agent = pool.all_agents["helper"]
    assert isinstance(agent, Agent)
    agent._model = FunctionModel(stream_function=stream)
    sid = await create_session(client, agent="helper")
    await prompt_and_wait(client, sid, "first")
    agent_session_before = agent.session_id

    response = await client.post(f"/api/session/{sid}/generate", json={"prompt": "summarize"})

    assert response.status_code == 200, response.text
    assert seen == [1, 3]  # The first turn (prompt and answer), then the generate prompt
    assert response.json()["data"]["text"] == "saw 3 msgs"
    assert agent.session_id == agent_session_before  # The agent's own session untouched
    session = pool.sessions.get(sid)
    assert session is not None
    assert len(session.history.get_history()) == 2  # Generating doesn't change the history


async def test_generate_admits_files_and_skills(
    client: AsyncClient, state: ServerState, pool: Any, tmp_path: Path
) -> None:
    """OpenCode 2.6.0: session.generate accepts optional files and skills."""
    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: demo\ndescription: Demo\n---\n\nBe brief.\n")
    await state.pool.skills.registry.register_skills_from_path(tmp_path / "skills")

    seen_parts: list[Any] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_parts.extend(
            part.content
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart)
        )
        yield "ok"

    agent = pool.all_agents["helper"]
    assert isinstance(agent, Agent)
    agent._model = FunctionModel(stream_function=stream)
    sid = await create_session(client, agent="helper")

    data_uri = "data:text/plain;base64," + base64.b64encode(b"file body").decode()
    response = await client.post(
        f"/api/session/{sid}/generate",
        json={
            "prompt": "summarize",
            "files": [{"uri": data_uri, "name": "note.txt"}],
            "skills": [{"id": "demo"}],
        },
    )
    assert response.status_code == 200, response.text
    rendered = "\n".join(str(p) for p in seen_parts)
    assert "summarize" in rendered
    assert "Be brief." in rendered
    assert "file body" in rendered

    bad_skill = await client.post(
        f"/api/session/{sid}/generate",
        json={"prompt": "hi", "skills": [{"id": "missing-skill"}]},
    )
    assert bad_skill.status_code == 400
    assert bad_skill.json()["_tag"] == "InvalidRequestError"
    assert bad_skill.json()["field"] == "skills"

    bad_file = await client.post(
        f"/api/session/{sid}/generate",
        json={"prompt": "hi", "files": [{"uri": "file:///does/not/exist.txt"}]},
    )
    assert bad_file.status_code == 400
    assert bad_file.json()["_tag"] == "InvalidRequestError"
    assert bad_file.json()["field"] == "files"


def _user_texts(items: list[dict[str, Any]]) -> list[str]:
    return [m["text"] for m in items if m["type"] == "user"]


async def test_a_fork_before_a_prompt_leaves_that_prompt_behind(
    client: AsyncClient, state: ServerState
) -> None:
    """#70.2: the excluded prompt neither waits in the fork's inbox nor keeps it busy."""
    sid = await create_session(client)
    await prompt_and_wait(client, sid, "first")
    await prompt_and_wait(client, sid, "second")
    second = [m for m in await messages(client, sid) if m["type"] == "user"][1]
    response = await client.post(f"/api/session/{sid}/fork", json={"before": second["id"]})
    fork = response.json()["data"]
    child = state.sessions[fork["id"]]
    assert not child.projection.inbox
    assert (child.info.time.busy or 0) <= (child.info.time.idle or 0)

    await prompt_and_wait(client, fork["id"], "third")

    assert _user_texts(await messages(client, fork["id"])) == ["first", "third"]


async def test_a_fork_of_a_reverted_session_keeps_the_revert(client: AsyncClient) -> None:
    """#70.3: the turns a revert dropped don't come back in a fork."""
    sid = await create_session(client)
    await prompt_and_wait(client, sid, "first")
    await prompt_and_wait(client, sid, "second")
    target = [m for m in await messages(client, sid) if m["type"] == "user"][1]
    await client.post(f"/api/session/{sid}/revert/stage", json={"messageID": target["id"]})
    assert (await client.post(f"/api/session/{sid}/revert/commit")).status_code == 204

    response = await client.post(f"/api/session/{sid}/fork", json={})

    fork = response.json()["data"]
    source_types = [m["type"] for m in await messages(client, sid)]
    assert [m["type"] for m in await messages(client, fork["id"])] == source_types
    assert _user_texts(await messages(client, fork["id"])) == ["first"]


def _registry(path: Path) -> PermissionRegistry:
    return PermissionRegistry(publish=lambda *a, **k: None, saved_file=path)


async def test_concurrent_loads_all_see_the_saved_rules(tmp_path: Path) -> None:
    """#70.4: a load waiting on the first one's file read doesn't return without rules."""
    path = tmp_path / "perm.json"
    first = _registry(path)
    request = first.create(
        session_id="ses_1", project_id="p", directory="/d", action="edit", resources=["old"]
    )
    await first.reply("ses_1", request.id, "always", "/d")
    registry = _registry(path)

    async def load_and_read() -> list[str]:
        await registry.load()
        return [rule.resource for rule in registry.saved]

    assert await asyncio.gather(load_and_read(), load_and_read()) == [["old"], ["old"]]


async def test_a_rule_saved_during_the_first_load_is_kept(tmp_path: Path) -> None:
    """#70.4: an ``always`` reply racing the load neither loses nor clobbers rules."""
    path = tmp_path / "perm.json"
    first = _registry(path)
    request = first.create(
        session_id="ses_1", project_id="p", directory="/d", action="edit", resources=["old"]
    )
    await first.reply("ses_1", request.id, "always", "/d")
    registry = _registry(path)
    request = registry.create(
        session_id="ses_1", project_id="p", directory="/d", action="edit", resources=["new"]
    )

    await asyncio.gather(registry.load(), registry.reply("ses_1", request.id, "always", "/d"))

    assert sorted(rule.resource for rule in registry.saved) == ["new", "old"]
    reloaded = _registry(path)
    await reloaded.load()
    assert sorted(rule.resource for rule in reloaded.saved) == ["new", "old"]


async def test_cancelling_a_session_drops_its_api_created_permissions(tmp_path: Path) -> None:
    """#70.6: requests created through the API don't stay listed after an interrupt."""
    registry = _registry(tmp_path / "perm.json")
    request = registry.create(
        session_id="ses_6", project_id="p", directory="/d", action="edit", resources=["a"]
    )
    future = registry.pending[request.id].future
    other = registry.create(
        session_id="ses_7", project_id="p", directory="/d", action="edit", resources=["a"]
    )

    registry.cancel_session("ses_6")

    assert request.id not in registry.pending
    assert registry.for_session("ses_6") == []
    assert future.result().cancelled
    assert other.id in registry.pending


class _Gate:
    """A model whose turns on prompts containing ``hold`` wait until released."""

    def __init__(self, hold: str) -> None:
        self.hold = hold
        self.held = asyncio.Event()
        self.release = asyncio.Event()
        self.prompts: list[str] = []
        """The newest request's user content of each model call."""

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        prompt = " ".join(repr(p.content) for p in request.parts if isinstance(p, UserPromptPart))
        self.prompts.append(prompt)
        if self.hold in prompt:
            self.held.set()
            await self.release.wait()
        yield "answer"


def _gated(pool: Any, hold: str) -> _Gate:
    gate = _Gate(hold)
    agent = pool.all_agents["helper"]
    assert isinstance(agent, Agent)
    agent._model = FunctionModel(stream_function=gate.stream)
    return gate


async def test_a_prompt_during_compaction_gets_its_own_turn(client: AsyncClient, pool: Any) -> None:
    """#70.5: a prompt sent while compacting is not steered into the summary turn."""
    gate = _gated(pool, "Provide a detailed prompt")
    sid = await create_session(client, agent="helper")
    await prompt_and_wait(client, sid, "first")
    assert (await client.post(f"/api/session/{sid}/compact", json={})).status_code == 200
    await asyncio.wait_for(gate.held.wait(), 5)

    response = await client.post(f"/api/session/{sid}/prompt", json={"text": "meanwhile"})
    assert response.status_code == 200
    gate.release.set()
    await client.post(f"/api/experimental/session/{sid}/wait")

    assert any("meanwhile" in p and "Provide a detailed" not in p for p in gate.prompts)
    items = [(m["type"], m.get("text")) for m in await messages(client, sid)]
    asked = items.index(("user", "meanwhile"))
    assert any(kind == "assistant" for kind, _ in items[asked:])


async def test_a_steered_prompt_keeps_its_attachments(client: AsyncClient, pool: Any) -> None:
    """#70.5: a prompt with files sent during a turn runs with them after it."""
    gate = _gated(pool, "hold on")
    sid = await create_session(client, agent="helper")
    response = await client.post(f"/api/session/{sid}/prompt", json={"text": "hold on"})
    assert response.status_code == 200
    await asyncio.wait_for(gate.held.wait(), 5)
    data = base64.b64encode(b"SECRET_ATTACHMENT_CONTENT").decode()
    attachment = {"uri": f"data:text/plain;base64,{data}", "name": "note.txt"}
    body = {"text": "see the note", "files": [attachment]}

    response = await client.post(f"/api/session/{sid}/prompt", json=body)

    assert response.status_code == 200
    gate.release.set()

    async def attachment_seen() -> bool:
        return any("SECRET_ATTACHMENT_CONTENT" in p for p in gate.prompts)

    await wait_for(attachment_seen)
