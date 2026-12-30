"""What the agent should know about a V2 session.

Its instruction entries and activated skills are its instructions: agents that take session
instructions (native ones) get the current set with every run, as system instructions. Where
its turns run: ``agentpool_server.session_environments``.
"""

from typing import TYPE_CHECKING

from opencode_v2_sdk.models import SessionMessageSkill


if TYPE_CHECKING:
    from agentpool_server.opencode_v2_server.projector import SessionProjection


def session_instructions(projection: SessionProjection) -> str:
    """The session's instructions: its instruction entries, then its activated skills."""
    parts: list[str] = []
    if projection.instructions:
        entries = "\n".join(f"- {key}: {value}" for key, value in projection.instructions.items())
        parts.append(f"Session instructions:\n{entries}")
    skills: dict[str, SessionMessageSkill] = {}
    for message in projection.messages:  # The latest activation of each skill
        if isinstance(message, SessionMessageSkill):
            skills.pop(message.skill, None)
            skills[message.skill] = message
    parts.extend(
        f"<skill name={skill.name!r}>\n{skill.text}\n</skill>" for skill in skills.values()
    )
    return "\n\n".join(parts)
