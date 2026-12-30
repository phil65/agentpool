"""Execution environments of served sessions: each session names its own directory.

The pool's agents serve every session: a session's turns run in an execution environment
rooted in its directory, made current while the turn runs (``agentpool.sessions.environment``).
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import TYPE_CHECKING

from exxec import LocalExecutionEnvironment


if TYPE_CHECKING:
    from exxec import ExecutionEnvironment

    from agentpool.agents.base_agent import BaseAgent


def _directory_of(env: ExecutionEnvironment) -> str:
    return os.path.normpath(env.cwd or Path.cwd())


@dataclass
class SessionEnvironments:
    """The execution environments of a session's turns, by agent (created on first use)."""

    _envs: dict[str, LocalExecutionEnvironment] = field(default_factory=dict)

    async def get(
        self, agent: BaseAgent, directory: str, env_vars: dict[str, str]
    ) -> ExecutionEnvironment:
        """Where ``agent`` runs the session's turns: in ``directory``, with ``env_vars``.

        The agent's own environment when it is there already. Agents with a non-local one
        (a container, a remote host) keep it: the session's directory is this host's.
        """
        own = agent.env
        if not isinstance(own, LocalExecutionEnvironment):
            return own
        directory = os.path.normpath(directory)
        # Without a directory of its own, an agent may fall back to one other than ours
        if own.cwd is not None and _directory_of(own) == directory and not env_vars:
            return own
        wanted = {**own.env_vars, **env_vars}
        cached = self._envs.get(agent.name)
        if cached is not None and _directory_of(cached) == directory and cached.env_vars == wanted:
            return cached
        if cached is not None:
            await cached.__aexit__(None, None, None)
        # Like the agent's own, rooted in the session's directory (its tool server and
        # dependencies stay the agent's)
        env = LocalExecutionEnvironment(
            default_command_timeout=own.default_command_timeout,
            isolated=own.isolated,
            executable=own.executable,
            language=own.language,
            root_path=own.root_path,
            cwd=directory,
            env_vars=wanted,
            inherit_env=own.inherit_env,
        )
        await env.__aenter__()
        self._envs[agent.name] = env
        return env

    async def close(self) -> None:
        """Close the environments created for the session."""
        envs, self._envs = list(self._envs.values()), {}
        for env in envs:
            await env.__aexit__(None, None, None)
