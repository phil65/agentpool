"""Provider for worker agent tools."""

from typing import TYPE_CHECKING, Any

from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool.log import get_logger
from agentpool.resource_providers import ResourceProvider
from agentpool.tools.exceptions import ToolError


if TYPE_CHECKING:
    from collections.abc import Sequence

    from agentpool import BaseTeam
    from agentpool.messaging import ChatMessage
    from agentpool.tools.base import Tool
    from agentpool_config.workers import WorkerConfig

logger = get_logger(__name__)


def _team_answers(team: BaseTeam[Any, Any], result: ChatMessage[Any]) -> str:
    """The answer of ``team`` as text: a parallel team's has a section for each member."""
    from agentpool import Team

    names, errors = result.metadata.get("agent_names"), result.metadata.get("errors")
    if not (isinstance(team, Team) and isinstance(names, list) and isinstance(errors, dict)):
        return _text(result.content)
    answers = list(zip(names, result.content, strict=True))
    sections: list[str] = []
    for node in team.nodes:
        if answers and answers[0][0] == node.name:  # Both are in member order
            sections.append(f"## {node.name}\n\n{_text(answers.pop(0)[1])}")
        elif node.name in errors:
            sections.append(f"## {node.name}\n\nFailed: {errors[node.name]}")
    return "\n\n".join(sections)


def _text(content: Any) -> str:
    """An answer as text (a list: the answers of a parallel team in the team)."""
    if isinstance(content, list):
        return "\n\n".join(_text(item) for item in content)
    return str(content)


class WorkersTools(ResourceProvider):
    """Provider for worker agent tools.

    Creates tools for each configured worker that delegate to agents/teams in the pool.
    Tools are created lazily when get_tools() is called, using AgentContext to access
    the pool at call time.
    """

    def __init__(self, workers: list[WorkerConfig], name: str = "workers") -> None:
        """Initialize workers toolset.

        Args:
            workers: List of worker configurations
            name: Provider name
        """
        super().__init__(name=name)
        self.workers = workers

    async def get_tools(self) -> Sequence[Tool]:
        """Get tools for all configured workers."""
        return [self._create_worker_tool(i) for i in self.workers]

    def _create_worker_tool(self, worker_config: WorkerConfig) -> Tool:
        """Create a tool for a single worker configuration."""
        from agentpool_config.workers import AgentWorkerConfig

        worker_name = worker_config.name
        # Regular agents get history management
        if isinstance(worker_config, AgentWorkerConfig):
            return self._create_agent_tool(
                worker_name,
                reset_history_on_run=worker_config.reset_history_on_run,
                pass_message_history=worker_config.pass_message_history,
            )
        # Teams, ACP agents, AGUI agents - all handled uniformly
        return self._create_node_tool(worker_name)

    def _create_agent_tool(
        self,
        agent_name: str,
        *,
        reset_history_on_run: bool = True,
        pass_message_history: bool = False,
    ) -> Tool:
        """Create tool for a regular agent worker with history management."""

        async def run(ctx: AgentContext, prompt: str) -> Any:
            from agentpool.agents.native_agent import Agent

            if ctx.pool is None:
                msg = "No agent pool available"
                raise ToolError(msg)
            agents = ctx.pool.get_agents()
            if agent_name not in agents:
                msg = f"Agent {agent_name!r} not found in pool"
                raise ToolError(msg)

            worker = agents[agent_name]
            # Only native agents run on the history they are given: an external one's
            # backend session starts empty (see SubagentTools._resolve_child_session)
            fork = pass_message_history and isinstance(worker, Agent)
            if pass_message_history and not fork:
                logger.warning("Worker can't take over the message history", worker=agent_name)
            if worker.capabilities.concurrent_sessions and (fork or reset_history_on_run):
                child = ctx.agent.active_session.child(
                    worker.name, fork_history=fork, agent_type=worker.AGENT_TYPE
                )
                # Registered while it runs only: nothing continues a worker's session
                ctx.pool.sessions.register(child)
                try:
                    result = await worker.run(
                        prompt, session=child, input_provider=ctx.input_provider
                    )
                finally:
                    ctx.pool.sessions.remove(child.session_id)
                return result.data
            result = await worker.run(prompt, input_provider=ctx.input_provider)
            return result.data

        normalized_name = agent_name.replace("_", " ").title()
        run.__name__ = f"ask_{agent_name}"
        run.__doc__ = f"Get expert answer from specialized agent: {normalized_name}"
        return self.create_tool(run)

    def _create_node_tool(self, node_name: str) -> Tool:
        """Create tool for non-agent nodes (teams, ACP agents, AGUI agents)."""
        from agentpool import BaseTeam

        async def run(ctx: AgentContext, prompt: str) -> str:
            if ctx.pool is None:
                msg = "No agent pool available"
                raise ToolError(msg)
            if node_name not in ctx.pool.nodes:
                msg = f"Worker {node_name!r} not found in pool"
                raise ToolError(msg)

            worker = ctx.pool.nodes[node_name]
            result = await worker.run(prompt, input_provider=ctx.input_provider)
            # Teams get formatted output
            if isinstance(worker, BaseTeam):
                content = _team_answers(worker, result)
                variables = {"content": content}
                return result.format(style="detailed", show_costs=True, variables=variables)
            # Other nodes (ACP, AGUI) just return data as string
            return str(result.data)

        normalized_name = node_name.replace("_", " ").title()
        run.__name__ = f"ask_{node_name}"
        run.__doc__ = f"Delegate task to worker: {normalized_name}"
        return self.create_tool(run)
