"""Task execution command."""

import asyncio
from typing import TYPE_CHECKING, Annotated, Any

import typer as t

from agentpool_cli import log, resolve_agent_config


if TYPE_CHECKING:
    from agentpool import AgentsManifest


TASK_HELP = """
Execute a defined task with the specified agent.

Example:
    agentpool task docs write_api_docs --prompt "Include code examples"
    agentpool task docs write_api_docs --log-level DEBUG
"""


async def execute_job(
    agent_name: str,
    task_name: str,
    config: AgentsManifest,
    *,
    prompt: str | None = None,
) -> Any:
    """Execute task with agent."""
    from agentpool import AgentPool
    from agentpool.agents.native_agent import Agent
    from agentpool.common_types import SupportsStructuredOutput
    from agentpool.resource_providers import StaticResourceProvider
    from agentpool.sessions.environment import SessionEnvironment, use_session_environment

    async with AgentPool(config) as pool:
        # Get both agent and task
        task = pool.get_job(task_name)
        agent = pool.get_agent(agent_name)
        # A job that names no type takes the agent's
        output_type = task.required_output_type if task.names_output_type else agent._output_type
        if agent._output_type != output_type:
            if not isinstance(agent, SupportsStructuredOutput):
                msg = (
                    f"Agent {agent_name!r} does not support structured output type "
                    f"{output_type!r} required by job {task_name!r}"
                )
                raise ValueError(msg)
            agent.to_structured(output_type)

        if isinstance(agent, Agent) and not await task.can_be_executed_by(agent):
            msg = f"Agent {agent_name!r} does not meet requirements for job {task_name!r}"
            raise ValueError(msg)

        # Create final prompt from task and additional input
        task_prompt = await task.get_prompt()
        if prompt:
            task_prompt = f"{task_prompt}\n\nAdditional instructions:\n{prompt}"

        # The job's tools belong to its session: external agents get them on their tool bridge
        environment = None
        if job_tools := task.get_tools():
            if not agent.capabilities.session_tools:
                msg = f"Agent {agent_name!r} does not support the tools of job {task_name!r}"
                raise ValueError(msg)
            provider = StaticResourceProvider(name="job", tools=job_tools)
            environment = SessionEnvironment(env=agent.env, providers=(provider,))

        if task.knowledge is not None:
            to_markdown = task.knowledge.convert_to_markdown
            for source in task.knowledge.get_resources():
                if isinstance(source, str):
                    await agent.conversation.add_context_from_path(
                        source, convert_to_md=to_markdown
                    )
                else:
                    await agent.conversation.add_context_from_prompt(source)

        with use_session_environment(environment):
            result = await agent.run(task_prompt)
        return result.data


def task_command(
    agent_name: Annotated[str, t.Argument(help="Name of agent to run task with")],
    task_name: Annotated[str, t.Argument(help="Name of task to execute")],
    config: Annotated[
        str | None, t.Option("--config", "-c", help="Agent configuration file")
    ] = None,
    prompt: Annotated[str | None, t.Option("--prompt", "-p", help="Additional prompt")] = None,
) -> None:
    """Execute a task with the specified agent."""
    from agentpool import AgentsManifest

    logger = log.get_logger(__name__)
    try:
        logger.debug("Starting task execution", name=task_name)
        try:
            config_path = resolve_agent_config(config)
        except ValueError as e:
            msg = str(e)
            raise t.BadParameter(msg) from e

        manifest = AgentsManifest.from_file(config_path)
        result = asyncio.run(execute_job(agent_name, task_name, manifest, prompt=prompt))
        print(result)

    except Exception as e:
        t.echo(f"Error: {e}", err=True)
        logger.debug("Exception details", exc_info=True)
        raise t.Exit(1) from e


if __name__ == "__main__":
    t.run(task_command)
