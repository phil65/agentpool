"""The step plan tools report the whole plan after each change (for checklists, sidebars)."""

from typing import TYPE_CHECKING, Any

from agentpool import Agent, AgentContext, AgentPool
from agentpool.agents.events import PlanUpdateEvent
from agentpool.resource_providers.plan_provider import PlanProvider


if TYPE_CHECKING:
    from agentpool.agents.base_agent import BaseAgent


async def test_step_plan_tools_emit_the_whole_plan() -> None:
    agent = Agent[None](name="planner", model="test")
    emitted: list[Any] = []

    async def capture(background: BaseAgent.BackgroundEvent) -> None:
        emitted.append(background.event)

    agent.background_event.connect(capture)
    pool = AgentPool()
    ctx = AgentContext(node=agent, pool=pool, tool_call_id="c1", tool_name="t", tool_input={})
    provider = PlanProvider(mode="granular")

    await provider.add_plan_entry(ctx, "First")
    await provider.add_plan_entry(ctx, "Second", priority="high")
    await provider.update_plan_entry(ctx, 0, status="in_progress")
    await provider.remove_plan_entry(ctx, 1)

    plans = [e for e in emitted if isinstance(e, PlanUpdateEvent)]
    assert [[(p.content, p.status) for p in plan.entries] for plan in plans] == [
        [("First", "pending")],
        [("First", "pending"), ("Second", "pending")],
        [("First", "in_progress"), ("Second", "pending")],
        [("First", "in_progress")],
    ]
    assert {plan.tool_call_id for plan in plans} == {"c1"}
