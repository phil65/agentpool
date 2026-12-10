"""The quota of the session agents as OpenCode ``UsageLimitsInfo``.

OpenCode's model is its own console: a workspace with dollar budgets and, for OpenCode Go
subscriptions, three meters (rolling, weekly, monthly). Quota meters map onto them by
their window: hours -> rolling, a week -> weekly, a month -> monthly (e.g. Claude's extra
usage spend limit), the first of each. A plan without a monthly meter reports it as unused.
"""

from typing import TYPE_CHECKING, Any, Literal

from agentpool.log import get_logger
from agentpool_server.opencode_v2_server.catalog import leaf_agents
from opencode_v2_sdk.models import (
    UsageLimitsGo,
    UsageLimitsInfo,
    UsageLimitsInfoWorkspace,
    UsageLimitsMeter,
)


if TYPE_CHECKING:
    from agentpool.agents.quota import QuotaMeter, QuotaStatus
    from agentpool.messaging import MessageNode


logger = get_logger(__name__)

type GoMeter = Literal["rolling", "weekly", "monthly"]


def _go_meter(window: str | None) -> GoMeter | None:
    match window:
        case str() if window.startswith("PT"):
            return "rolling"
        case "P7D" | "P1W":
            return "weekly"
        case "P1M":
            return "monthly"
        case _:
            return None


def _meter(meter: QuotaMeter | None) -> UsageLimitsMeter:
    if meter is None:
        return UsageLimitsMeter(percent=0, limited=False, resets_at=0)
    resets_at = round(meter.resets_at.timestamp() * 1000) if meter.resets_at else 0
    return UsageLimitsMeter(
        percent=min(meter.used_percent or 0.0, 100.0),
        limited=meter.status == "exceeded",
        resets_at=resets_at,
    )


def to_usage_info(agent_name: str, quota: QuotaStatus) -> UsageLimitsInfo | None:
    """OpenCode usage info (None if the quota has neither a rolling nor a weekly meter)."""
    found: dict[GoMeter, QuotaMeter] = {}
    for pool in quota.pools:
        for meter in pool.meters:
            if meter.used_percent is not None and (kind := _go_meter(meter.window)):
                found.setdefault(kind, meter)
    if "rolling" not in found and "weekly" not in found:
        return None
    name = f"{agent_name} ({quota.plan})" if quota.plan else agent_name
    workspace = UsageLimitsInfoWorkspace(id=agent_name, name=name, usage_url=quota.usage_url or "")
    go = UsageLimitsGo(
        rolling=_meter(found.get("rolling")),
        weekly=_meter(found.get("weekly")),
        monthly=_meter(found.get("monthly")),
    )
    return UsageLimitsInfo(workspace=workspace, go=go, budgets=[])


async def usage_info(node: MessageNode[Any, Any] | None) -> UsageLimitsInfo | None:
    """Usage info of the first agent of a node that reports plan quota."""
    for agent in leaf_agents(node) if node is not None else []:
        try:
            quota = await agent.get_quota_status()
        except Exception:
            logger.warning("Could not read the quota", agent=agent.name, exc_info=True)
            continue
        if quota is not None and (info := to_usage_info(agent.name, quota)) is not None:
            return info
    return None
