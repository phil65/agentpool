"""Claude plan usage as a ``QuotaStatus`` (the mapping of ACP's quota RFD).

Read with Claude Code's ``get_usage`` control request and kept current during turns from
the ``rate_limit_event`` messages of the stream. Pools:

- ``plan`` ("Plan usage"): meters ``five_hour`` ("5-hour limit", ``PT5H``) and
  ``seven_day`` ("Weekly limit", ``P7D``); ``exhausted`` while a window rejects requests.
- ``seven_day_<model>`` ("<Model> weekly"): a model with its own weekly window, meter
  ``seven_day``.
- ``extra_usage`` ("Extra usage"): meter ``monthly_cap`` ("Monthly spend limit") with
  the amounts in the account's currency; ``unavailable`` (with the reason) when it is not
  enabled, ``exhausted`` when out of credits or rejected.

IDs are the same from both sources, so events update the meters a poll reported.
"""

from dataclasses import replace
import re
from typing import TYPE_CHECKING, Any

from agentpool.agents.quota import (
    FULL_PERCENT,
    QuotaMeter,
    QuotaPool,
    QuotaStatus,
    from_timestamp,
    parse_time,
    pool_state,
)


if TYPE_CHECKING:
    from datetime import datetime

    from clawd_code_sdk.models import (
        SDKControlGetUsageResponse,
        UsageRateLimits,
        UsageWindow as ClaudeUsageWindow,
    )
    from clawd_code_sdk.models.context_usage import (
        UsageReportExtraUsage,
        UsageReportLimit,
        UsageSpend,
    )
    from clawd_code_sdk.models.messages import RateLimitInfo

    from agentpool.agents.quota import QuotaMeterStatus, QuotaPoolState


CLAUDE_USAGE_URL = "https://claude.ai/settings/usage"
PLAN = "plan"
EXTRA_USAGE = "extra_usage"
MONTHLY_CAP = "monthly_cap"

_WINDOWS: dict[str, tuple[str, str]] = {
    "five_hour": ("5-hour limit", "PT5H"),
    "seven_day": ("Weekly limit", "P7D"),
}
"""Meter ID -> (label, window)."""

_EVENT_STATUS: dict[str, QuotaMeterStatus] = {
    "allowed": "ok",
    "allowed_warning": "warning",
    "rejected": "exceeded",
}

_DISABLED: dict[str, str] = {
    "overage_not_provisioned": "Not set up",
    "org_level_disabled": "Disabled by your organization",
    "org_level_disabled_until": "Disabled by your organization for now",
    "org_service_level_disabled": "Disabled by your organization",
    "seat_tier_level_disabled": "Not available for your seat",
    "member_level_disabled": "Disabled for your account",
    "seat_tier_zero_credit_limit": "No spend limit set",
    "group_zero_credit_limit": "No spend limit set",
    "member_zero_credit_limit": "No spend limit set",
    "org_service_zero_credit_limit": "No spend limit set",
    "no_limits_configured": "No spend limit set",
}
"""Why extra usage is disabled (``overage_disabled_reason``) -> the pool's description."""


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _window_meter(meter_id: str, **values: Any) -> QuotaMeter:
    label, window = _WINDOWS[meter_id]
    return QuotaMeter(id=meter_id, label=label, window=window, **values)


def _model_pool(name: str, meters: list[QuotaMeter]) -> QuotaPool:
    """The pool of a model with its own weekly window (``seven_day_opus``, "Opus weekly")."""
    return QuotaPool(
        id=f"seven_day_{_slug(name)}",
        label=f"{name} weekly",
        state=pool_state(meters),
        meters=meters,
    )


def _status(percent: float | None, severity: str | None) -> QuotaMeterStatus | None:
    """A meter's status from the usage endpoint (which reports a severity per row)."""
    if percent is not None and percent >= FULL_PERCENT:
        return "exceeded"
    match severity:
        case None:
            return None
        case "normal":
            return "ok"
        case _:
            return "warning"


def _row_meter(meter_id: str, row: UsageReportLimit) -> QuotaMeter:
    return _window_meter(
        meter_id,
        used_percent=row.percent,
        resets_at=parse_time(row.resets_at) if row.resets_at else None,
        status=_status(row.percent, row.severity),
    )


def _named_meter(meter_id: str, window: ClaudeUsageWindow) -> QuotaMeter:
    return _window_meter(
        meter_id,
        used_percent=window.utilization,
        resets_at=parse_time(window.resets_at) if window.resets_at else None,
        status=_status(window.utilization, None),
    )


def _window_pools(limits: UsageRateLimits) -> list[QuotaPool]:
    """The plan pool and the per-model pools, from the server's rows (else named fields)."""
    plan: list[QuotaMeter] = []
    models: list[QuotaPool] = []
    if limits.limits:  # The server's rows, in its order
        for row in limits.limits:
            scope = row.scope
            scoped = (scope.model or scope.surface) if scope is not None else None
            match row.kind, scoped:
                case "session", _:
                    plan.append(_row_meter("five_hour", row))
                case "weekly_all", None:
                    plan.append(_row_meter("seven_day", row))
                case _, named if named is not None and row.group == "weekly":
                    models.append(_model_pool(named.display_name, [_row_meter("seven_day", row)]))
                case _:  # A kind of row this mapping does not know: its window is unknown
                    pass
    else:  # Servers that predate the rows
        plan.extend(
            _named_meter(meter_id, window)
            for meter_id in ("five_hour", "seven_day")
            if (window := getattr(limits, meter_id)) is not None
        )
        named_models = [
            ("Opus", limits.seven_day_opus),
            ("Sonnet", limits.seven_day_sonnet),
            ("Apps", limits.seven_day_oauth_apps),
            *((w.display_name, w) for w in limits.model_scoped or []),
        ]
        models.extend(
            _model_pool(name, [_named_meter("seven_day", window)])
            for name, window in named_models
            if window is not None
        )
    pools = [QuotaPool(id=PLAN, label="Plan usage", state=pool_state(plan), meters=plan)]
    return [*pools, *models] if plan else models


def _cap_from_spend(spend: UsageSpend) -> QuotaMeter:
    used, limit = spend.used, spend.limit
    money = used or limit
    return QuotaMeter(
        id=MONTHLY_CAP,
        label="Monthly spend limit",
        used_percent=spend.percent,
        used=used.amount if used is not None else None,
        limit=limit.amount if limit is not None else None,
        unit=money.currency if money is not None else None,
        window="P1M",
        status=_status(spend.percent, spend.severity),
    )


def _cap_from_extra(extra: UsageReportExtraUsage) -> QuotaMeter:
    """From the ``extra_usage`` fields: amounts in minor units of the currency.

    ``decimal_places`` says how many (servers that predate it: cents).
    """
    currency = extra.currency
    places = extra.decimal_places if extra.decimal_places is not None else 2
    scale = 10**places

    def major(amount: float | None) -> float | None:
        # Without a currency the minor unit is unknown: then only the percentage
        return amount / scale if currency and amount is not None else None

    return QuotaMeter(
        id=MONTHLY_CAP,
        label="Monthly spend limit",
        used_percent=extra.utilization,
        used=major(extra.used_credits),
        limit=major(extra.monthly_limit),
        unit=currency,
        window="P1M",
        status=_status(extra.utilization, None),
    )


def _extra_usage_pool(limits: UsageRateLimits) -> QuotaPool | None:
    spend, extra = limits.spend, limits.extra_usage
    if spend is None and extra is None:
        return None
    pool = QuotaPool(id=EXTRA_USAGE, label="Extra usage")
    if spend is not None and spend.enabled:
        meter = _cap_from_spend(spend)
    elif extra is not None and extra.is_enabled:
        meter = _cap_from_extra(extra)
    else:  # Rate limit events refine the reason (see apply_rate_limit_event)
        return replace(pool, state="unavailable", description=_not_enabled(extra))
    state = "exhausted" if extra is not None and extra.spend_limit_reached else pool_state([meter])
    return replace(pool, state=state, meters=[meter])


def _not_enabled(extra: UsageReportExtraUsage | None) -> str:
    """Why extra usage is off, as far as the usage poll says."""
    if extra is not None and (reason := extra.disabled_reason):
        return _DISABLED.get(reason) or reason.replace("_", " ").capitalize()
    if extra is not None and extra.user_disabled:
        return "Turned off"
    return "Not enabled"


def to_quota_status(usage: SDKControlGetUsageResponse) -> QuotaStatus:
    """The plan's pools (none for API keys, Bedrock, Vertex, ...)."""
    if not usage.rate_limits_available or usage.rate_limits is None:
        return QuotaStatus(plan=usage.subscription_type)
    pools = _window_pools(usage.rate_limits)
    if (extra := _extra_usage_pool(usage.rate_limits)) is not None:
        pools.append(extra)
    return QuotaStatus(pools=pools, plan=usage.subscription_type, usage_url=CLAUDE_USAGE_URL)


# --- Rate limit events -----------------------------------------------------------------


def _event_windows(info: RateLimitInfo) -> dict[str, tuple[float, datetime | None, str | None]]:
    """Window ID -> (percent 0-100, reset, status) reported by a rate limit event.

    ``unified_windows`` carries every window; older events only the one that changed.
    Event utilization is 0-1, reset times are epoch seconds.
    """
    reported: dict[str, tuple[float, datetime | None, str | None]] = {}
    windows: dict[str, Any] = info.unified_windows or {}
    for window_id, raw in windows.items():
        if not isinstance(raw, dict) or not isinstance(
            utilization := raw.get("utilization"), int | float
        ):
            continue
        resets = raw.get("resetsAt")
        reset = from_timestamp(resets) if isinstance(resets, int | float) else None
        status = raw.get("status")
        reported[window_id] = (
            round(utilization * 100, 2),
            reset,
            status if isinstance(status, str) else None,
        )
    if not reported and info.rate_limit_type and info.utilization is not None:
        reset = from_timestamp(info.resets_at) if info.resets_at else None
        reported[info.rate_limit_type] = (round(info.utilization * 100, 2), reset, info.status)
    return reported


def _event_target(window_id: str) -> tuple[str, str] | None:
    """(pool ID, meter ID) of an event's window; None for windows without a meter."""
    match window_id:
        case "five_hour" | "seven_day":
            return PLAN, window_id
        case "overage" | "seven_day_overage_included":  # Extra usage: see _apply_overage
            return None
        case _ if window_id.startswith("seven_day_"):
            return window_id, "seven_day"
        case _:
            return None


def _new_pool(pool_id: str) -> QuotaPool:
    if pool_id == PLAN:
        return QuotaPool(id=PLAN, label="Plan usage")
    name = pool_id.removeprefix("seven_day_").replace("_", " ")
    return QuotaPool(id=pool_id, label=f"{name.capitalize()} weekly")


def _apply_window(
    pool: QuotaPool,
    meter_id: str,
    update: tuple[float, datetime | None, str | None],
) -> QuotaPool:
    percent, reset, raw_status = update
    status = _EVENT_STATUS.get(raw_status or "")
    if status is None and percent >= FULL_PERCENT:
        status = "exceeded"
    old = pool.meter(meter_id) or _window_meter(meter_id)
    meter = replace(
        old,
        used_percent=percent,
        resets_at=reset or old.resets_at,
        status=status or old.status,
    )
    if pool.meter(meter_id) is None:
        meters = sorted([*pool.meters, meter], key=lambda m: list(_WINDOWS).index(m.id))
    else:
        meters = [meter if m.id == meter_id else m for m in pool.meters]
    return replace(pool, meters=meters, state=pool_state(meters))


def _apply_overage(pool: QuotaPool | None, info: RateLimitInfo) -> QuotaPool | None:
    """The extra usage pool with the overage state an event reports."""
    reason, overage = info.overage_disabled_reason, info.overage_status
    if reason is None and overage is None:
        return pool
    pool = pool or QuotaPool(id=EXTRA_USAGE, label="Extra usage")
    state: QuotaPoolState
    description = None
    match reason, overage:
        case "out_of_credits", _:
            state, description = "exhausted", "Out of credits"
        case str(), _:
            state = "unavailable"
            description = _DISABLED.get(reason) or reason.replace("_", " ").capitalize()
        case None, "rejected":
            state = "exhausted"
        case _:
            state = "available"
    meters = pool.meters
    if (cap := pool.meter(MONTHLY_CAP)) is not None:
        resets = from_timestamp(info.overage_resets_at) if info.overage_resets_at else None
        status = _EVENT_STATUS.get(overage or "", cap.status) if reason is None else cap.status
        cap = replace(cap, resets_at=resets or cap.resets_at, status=status)
        meters = [cap if m.id == MONTHLY_CAP else m for m in meters]
    return replace(pool, state=state, description=description, meters=meters)


def _ordered(pools: dict[str, QuotaPool]) -> list[QuotaPool]:
    """Plan first, extra usage last, the model pools in between (in their order)."""
    rank = {PLAN: 0, EXTRA_USAGE: 2}
    return sorted(pools.values(), key=lambda p: rank.get(p.id, 1))


def apply_overage(status: QuotaStatus, info: RateLimitInfo) -> QuotaStatus:
    """Only the extra usage state of an event (a poll's windows are as recent)."""
    pools = {p.id: p for p in status.pools}
    if (extra := _apply_overage(pools.get(EXTRA_USAGE), info)) is None:
        return status
    pools[EXTRA_USAGE] = extra
    return replace(status, pools=_ordered(pools))


def apply_rate_limit_event(status: QuotaStatus, info: RateLimitInfo) -> QuotaStatus:
    """Update the windows and the extra usage state a ``rate_limit_event`` reports.

    Other pools and meters are kept; a window the snapshot did not have gets its meter.
    """
    pools = {p.id: p for p in status.pools}
    for window_id, update in _event_windows(info).items():
        if (target := _event_target(window_id)) is None:
            continue
        pool_id, meter_id = target
        pool = pools.get(pool_id) or _new_pool(pool_id)
        pools[pool_id] = _apply_window(pool, meter_id, update)
    if (extra := _apply_overage(pools.get(EXTRA_USAGE), info)) is not None:
        pools[EXTRA_USAGE] = extra
    return replace(status, pools=_ordered(pools))
