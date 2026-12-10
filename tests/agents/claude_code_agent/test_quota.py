"""Claude plan usage -> QuotaStatus (pools and meters of ACP's quota RFD)."""

from datetime import UTC, datetime
import time
from typing import Any

from clawd_code_sdk.models import SDKControlGetUsageResponse
from clawd_code_sdk.models.messages import RateLimitInfo

from agentpool.agents.claude_code_agent import ClaudeCodeAgent
from agentpool.agents.claude_code_agent.quota import (
    CLAUDE_USAGE_URL,
    apply_overage,
    apply_rate_limit_event,
    to_quota_status,
)
from agentpool.agents.quota import QuotaMeter, QuotaPool, QuotaStatus


SESSION = {
    "total_cost_usd": 0,
    "total_api_duration_ms": 0,
    "total_duration_ms": 0,
    "total_lines_added": 0,
    "total_lines_removed": 0,
    "model_usage": {},
}
RESET = datetime(2026, 12, 13, 13, tzinfo=UTC)

# A Max account's get_usage (Claude Code 2.1.341, 2026-12-10; the many experimental null
# fields left out)
LIVE_RATE_LIMITS: dict[str, Any] = {
    "five_hour": None,
    "seven_day": {
        "utilization": 10,
        "utilization_precise": 9.6,
        "resets_at": "2026-12-13T12:59:59.819703+00:00",
        "limit_dollars": None,
        "used_dollars": None,
    },
    "seven_day_opus": None,
    "seven_day_sonnet": None,
    "extra_usage": {
        "is_enabled": False,
        "monthly_limit": None,
        "used_credits": None,
        "utilization": None,
        "currency": None,
        "decimal_places": None,
        "disabled_reason": None,
        "user_disabled": False,
        "spend_limit_reached": False,
        "credits_can_pay": "no",
        "credits_ever_enabled": False,
        "daily": None,
        "weekly": None,
    },
    "limits": [
        {
            "kind": "weekly_all",
            "group": "weekly",
            "percent": 10,
            "percent_precise": 9.6,
            "severity": "normal",
            "resets_at": "2026-12-13T12:59:59.819703+00:00",
            "scope": None,
            "is_active": True,
        },
        {
            "kind": "weekly_scoped",
            "group": "weekly",
            "percent": 0,
            "percent_precise": 0,
            "severity": "normal",
            "resets_at": "2026-12-13T13:00:00+00:00",
            "scope": {"model": {"id": None, "display_name": "Fable"}, "surface": None},
            "is_active": False,
        },
    ],
    "spend": {
        "used": {"amount_minor": 0, "currency": "USD", "exponent": 2},
        "limit": None,
        "percent": 0,
        "severity": "normal",
        "enabled": False,
    },
    "model_scoped": [
        {
            "display_name": "Fable",
            "utilization": 0,
            "utilization_precise": 0,
            "resets_at": "2026-12-13T13:00:00+00:00",
        }
    ],
}
# The rate_limit_event of one prompt on that account (same day)
LIVE_EVENT: dict[str, Any] = {
    "status": "allowed",
    "resetsAt": 1797166800,
    "rateLimitType": "seven_day",
    "overageStatus": "rejected",
    "overageDisabledReason": "org_level_disabled",
    "isUsingOverage": False,
    "unifiedWindows": {
        "seven_day": {"utilization": 0.1, "resetsAt": 1797166800, "status": "allowed"}
    },
}


def _usage(rate_limits: dict[str, Any] | None, *, available: bool = True) -> Any:
    return SDKControlGetUsageResponse.model_validate({
        "session": SESSION,
        "subscription_type": "max",
        "rate_limits_available": available,
        "rate_limits": rate_limits,
    })


def _event(**info: Any) -> RateLimitInfo:
    return RateLimitInfo.model_validate({"status": "allowed", **info})


def _weekly(percent: float, status: str = "ok") -> QuotaMeter:
    return QuotaMeter(
        id="seven_day",
        label="Weekly limit",
        used_percent=percent,
        window="P7D",
        resets_at=RESET,
        status=status,  # ty:ignore[invalid-argument-type]
    )


def test_live_usage_maps_to_plan_model_and_extra_usage_pools() -> None:
    status = to_quota_status(_usage(LIVE_RATE_LIMITS))
    assert (status.plan, status.usage_url) == ("max", CLAUDE_USAGE_URL)
    assert status.pools == [
        QuotaPool(id="plan", label="Plan usage", state="available", meters=[_weekly(10)]),
        QuotaPool(
            id="seven_day_fable", label="Fable weekly", state="available", meters=[_weekly(0)]
        ),
        QuotaPool(
            id="extra_usage", label="Extra usage", state="unavailable", description="Not enabled"
        ),
    ]


def test_live_event_changes_only_the_extra_usage_reason() -> None:
    """Same window from both sources (0.1 vs 10, 13:00:00 vs 12:59:59.8): no change."""
    polled = to_quota_status(_usage(LIVE_RATE_LIMITS))
    updated = apply_rate_limit_event(polled, _event(**LIVE_EVENT))
    assert updated.pools[:2] == polled.pools[:2]
    extra = updated.pool("extra_usage")
    assert extra is not None
    assert (extra.state, extra.description) == ("unavailable", "Disabled by your organization")
    # A later poll keeps the reason the events reported
    assert apply_overage(polled, _event(**LIVE_EVENT)) == updated


def test_rejected_window_exhausts_the_plan_and_names_the_limit() -> None:
    polled = to_quota_status(_usage(LIVE_RATE_LIMITS))
    unified = {
        "five_hour": {"utilization": 1.0, "resetsAt": 1797000000, "status": "rejected"},
        "seven_day": {"utilization": 0.64, "resetsAt": 1797166800, "status": "allowed_warning"},
    }
    updated = apply_rate_limit_event(polled, _event(status="rejected", unifiedWindows=unified))
    plan = updated.pool("plan")
    assert plan is not None
    assert plan.state == "exhausted"
    five_hour, weekly = plan.meters  # The new window comes first, as in the RFD
    assert five_hour == QuotaMeter(
        id="five_hour",
        label="5-hour limit",
        used_percent=100,
        window="PT5H",
        resets_at=datetime.fromtimestamp(1797000000, UTC),
        status="exceeded",
    )
    assert (weekly.used_percent, weekly.status) == (64, "warning")
    exceeded = updated.exceeded("5-hour limit reached")
    assert (exceeded.pool_id, exceeded.meter_id) == ("plan", "five_hour")
    assert exceeded.resets_at == five_hour.resets_at


def test_older_events_report_one_window() -> None:
    polled = to_quota_status(_usage(LIVE_RATE_LIMITS))
    single = apply_rate_limit_event(
        polled, _event(rateLimitType="seven_day_opus", utilization=0.75, resetsAt=1797166800)
    )
    opus = single.pool("seven_day_opus")
    assert opus is not None
    assert opus.label == "Opus weekly"
    assert opus.meters == [_weekly(75, status="ok")]
    assert [p.id for p in single.pools] == [
        "plan",
        "seven_day_fable",
        "seven_day_opus",
        "extra_usage",
    ]
    assert apply_rate_limit_event(polled, _event()) == polled


def test_monthly_spend_cap_in_the_accounts_currency() -> None:
    money = {"currency": "USD", "exponent": 2}
    spend = {
        "enabled": True,
        "used": {"amount_minor": 1240, **money},
        "limit": {"amount_minor": 5000, **money},
        "percent": 24.8,
        "severity": "normal",
    }
    status = to_quota_status(_usage({"limits": [], "spend": spend}))
    [extra] = status.pools
    assert extra.state == "available"
    assert extra.meters == [
        QuotaMeter(
            id="monthly_cap",
            label="Monthly spend limit",
            used_percent=24.8,
            used=12.4,
            limit=50,
            unit="USD",
            window="P1M",
            status="ok",
        )
    ]
    resets = apply_rate_limit_event(
        status, _event(overageStatus="allowed", overageResetsAt=1798761600)
    )
    [cap] = resets.pools[0].meters
    assert cap.resets_at == datetime(2027, 1, 1, tzinfo=UTC)


def test_extra_usage_from_the_older_fields_in_cents() -> None:
    extra = {
        "is_enabled": True,
        "monthly_limit": 5000,
        "used_credits": 1240,
        "utilization": 24.8,
        "currency": "EUR",
    }
    status = to_quota_status(_usage({"extra_usage": extra}))
    [pool] = status.pools
    [cap] = pool.meters
    assert (cap.used, cap.limit, cap.unit) == (12.4, 50, "EUR")
    out_of_credits = apply_rate_limit_event(
        status, _event(overageStatus="rejected", overageDisabledReason="out_of_credits")
    )
    assert out_of_credits.pools[0].state == "exhausted"


def test_extra_usage_amounts_follow_the_currencys_decimal_places() -> None:
    extra = {
        "is_enabled": True,
        "monthly_limit": 5000,
        "used_credits": 1240,
        "utilization": 24.8,
        "currency": "JPY",
        "decimal_places": 0,
    }
    [pool] = to_quota_status(_usage({"extra_usage": extra})).pools
    [cap] = pool.meters
    assert (cap.used, cap.limit, cap.unit) == (1240, 5000, "JPY")


def test_reached_spend_limit_exhausts_extra_usage() -> None:
    extra = {
        "is_enabled": True,
        "monthly_limit": 5000,
        "used_credits": 5000,
        "utilization": 100,
        "currency": "USD",
        "spend_limit_reached": True,
    }
    [pool] = to_quota_status(_usage({"extra_usage": extra})).pools
    assert pool.state == "exhausted"


def test_the_poll_names_why_extra_usage_is_off() -> None:
    def reason(**extra: Any) -> str | None:
        off = {**LIVE_RATE_LIMITS["extra_usage"], **extra}
        polled = to_quota_status(_usage({"extra_usage": off}))
        return polled.pool("extra_usage").description

    assert reason(disabled_reason="org_level_disabled") == "Disabled by your organization"
    assert reason(disabled_reason="some_new_reason") == "Some new reason"
    assert reason(user_disabled=True) == "Turned off"
    assert reason() == "Not enabled"


def test_named_windows_of_older_servers() -> None:
    status = to_quota_status(
        _usage({
            "five_hour": {"utilization": 66, "resets_at": "2026-12-13T13:00:00+00:00"},
            "seven_day": {"utilization": 35, "resets_at": None},
            "seven_day_opus": {"utilization": 100, "resets_at": None},
        })
    )
    assert [(p.id, [m.used_percent for m in p.meters]) for p in status.pools] == [
        ("plan", [66, 35]),
        ("seven_day_opus", [100]),
    ]
    assert status.pools[1].state == "exhausted"


def test_api_keys_have_no_pools() -> None:
    assert to_quota_status(_usage(None, available=False)) == QuotaStatus(plan="max")


async def test_agent_caches_the_poll_and_announces_changes_once() -> None:
    agent = ClaudeCodeAgent(name="cc")
    seen: list[QuotaStatus] = []
    agent.quota_changed.connect(seen.append)
    polled = to_quota_status(_usage(LIVE_RATE_LIMITS))
    await agent._set_quota(polled)
    agent._quota_read_at = time.monotonic()

    await agent.record_rate_limit(_event(**LIVE_EVENT))
    await agent.record_rate_limit(_event(**LIVE_EVENT))  # The same state again: no update
    assert len(seen) == 2
    current = await agent.get_quota_status()  # No CLI needed while the poll is fresh
    assert current == seen[-1]
    extra = current.pool("extra_usage")
    assert extra is not None
    assert extra.description == "Disabled by your organization"


async def test_events_before_any_poll_start_a_snapshot() -> None:
    agent = ClaudeCodeAgent(name="cc")
    await agent.record_rate_limit(_event(rateLimitType="five_hour", utilization=0.2))
    assert agent._quota is not None
    [plan] = agent._quota.pools
    assert [(m.id, m.used_percent) for m in plan.meters] == [("five_hour", 20)]
    assert agent._quota.usage_url == CLAUDE_USAGE_URL
