"""The neutral quota model: which limit a failure names, window durations."""

from datetime import UTC, datetime

from agentpool.agents.quota import QuotaMeter, QuotaPool, QuotaStatus, iso_duration


def _at(hour: int) -> datetime:
    return datetime(2026, 10, 6, hour, tzinfo=UTC)


def _exceeded(meter_id: str, hour: int) -> QuotaMeter:
    return QuotaMeter(id=meter_id, status="exceeded", resets_at=_at(hour))


def test_a_failure_names_the_limit_a_retry_waits_for() -> None:
    """In one pool the window that resets last; across pools the pool that resets first."""
    plan = QuotaPool(
        id="plan",
        state="exhausted",
        meters=[_exceeded("five_hour", 18), _exceeded("seven_day", 20)],
    )
    extra = QuotaPool(id="extra_usage", state="exhausted", meters=[_exceeded("monthly_cap", 19)])
    status = QuotaStatus(pools=[plan, extra])
    assert status.exceeded("limit").meter_id == "monthly_cap"
    only_plan = QuotaStatus(pools=[plan])
    failure = only_plan.exceeded("Weekly limit reached")
    assert (failure.pool_id, failure.meter_id, failure.resets_at) == ("plan", "seven_day", _at(20))
    assert failure.message == "Weekly limit reached"


def test_a_failure_without_an_exceeded_meter_names_no_limit() -> None:
    status = QuotaStatus(pools=[QuotaPool(id="plan", meters=[QuotaMeter(id="five_hour")])])
    failure = status.exceeded("limit")
    assert (failure.pool_id, failure.meter_id, failure.resets_at) == (None, None, None)
    undated = QuotaStatus(pools=[QuotaPool(id="p", meters=[QuotaMeter(id="m", status="exceeded")])])
    assert undated.exceeded("limit").meter_id == "m"


def test_iso_durations() -> None:
    assert [iso_duration(m) for m in (300, 10080, 90, 60)] == ["PT5H", "P7D", "PT90M", "PT1H"]
