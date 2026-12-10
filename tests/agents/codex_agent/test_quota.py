"""ChatGPT plan usage of the Codex app-server -> QuotaStatus (ACP's quota RFD)."""

from datetime import UTC, datetime
from typing import Any

from codexed.exceptions import CodexRequestError
from codexed.models import (
    AccountRateLimitsUpdatedMessage,
    GetAccountRateLimitsResponse,
    RateLimitSnapshot,
)
from codexed.models.v2_protocol import TurnError

from agentpool.agents.codex_agent import CodexAgent
from agentpool.agents.codex_agent.quota import (
    CODEX_USAGE_URL,
    merge_snapshot,
    to_quota_status,
)
from agentpool.agents.quota import QuotaMeter, QuotaPool, QuotaStatus


CODEX_BUCKET: dict[str, Any] = {
    "limitId": "codex",
    "limitName": None,
    "planType": "pro",
    "primary": {"usedPercent": 42, "windowDurationMins": 300, "resetsAt": 1797166800},
    "secondary": {"usedPercent": 17, "windowDurationMins": 10080, "resetsAt": 1797598800},
    "credits": {"hasCredits": True, "unlimited": False, "balance": "118.5"},
    "individualLimit": {
        "limit": "150",
        "used": "31.5",
        "remainingPercent": 79,
        "resetsAt": 1798761600,
    },
    "spendControlReached": False,
}
MINI_BUCKET: dict[str, Any] = {
    "limitId": "codex_mini",
    "limitName": "GPT-5 mini",
    "primary": {"usedPercent": 100, "windowDurationMins": 10080, "resetsAt": 1797598800},
    "rateLimitReachedType": "rate_limit_reached",
}
READ = GetAccountRateLimitsResponse.model_validate({
    "rateLimits": CODEX_BUCKET,
    "rateLimitsByLimitId": {"codex": CODEX_BUCKET, "codex_mini": MINI_BUCKET},
})


def _buckets() -> dict[str, RateLimitSnapshot]:
    raw = READ.rate_limits_by_limit_id or {}
    return {k: RateLimitSnapshot.model_validate(v) for k, v in raw.items()}


def test_buckets_and_credits_map_to_pools() -> None:
    status = to_quota_status(_buckets())
    assert (status.plan, status.usage_url) == ("pro", CODEX_USAGE_URL)
    codex, mini, credit_pool = status.pools
    assert codex == QuotaPool(
        id="codex",
        label="Codex",
        state="available",
        meters=[
            QuotaMeter(
                id="primary",
                label="5-hour limit",
                used_percent=42,
                window="PT5H",
                resets_at=datetime.fromtimestamp(1797166800, UTC),
            ),
            QuotaMeter(
                id="secondary",
                label="Weekly limit",
                used_percent=17,
                window="P7D",
                resets_at=datetime.fromtimestamp(1797598800, UTC),
            ),
        ],
    )
    # A primary window of a week: ``window`` says which window a meter is
    assert (mini.label, mini.state, mini.meters[0].window) == ("GPT-5 mini", "exhausted", "P7D")
    assert mini.meters[0].status == "exceeded"
    assert credit_pool == QuotaPool(
        id="credits",
        label="Credits",
        state="available",
        meters=[
            QuotaMeter(id="balance", remaining=118.5, unit="credits"),
            QuotaMeter(
                id="spend_cap",
                label="Monthly spend limit",
                used_percent=21,
                used=31.5,
                limit=150,
                unit="credits",
                window="P1M",
                resets_at=datetime(2027, 1, 1, tzinfo=UTC),
            ),
        ],
    )


def test_free_plan_has_a_30_day_window_and_no_credits() -> None:
    """A real free-plan read (2026-12-10): no credits on the account, so no credits pool."""
    bucket = RateLimitSnapshot.model_validate({
        "limitId": "codex",
        "limitName": None,
        "primary": {"usedPercent": 0, "windowDurationMins": 43200, "resetsAt": 1799514788},
        "secondary": None,
        "credits": {"hasCredits": False, "unlimited": False, "balance": None},
        "individualLimit": None,
        "spendControlReached": False,
        "planType": "free",
    })
    status = to_quota_status({"codex": bucket})
    [codex] = status.pools
    assert (codex.label, codex.state) == ("Codex", "available")
    [meter] = codex.meters
    assert (meter.label, meter.window, meter.used_percent) == ("30-day limit", "P30D", 0)


def test_spent_credits_stay_exhausted() -> None:
    bucket = RateLimitSnapshot.model_validate({
        "limitId": "codex",
        "credits": {"hasCredits": False, "unlimited": False, "balance": "0"},
    })
    [_, credit_pool] = to_quota_status({"codex": bucket}).pools
    assert credit_pool.state == "exhausted"


def test_unlimited_credits_have_no_balance() -> None:
    bucket = RateLimitSnapshot.model_validate({
        "limitId": "codex",
        "credits": {"hasCredits": True, "unlimited": True, "balance": None},
    })
    [_, credit_pool] = to_quota_status({"codex": bucket}).pools
    assert (credit_pool.state, credit_pool.meters) == ("available", [])


def test_sparse_updates_keep_the_values_they_leave_out() -> None:
    old = RateLimitSnapshot.model_validate(CODEX_BUCKET)
    update = RateLimitSnapshot.model_validate({
        "limitId": "codex",
        "primary": {"usedPercent": 55, "windowDurationMins": 300, "resetsAt": 1797166800},
        "credits": None,  # Unavailable in a rolling update, not cleared
    })
    merged = merge_snapshot(old, update)
    assert merged.primary is not None
    assert merged.primary.used_percent == 55
    assert merged.secondary == old.secondary
    assert merged.credits == old.credits
    assert merged.plan_type == "pro"


class _Account:
    def __init__(self, error: Exception | None = None) -> None:
        self.reads = 0
        self._error = error

    async def rate_limits_read(self) -> GetAccountRateLimitsResponse:
        self.reads += 1
        if self._error is not None:
            raise self._error
        return READ


class _Client:
    def __init__(self, account: _Account) -> None:
        self.account = account


def _agent(account: _Account) -> CodexAgent:
    agent = CodexAgent(name="codex")
    agent._client = _Client(account)  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
    return agent


async def test_agent_reads_once_then_merges_updates() -> None:
    account = _Account()
    agent = _agent(account)
    seen: list[QuotaStatus] = []
    agent.quota_changed.connect(seen.append)
    first = await agent.get_quota_status()
    assert await agent.get_quota_status() == first
    assert account.reads == 1  # Notifications keep the snapshot current in between

    update = {"limitId": "codex", "secondary": {"usedPercent": 18, "windowDurationMins": 10080}}
    message = AccountRateLimitsUpdatedMessage.model_validate({
        "method": "account/rateLimits/updated",
        "params": {"rateLimits": update},
    })
    await agent._on_codex_event(message)
    await agent._on_codex_event(message)  # Unchanged: announced once
    assert len(seen) == 2
    codex = seen[-1].pool("codex")
    assert codex is not None
    assert [m.used_percent for m in codex.meters] == [42, 18]
    secondary = codex.meter("secondary")
    assert secondary is not None
    assert secondary.resets_at == datetime.fromtimestamp(1797598800, UTC)  # Kept
    assert [p.id for p in seen[-1].pools] == ["codex", "codex_mini", "credits"]  # All kept
    assert await agent.get_quota_status() == seen[-1]


async def test_api_key_accounts_have_no_pools() -> None:
    error = CodexRequestError(-32600, "chatgpt authentication required to read rate limits")
    agent = _agent(_Account(error))
    assert await agent.get_quota_status() == QuotaStatus()


async def test_usage_limit_failures_name_the_exhausted_bucket() -> None:
    agent = _agent(_Account())
    await agent.get_quota_status()
    error = TurnError.model_validate({
        "message": "You've hit your usage limit.",
        "codexErrorInfo": "usageLimitExceeded",
    })
    event = agent._turn_error_event(error, "run-1")
    assert event.code == "usageLimitExceeded"
    assert event.quota_exceeded is not None
    assert (event.quota_exceeded.pool_id, event.quota_exceeded.meter_id) == (
        "codex_mini",
        "primary",
    )
    other = TurnError.model_validate({"message": "boom", "codexErrorInfo": "serverOverloaded"})
    assert agent._turn_error_event(other, "run-2").quota_exceeded is None
