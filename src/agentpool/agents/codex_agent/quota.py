"""ChatGPT plan usage of the Codex app-server as a ``QuotaStatus`` (ACP's quota RFD).

Read with ``account/rateLimits/read`` (one snapshot per metered ``limitId``); the
``account/rateLimits/updated`` notifications of each turn are sparse and are merged into
those buckets (:func:`merge_snapshot`). Pools:

- One per ``limitId`` (e.g. ``codex``), labelled with ``limitName``: meters ``primary``
  and ``secondary`` (usually 5 hours and a week; ``window`` says which).
- ``credits`` ("Credits"): meter ``balance`` (``remaining``, omitted when unlimited) and
  ``spend_cap`` ("Monthly spend limit", the per-user spend limit).
"""

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from agentpool.agents.quota import (
    FULL_PERCENT,
    QuotaMeter,
    QuotaPool,
    QuotaStatus,
    from_timestamp,
    iso_duration,
    pool_state,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from codexed.models import (
        CreditsSnapshot,
        RateLimitSnapshot,
        RateLimitWindow,
    )
    from codexed.models.v2_protocol import SpendControlLimitSnapshot

    from agentpool.agents.quota import QuotaPoolState


CODEX_USAGE_URL = "https://chatgpt.com/codex/settings/usage"
DEFAULT_LIMIT_ID = "codex"
CREDITS = "credits"


def limit_id(snapshot: RateLimitSnapshot) -> str:
    """The bucket a snapshot is about (older servers send none: the ``codex`` bucket)."""
    return snapshot.limit_id or DEFAULT_LIMIT_ID


def _merged[M: BaseModel](old: M | None, update: M) -> M:
    """``old`` with the values ``update`` carries (absent and null values are kept)."""
    if old is None:
        return update
    changed: dict[str, Any] = {}
    for name in update.model_fields_set:
        value = getattr(update, name)
        if value is None:
            continue
        previous = getattr(old, name)
        is_model = isinstance(value, BaseModel) and isinstance(previous, type(value))
        changed[name] = _merged(previous, value) if is_model else value
    return old.model_copy(update=changed)


def merge_snapshot(old: RateLimitSnapshot | None, update: RateLimitSnapshot) -> RateLimitSnapshot:
    """A bucket with the values a sparse ``account/rateLimits/updated`` carries.

    Values the update leaves out (or sends as null: "unavailable in a rolling update")
    are kept, also within a window.
    """
    return _merged(old, update)


def _window_label(minutes: int | None) -> str | None:
    """A meter's label from its window: ``5-hour limit``, ``Weekly limit``, ``30-day limit``."""
    if not minutes:
        return None
    if minutes == 7 * 24 * 60:
        return "Weekly limit"
    if minutes % (24 * 60) == 0:
        return f"{minutes // (24 * 60)}-day limit"
    if minutes % 60 == 0:
        return f"{minutes // 60}-hour limit"
    return f"{minutes}-minute limit"


def _meter(meter_id: str, window: RateLimitWindow) -> QuotaMeter:
    percent = float(window.used_percent)
    minutes = window.window_duration_mins
    return QuotaMeter(
        id=meter_id,
        label=_window_label(minutes),
        used_percent=percent,
        window=iso_duration(minutes) if minutes else None,
        resets_at=from_timestamp(window.resets_at) if window.resets_at else None,
        status="exceeded" if percent >= FULL_PERCENT else None,
    )


def _bucket_pool(snapshot: RateLimitSnapshot) -> QuotaPool:
    meters = [
        _meter(meter_id, window)
        for meter_id, window in (("primary", snapshot.primary), ("secondary", snapshot.secondary))
        if window is not None
    ]
    # The limit-reached reason names the bucket whose limit stops requests
    state: QuotaPoolState = "exhausted" if snapshot.rate_limit_reached_type else pool_state(meters)
    key = limit_id(snapshot)
    label = snapshot.limit_name or ("Codex" if key == DEFAULT_LIMIT_ID else None)
    return QuotaPool(id=key, label=label, state=state, meters=meters)


def _spend_cap(limit: SpendControlLimitSnapshot) -> QuotaMeter:
    used_percent = float(100 - limit.remaining_percent)
    return QuotaMeter(
        id="spend_cap",
        label="Monthly spend limit",
        used_percent=used_percent,
        used=float(limit.used),
        limit=float(limit.limit),
        unit="credits",
        window="P1M",
        resets_at=from_timestamp(limit.resets_at),
        status="exceeded" if used_percent >= FULL_PERCENT else None,
    )


def _credits_pool(
    account: CreditsSnapshot | None,
    spend: SpendControlLimitSnapshot | None,
    *,
    spend_reached: bool,
) -> QuotaPool | None:
    if account is None and spend is None:
        return None
    if (
        spend is None
        and account is not None
        and not (account.has_credits or account.unlimited)
        and account.balance is None
    ):
        return None  # No credits on this account (e.g. the free plan): nothing applies
    meters: list[QuotaMeter] = []
    if account is not None and not account.unlimited and account.balance is not None:
        meters.append(QuotaMeter(id="balance", remaining=float(account.balance), unit="credits"))
    if spend is not None:
        meters.append(_spend_cap(spend))
    state: QuotaPoolState | None
    if spend_reached or any(m.status == "exceeded" for m in meters):
        state = "exhausted"
    elif account is None:
        state = None
    elif account.has_credits or account.unlimited:
        state = "available"
    else:
        state = "exhausted"
    return QuotaPool(id=CREDITS, label="Credits", state=state, meters=meters)


def to_quota_status(buckets: Mapping[str, RateLimitSnapshot]) -> QuotaStatus:
    """One pool per bucket (in the server's order), then the account's credits."""
    snapshots = list(buckets.values())
    pools = [_bucket_pool(s) for s in snapshots]
    # Credits and the spend limit belong to the account: any bucket may carry them
    account = next((s.credits for s in snapshots if s.credits is not None), None)
    spend = next((s.individual_limit for s in snapshots if s.individual_limit), None)
    reached = any(s.spend_control_reached for s in snapshots)
    if (credits_pool := _credits_pool(account, spend, spend_reached=reached)) is not None:
        pools.append(credits_pool)
    plan = next((s.plan_type for s in snapshots if s.plan_type), None)
    return QuotaStatus(pools=pools, plan=plan, usage_url=CODEX_USAGE_URL if pools else None)
