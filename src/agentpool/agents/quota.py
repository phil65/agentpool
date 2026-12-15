"""Account quota of an agent backend: pools of usage with their meters.

A neutral model of what a backend reports about the quota of the account it uses (plan
windows, per-model allowances, credits, spend caps), shaped like ACP's quota RFD
(``quota/status``): a snapshot is an ordered list of pools, each with its meters. Every
value is optional: a backend reports what its provider reports and makes up nothing.

Backends map their provider's data here (``claude_code_agent/quota.py``,
``codex_agent/quota.py``); servers map it to their protocol (ACP ``quota/status``,
OpenCode's usage meters).
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal


QuotaPoolState = Literal["available", "exhausted", "unavailable"]
"""Whether a pool can be used: usable, used up (until a meter resets), or not usable for
another reason (a setting, a policy)."""

QuotaMeterStatus = Literal["ok", "warning", "exceeded"]
"""How close a meter is to its limit."""

FULL_PERCENT = 100


@dataclass(frozen=True, kw_only=True)
class QuotaMeter:
    """One measurement of a pool: a 5-hour window, a weekly window, a balance, a spend cap."""

    id: str
    """Unique within its pool and stable, e.g. ``five_hour``, ``primary`` or ``balance``."""
    label: str | None = None
    """Name to show, e.g. ``5-hour limit``."""
    used_percent: float | None = None
    """Share of the limit used, 0-100 (above 100 when the provider reports overuse)."""
    used: float | None = None
    """Amount used in the current window or period, in ``unit``."""
    limit: float | None = None
    """Size of the limit, in ``unit`` (None: not reported, not unlimited)."""
    remaining: float | None = None
    """Amount left, in ``unit`` (e.g. a balance)."""
    unit: str | None = None
    """ISO 4217 currency code (amounts in its main unit) or a lowercase unit (``credits``)."""
    window: str | None = None
    """Length of the window or period as an ISO 8601 duration, e.g. ``PT5H`` or ``P7D``."""
    resets_at: datetime | None = None
    """When the window or period resets."""
    status: QuotaMeterStatus | None = None
    """How close the meter is to its limit, as the provider (or the backend) judges it."""


@dataclass(frozen=True, kw_only=True)
class QuotaPool:
    """An allowance usage counts against: a plan, a model's allowance, credits, extra usage."""

    id: str
    """Unique within the snapshot and stable, e.g. ``plan``, ``codex`` or ``credits``."""
    label: str | None = None
    """Name to show, e.g. ``Plan usage``."""
    description: str | None = None
    """Short text shown with the label, e.g. why the pool is unavailable."""
    state: QuotaPoolState | None = None
    """Whether the pool can be used now (None: not known)."""
    meters: list[QuotaMeter] = field(default_factory=list)
    """The pool's meters, in display order (can be empty)."""
    url: str | None = None
    """Page where the user can see or manage this pool's usage, when it has its own
    (else :attr:`QuotaStatus.usage_url`). Open it only on a user action."""

    def meter(self, meter_id: str) -> QuotaMeter | None:
        """The meter with this ID, if the pool has one."""
        return next((m for m in self.meters if m.id == meter_id), None)


@dataclass(frozen=True, kw_only=True)
class QuotaStatus:
    """A snapshot of every pool the backend knows about, in display order.

    Empty when the backend has no quota data for its account (e.g. an API key).
    Snapshots compare equal when nothing changed, which is what decides whether
    :attr:`BaseAgent.quota_changed <agentpool.agents.base_agent.BaseAgent.quota_changed>`
    fires.
    """

    pools: list[QuotaPool] = field(default_factory=list)
    plan: str | None = None
    """Plan name, e.g. ``max`` or ``pro`` (not part of ACP's snapshot)."""
    usage_url: str | None = None
    """Page where the user can see and manage their usage (in ACP: each pool's ``url``)."""

    def pool(self, pool_id: str) -> QuotaPool | None:
        """The pool with this ID, if the snapshot has one."""
        return next((p for p in self.pools if p.id == pool_id), None)

    def exceeded(self, message: str) -> QuotaExceeded:
        """The limit that stops a request now, for a failure with ``message``.

        Among the exhausted pools' exceeded meters: within a pool the one that resets
        last (all of them must reset), across pools the pool that resets first (the first
        that can be used again). Without an exceeded meter, the failure names no limit.
        """
        candidates: list[tuple[datetime, QuotaPool, QuotaMeter]] = []
        undated: list[tuple[QuotaPool, QuotaMeter]] = []
        for pool in self.pools:
            exceeded = [m for m in pool.meters if m.status == "exceeded"]
            if not exceeded:
                continue
            dated = [m for m in exceeded if m.resets_at is not None]
            if dated:
                last = max(dated, key=lambda m: m.resets_at or _EPOCH)
                candidates.append((last.resets_at or _EPOCH, pool, last))
            else:
                undated.append((pool, exceeded[0]))
        if candidates:
            resets_at, pool, meter = min(candidates, key=lambda c: c[0])
            return QuotaExceeded(
                message=message, pool_id=pool.id, meter_id=meter.id, resets_at=resets_at
            )
        if undated:
            pool, meter = undated[0]
            return QuotaExceeded(message=message, pool_id=pool.id, meter_id=meter.id)
        return QuotaExceeded(message=message)


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, kw_only=True)
class QuotaExceeded:
    """A turn failed because a quota limit was reached (ACP's ``-32003`` error)."""

    message: str
    """What the backend said, e.g. ``5-hour limit reached``."""
    pool_id: str | None = None
    """The pool whose limit was reached (a pool of the backend's snapshot)."""
    meter_id: str | None = None
    """The meter whose limit was reached, in that pool."""
    resets_at: datetime | None = None
    """When the limit resets, if known."""


def iso_duration(minutes: int) -> str:
    """A window length in minutes as an ISO 8601 duration: ``300`` -> ``PT5H``."""
    if minutes > 0 and minutes % (24 * 60) == 0:
        return f"P{minutes // (24 * 60)}D"
    if minutes > 0 and minutes % 60 == 0:
        return f"PT{minutes // 60}H"
    return f"PT{minutes}M"


def from_timestamp(seconds: float) -> datetime:
    """A Unix timestamp as an aware datetime, to the second."""
    return datetime.fromtimestamp(round(seconds), UTC)


def parse_time(value: str) -> datetime:
    """An ISO 8601 timestamp, rounded to the second.

    Providers report the same reset with and without fractions (Claude's usage endpoint
    says ``12:59:59.82``, its rate limit events ``13:00:00``): rounding keeps snapshots
    from changing when only the source changed.
    """
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return from_timestamp(parsed.timestamp())


def pool_state(meters: list[QuotaMeter]) -> QuotaPoolState:
    """``exhausted`` while a meter is exceeded, else ``available``."""
    return "exhausted" if any(m.status == "exceeded" for m in meters) else "available"
