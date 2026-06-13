"""Per-tenant daily token quota.

A counter keyed by tenant + UTC date is incremented after each successful
upstream call by the number of total tokens consumed. The key auto-expires
after ~25h so quotas reset daily without a cron job. We check *before*
admitting a request (soft pre-check against remaining) and reconcile the true
usage *after* the response, since token counts aren't known until completion.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from app.redis_client import get_redis


def _day_key(tenant_id: str) -> str:
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    return f"quota:{tenant_id}:{today}"


@dataclass
class QuotaResult:
    allowed: bool
    used: int
    limit: int

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)


class QuotaManager:
    async def check(self, tenant_id: str, limit: int) -> QuotaResult:
        """Pre-admission check: reject if the tenant is already at/over budget."""
        used_raw = await get_redis().get(_day_key(tenant_id))
        used = int(used_raw) if used_raw else 0
        return QuotaResult(allowed=used < limit, used=used, limit=limit)

    async def consume(self, tenant_id: str, tokens: int) -> int:
        """Record actual usage after a call. Returns new running total."""
        r = get_redis()
        key = _day_key(tenant_id)
        pipe = r.pipeline()
        pipe.incrby(key, tokens)
        pipe.expire(key, 90_000)  # ~25h
        new_total, _ = await pipe.execute()
        return int(new_total)


quota_manager = QuotaManager()
