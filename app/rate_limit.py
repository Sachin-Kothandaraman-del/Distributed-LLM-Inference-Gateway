"""Distributed token-bucket rate limiter.

The bucket is evaluated atomically inside Redis via a Lua script so that
multiple gateway replicas share one consistent limit per tenant. State is two
fields (`tokens`, `ts`) under `ratelimit:<tenant>`, refilled lazily based on
elapsed wall-clock time. This is the classic token-bucket: capacity = burst,
refill rate = rps.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from redis.exceptions import NoScriptError, ResponseError

from app.redis_client import get_redis

# KEYS[1] = bucket key
# ARGV[1] = rate (tokens/sec), ARGV[2] = burst (capacity),
# ARGV[3] = now (seconds, float), ARGV[4] = requested tokens, ARGV[5] = ttl
_LUA = """
local key = KEYS[1]
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts = tonumber(data[2])

if tokens == nil then
  tokens = burst
  ts = now
end

local elapsed = math.max(0, now - ts)
tokens = math.min(burst, tokens + elapsed * rate)

local allowed = 0
if tokens >= requested then
  tokens = tokens - requested
  allowed = 1
end

redis.call('HMSET', key, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', key, ttl)

-- seconds until enough tokens for the request (0 if allowed)
local wait = 0
if allowed == 0 then
  wait = (requested - tokens) / rate
end
return {allowed, tokens, wait}
"""


@dataclass
class RateLimitResult:
    allowed: bool
    remaining: float
    retry_after_s: float


class RateLimiter:
    def __init__(self) -> None:
        # SHA1 of the script body. After the first EVAL, Redis caches the script
        # under exactly this digest, so subsequent EVALSHA calls hit the cache.
        # Computing it locally avoids a separate SCRIPT LOAD round-trip.
        self._sha = hashlib.sha1(_LUA.encode()).hexdigest()

    async def _run_script(self, r, key: str, args: list):
        try:
            return await r.evalsha(self._sha, 1, key, *args)
        except NoScriptError:
            # Script not in cache (cold start / failover) -> EVAL runs + caches it.
            return await r.eval(_LUA, 1, key, *args)
        except ResponseError as exc:
            # Backend without SCRIPT/EVALSHA support -> fall back to EVAL.
            if "unknown command" in str(exc).lower() or "evalsha" in str(exc).lower():
                return await r.eval(_LUA, 1, key, *args)
            raise

    async def acquire(
        self, tenant_id: str, rate: float, burst: int, cost: int = 1
    ) -> RateLimitResult:
        r = get_redis()
        key = f"ratelimit:{tenant_id}"
        now = time.time()
        # TTL: enough to fully refill an idle bucket, then expire to free memory.
        ttl = int(burst / max(rate, 0.001)) + 60
        allowed, remaining, wait = await self._run_script(
            r, key, [rate, burst, now, cost, ttl]
        )
        return RateLimitResult(bool(allowed), float(remaining), float(wait))


rate_limiter = RateLimiter()
