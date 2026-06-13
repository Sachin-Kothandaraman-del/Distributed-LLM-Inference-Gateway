"""Multi-tenancy: API-key -> tenant resolution and per-tenant config.

Tenant configs live in Redis under `tenant:cfg:<tenant_id>` and a reverse
index `apikey:<key>` -> tenant_id. A small in-process TTL cache avoids a Redis
round-trip on every request on the hot path. Seeding is done by
scripts/seed_tenants.py so the demo works out of the box.
"""
from __future__ import annotations

import json
import time
from typing import Dict, Optional, Tuple

from fastapi import Header, HTTPException, status

from app.config import settings
from app.redis_client import get_redis
from app.schemas import TenantConfig

_APIKEY_PREFIX = "apikey:"
_CFG_PREFIX = "tenant:cfg:"

# tiny local cache: api_key -> (TenantConfig, expires_at)
_local: Dict[str, Tuple[TenantConfig, float]] = {}
_LOCAL_TTL = 30.0


async def upsert_tenant(cfg: TenantConfig) -> None:
    r = get_redis()
    pipe = r.pipeline()
    pipe.set(_CFG_PREFIX + cfg.tenant_id, cfg.model_dump_json())
    pipe.set(_APIKEY_PREFIX + cfg.api_key, cfg.tenant_id)
    await pipe.execute()
    _local.pop(cfg.api_key, None)


async def _load_tenant(api_key: str) -> Optional[TenantConfig]:
    r = get_redis()
    tenant_id = await r.get(_APIKEY_PREFIX + api_key)
    if not tenant_id:
        return None
    raw = await r.get(_CFG_PREFIX + tenant_id)
    if not raw:
        return None
    return TenantConfig(**json.loads(raw))


async def resolve_tenant(api_key: str) -> Optional[TenantConfig]:
    now = time.monotonic()
    cached = _local.get(api_key)
    if cached and cached[1] > now:
        return cached[0]
    cfg = await _load_tenant(api_key)
    if cfg:
        _local[api_key] = (cfg, now + _LOCAL_TTL)
    return cfg


def _extract_key(authorization: Optional[str], x_api_key: Optional[str]) -> Optional[str]:
    if x_api_key:
        return x_api_key.strip()
    if authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return authorization.strip()
    return None


async def require_tenant(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> TenantConfig:
    """FastAPI dependency that authenticates the caller and returns its config."""
    api_key = _extract_key(authorization, x_api_key)
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Send 'Authorization: Bearer <key>' or 'X-API-Key'.",
        )
    cfg = await resolve_tenant(api_key)
    if cfg is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key.")
    return cfg
