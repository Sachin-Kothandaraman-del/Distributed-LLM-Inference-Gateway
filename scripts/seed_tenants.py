"""Seed a couple of demo tenants into Redis so the gateway works immediately.

Usage:
    python -m scripts.seed_tenants
Run after Redis is up. Idempotent.
"""
import asyncio

from app.auth import upsert_tenant
from app.redis_client import close_redis
from app.schemas import TenantConfig

TENANTS = [
    TenantConfig(
        tenant_id="acme",
        api_key="sk-acme-demo-key",
        rate_rps=5.0,
        rate_burst=20,
        daily_token_quota=2_000_000,
        allowed_tiers=["fast", "balanced", "quality"],
    ),
    TenantConfig(
        tenant_id="hobby",
        api_key="sk-hobby-demo-key",
        rate_rps=1.0,
        rate_burst=3,
        daily_token_quota=100_000,
        allowed_tiers=["fast"],  # cheap tier only
    ),
]


async def main() -> None:
    for t in TENANTS:
        await upsert_tenant(t)
        print(f"seeded tenant={t.tenant_id} key={t.api_key} tiers={t.allowed_tiers}")
    await close_redis()


if __name__ == "__main__":
    asyncio.run(main())
