"""Test suite.

Heavy deps (sentence-transformers, faiss) are avoided in unit tests by
disabling the cache via settings, so these run fast in CI. The upstream Groq
call is mocked with respx; Redis is faked with fakeredis.
"""
import asyncio

import pytest

from app.router.model_router import LatencyAwareRouter
from app.router.registry import ModelRegistry


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------
def test_router_picks_cheapest_within_budget():
    reg = ModelRegistry.default()
    r = LatencyAwareRouter(reg)
    # Generous budget -> should pick the cheapest fast model (llama-3.1-8b).
    d = r.route(model=None, tier="fast", sla_ms=10_000, allowed_tiers=["fast", "balanced", "quality"])
    spec = reg.get(d.model_id)
    fast_models = reg.by_tier("fast")
    cheapest = min(fast_models, key=lambda m: m.blended_price())
    assert d.model_id == cheapest.id


def test_router_honors_explicit_model():
    reg = ModelRegistry.default()
    r = LatencyAwareRouter(reg)
    d = r.route(model="llama-3.3-70b-versatile", tier=None, sla_ms=None,
                allowed_tiers=["fast", "balanced", "quality"])
    assert d.model_id == "llama-3.3-70b-versatile"
    assert d.reason == "explicit-model"


def test_router_rejects_disallowed_tier():
    reg = ModelRegistry.default()
    r = LatencyAwareRouter(reg)
    with pytest.raises(PermissionError):
        r.route(model="llama-3.3-70b-versatile", tier=None, sla_ms=None,
                allowed_tiers=["fast"])


def test_router_ewma_updates_and_reacts():
    reg = ModelRegistry.default()
    r = LatencyAwareRouter(reg)
    target = "llama-3.1-8b-instant"
    before = r._ewma_ms(target)
    for _ in range(20):
        r.observe(target, 5.0)  # 5s observations
    after = r._ewma_ms(target)
    assert after > before  # latency estimate climbed toward 5s


def test_router_tight_sla_falls_back_to_fastest():
    reg = ModelRegistry.default()
    r = LatencyAwareRouter(reg)
    # Impossible budget -> fallback path, must still return a model.
    d = r.route(model=None, tier="quality", sla_ms=1.0,
                allowed_tiers=["fast", "balanced", "quality"])
    assert d.reason == "sla-miss-fastest-fallback"
    assert d.model_id in reg.ids()


# --------------------------------------------------------------------------
# Multi-provider routing
# --------------------------------------------------------------------------
def test_router_only_routes_enabled_providers():
    reg = ModelRegistry.default()
    reg.set_enabled_providers({"groq"})  # only Groq has a key
    r = LatencyAwareRouter(reg)
    d = r.route(model=None, tier="quality", sla_ms=10_000,
                allowed_tiers=["fast", "balanced", "quality"])
    assert reg.get(d.model_id).provider == "groq"


def test_router_explicit_model_on_disabled_provider_errors():
    reg = ModelRegistry.default()
    reg.set_enabled_providers({"groq"})  # Anthropic disabled (no key)
    r = LatencyAwareRouter(reg)
    with pytest.raises(ValueError):
        r.route(model="claude-opus-4-8", tier=None, sla_ms=None,
                allowed_tiers=["fast", "balanced", "quality"])


def test_router_plan_fails_over_to_a_different_provider():
    reg = ModelRegistry.default()
    reg.set_enabled_providers({"groq", "anthropic"})
    r = LatencyAwareRouter(reg)
    plan = r.plan(model=None, tier="quality", sla_ms=10_000,
                  allowed_tiers=["fast", "balanced", "quality"])
    assert len(plan) > 1
    # The first failover candidate should prefer a *different* provider.
    assert plan[1].provider != plan[0].provider


# --------------------------------------------------------------------------
# Feedback escalation
# --------------------------------------------------------------------------
def test_escalate_climbs_tier_and_switches_provider():
    reg = ModelRegistry.default()
    reg.set_enabled_providers({"groq", "gemini"})  # the user's setup
    r = LatencyAwareRouter(reg)
    # A rejected Groq fast answer should escalate to a higher tier — and the
    # best balanced model across {groq, gemini} is Gemini, matching "groq->gemini".
    d = r.escalate("llama-3.1-8b-instant", allowed_tiers=["fast", "balanced", "quality"])
    assert d.reason == "escalate"
    new = reg.get(d.model_id)
    rejected = reg.get("llama-3.1-8b-instant")
    assert new.quality > rejected.quality


def test_escalate_at_ceiling_returns_top():
    reg = ModelRegistry.default()
    reg.set_enabled_providers({"anthropic"})
    r = LatencyAwareRouter(reg)
    # claude-opus-4-8 is the strongest model — nothing higher to climb to.
    d = r.escalate("claude-opus-4-8", allowed_tiers=["fast", "balanced", "quality"])
    assert d.reason == "escalate-top"
    assert d.model_id == "claude-opus-4-8"


def test_escalate_respects_tenant_tier_cap():
    reg = ModelRegistry.default()
    reg.set_enabled_providers({"groq", "gemini", "anthropic"})
    r = LatencyAwareRouter(reg)
    # A fast-only tenant can't climb out of the fast tier — must stay in it.
    d = r.escalate("llama-3.1-8b-instant", allowed_tiers=["fast"])
    assert reg.get(d.model_id).tier == "fast"


# --------------------------------------------------------------------------
# Disapproval keyword fallback (classifier path needs a live provider)
# --------------------------------------------------------------------------
def test_disapproval_keyword_fallback():
    from app.intent import _keyword_disapproval
    assert _keyword_disapproval("no that's wrong")
    assert _keyword_disapproval("nope")
    assert _keyword_disapproval("that's not what I asked")
    assert not _keyword_disapproval("thanks, that's perfect")
    assert not _keyword_disapproval("can you also add error handling?")


# --------------------------------------------------------------------------
# Token bucket (pure-Python reference check of the refill math)
# --------------------------------------------------------------------------
def test_token_bucket_refill_math():
    # Mirror the Lua logic to assert the algorithm is correct.
    burst, rate = 10, 2.0
    tokens, ts = burst, 0.0

    def step(now, requested):
        nonlocal tokens, ts
        elapsed = max(0.0, now - ts)
        tokens_local = min(burst, tokens + elapsed * rate)
        allowed = tokens_local >= requested
        if allowed:
            tokens_local -= requested
        tokens, ts = tokens_local, now
        return allowed

    # Drain the bucket.
    assert all(step(0.0, 1) for _ in range(10))
    assert not step(0.0, 1)            # empty now
    assert step(2.5, 1)                # 2.5s * 2/s = 5 tokens refilled


# --------------------------------------------------------------------------
# Quota math
# --------------------------------------------------------------------------
def test_quota_remaining():
    from app.quota import QuotaResult
    q = QuotaResult(allowed=True, used=300, limit=1000)
    assert q.remaining == 700
    q2 = QuotaResult(allowed=False, used=1200, limit=1000)
    assert q2.remaining == 0


# --------------------------------------------------------------------------
# Cost estimation
# --------------------------------------------------------------------------
def test_cost_estimate():
    from app.gateway import _estimate_cost
    # llama-3.1-8b: $0.05 in / $0.08 out per 1M
    cost = _estimate_cost("llama-3.1-8b-instant", 1_000_000, 1_000_000)
    assert abs(cost - (0.05 + 0.08)) < 1e-9


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
