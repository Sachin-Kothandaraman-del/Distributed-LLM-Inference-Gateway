"""Latency-aware, cost-minimizing, multi-provider router.

Given a request the router picks a concrete (provider, model). Inputs:
  * an explicit `model` (honored if known and its provider is enabled);
  * else a `tier` (fast/balanced/quality) and/or an `sla_ms` latency budget.

Policy: among candidate models (across *all enabled providers*) whose observed
p95-ish latency fits the budget, choose the cheapest (blended $/1M tokens). If
none fit, fall back to the fastest candidate so we still answer. Observed
latency is an EWMA updated from every upstream call, so routing adapts to live
conditions instead of static guesses.

`plan()` returns an ordered list of candidates (best first) so the gateway can
fail over to the next-best — preferring a *different* provider — when an
upstream errors. `route()` returns just the primary and exists mainly for unit
tests and tooling.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import List, Optional

from app.config import settings
from app.metrics import MODEL_EWMA_LATENCY
from app.router.registry import TIER_SLA_MS, ModelRegistry, ModelSpec, registry


@dataclass
class RouteDecision:
    model_id: str
    provider: str
    tier: str
    reason: str


class LatencyAwareRouter:
    def __init__(self, reg: ModelRegistry) -> None:
        self._reg = reg
        self._lock = threading.Lock()
        # Seed EWMA latency (seconds) from typical_tps assuming ~300 output tok.
        self._ewma: dict[str, float] = {}
        for m in reg.all():
            seed = 0.3 + (300.0 / max(m.typical_tps, 1.0))  # ttft + gen time approx
            self._ewma[m.id] = seed
            MODEL_EWMA_LATENCY.labels(model=m.id).set(seed)

    def observe(self, model_id: str, latency_s: float) -> None:
        a = settings.latency_ewma_alpha
        with self._lock:
            prev = self._ewma.get(model_id, latency_s)
            new = a * latency_s + (1 - a) * prev
            self._ewma[model_id] = new
        MODEL_EWMA_LATENCY.labels(model=model_id).set(new)

    def _ewma_ms(self, model_id: str) -> float:
        # Inflate EWMA mean toward a rough p95 with a fixed multiplier.
        return self._ewma.get(model_id, 1.0) * 1000.0 * 1.5

    def plan(
        self,
        model: Optional[str],
        tier: Optional[str],
        sla_ms: Optional[float],
        allowed_tiers: List[str],
    ) -> List[RouteDecision]:
        # 1. Explicit, known model wins — no failover (the caller pinned it).
        if model:
            spec = self._reg.get(model)
            if spec is None:
                raise ValueError(f"Unknown model '{model}'. Known: {self._reg.ids()}")
            if spec.tier not in allowed_tiers:
                raise PermissionError(f"Tenant not allowed to use tier '{spec.tier}'.")
            if not self._reg.is_routable(spec):
                raise ValueError(
                    f"Model '{model}' is served by provider '{spec.provider}', "
                    f"which is not configured (missing API key)."
                )
            return [RouteDecision(spec.id, spec.provider, spec.tier, "explicit-model")]

        chosen_tier = tier or settings.default_tier
        if chosen_tier not in allowed_tiers:
            for t in ("quality", "balanced", "fast"):
                if t in allowed_tiers:
                    chosen_tier = t
                    break

        budget = sla_ms if sla_ms is not None else TIER_SLA_MS.get(chosen_tier, 4000.0)

        # Candidate pool: the chosen tier plus any cheaper tier that's allowed,
        # across all enabled providers, so we can downshift to a cheaper model
        # that still meets the SLA.
        tier_order = ["fast", "balanced", "quality"]
        max_idx = tier_order.index(chosen_tier)
        candidate_tiers = [t for t in tier_order[: max_idx + 1] if t in allowed_tiers]
        candidates: List[ModelSpec] = []
        for t in candidate_tiers:
            candidates.extend(self._reg.routable_by_tier(t))
        if not candidates:
            candidates = self._reg.routable()
        if not candidates:
            raise ValueError("No providers are configured (set at least one API key).")

        with self._lock:
            fitting = [c for c in candidates if self._ewma_ms(c.id) <= budget]
            misses = [c for c in candidates if self._ewma_ms(c.id) > budget]

        # Best-first ordering:
        #   * models that fit the SLA, cheapest first;
        #   * then models that miss the SLA, fastest first (best-effort).
        fitting.sort(key=lambda c: c.blended_price())
        misses.sort(key=lambda c: self._ewma_ms(c.id))
        ordered = fitting + misses

        primary_reason = (
            f"cheapest-within-{budget:.0f}ms" if fitting else "sla-miss-fastest-fallback"
        )
        decisions: List[RouteDecision] = []
        for i, c in enumerate(ordered):
            reason = primary_reason if i == 0 else "failover"
            decisions.append(RouteDecision(c.id, c.provider, chosen_tier, reason))

        # Prefer failing over to a *different* provider before retrying another
        # model from the same one (true multi-provider resilience).
        if len(decisions) > 1:
            primary = decisions[0]
            rest = decisions[1:]
            rest.sort(key=lambda d: d.provider == primary.provider)
            decisions = [primary] + rest
        return decisions

    def route(
        self,
        model: Optional[str],
        tier: Optional[str],
        sla_ms: Optional[float],
        allowed_tiers: List[str],
    ) -> RouteDecision:
        return self.plan(model, tier, sla_ms, allowed_tiers)[0]

    def escalate(self, from_model_id: Optional[str], allowed_tiers: List[str]) -> RouteDecision:
        """Pick a higher-quality model than `from_model_id` — used when the user
        rejects an answer. Climb to the next allowed tier and take its
        highest-quality model (a meaningful jump, often to another provider,
        e.g. groq → gemini). If no higher tier is available, pick the best model
        strictly better than the rejected one within the allowed tiers; if none,
        we're already at the top, so return the best available."""
        tier_order = ["fast", "balanced", "quality"]
        prev = self._reg.get(from_model_id) if from_model_id else None
        prev_tier = prev.tier if prev else "fast"
        prev_q = prev.quality if prev else -1
        prev_idx = tier_order.index(prev_tier) if prev_tier in tier_order else 0

        # 1. Climb to the next allowed tier above the rejected model's tier.
        for t in tier_order[prev_idx + 1:]:
            if t not in allowed_tiers:
                continue
            pool = self._reg.routable_by_tier(t)
            if pool:
                best = max(pool, key=lambda m: m.quality)
                return RouteDecision(best.id, best.provider, best.tier, "escalate")

        # 2. No higher tier available — best strictly-better model in allowed tiers.
        better = [
            m for m in self._reg.routable()
            if m.tier in allowed_tiers and m.quality > prev_q
        ]
        if better:
            best = max(better, key=lambda m: m.quality)
            return RouteDecision(best.id, best.provider, best.tier, "escalate")

        # 3. Already at the ceiling — return the strongest available.
        pool = [m for m in self._reg.routable() if m.tier in allowed_tiers] or self._reg.routable()
        if not pool:
            raise ValueError("No providers are configured (set at least one API key).")
        best = max(pool, key=lambda m: m.quality)
        return RouteDecision(best.id, best.provider, best.tier, "escalate-top")


router = LatencyAwareRouter(registry)
