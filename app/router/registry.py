"""Model registry: the multi-provider catalogue.

Each `ModelSpec` carries the `provider` that serves it, so the router can pick
the cheapest model that meets an SLA *across all enabled providers*. Prices are
USD per 1M tokens. Because providers rotate their catalogues and pricing, treat
this as a default and reconcile against each provider's `GET /models` at
startup (see providers/manager.py + main.py).

`tier` groups models into rough quality bands ("fast" / "balanced" / "quality")
so callers can ask for a class of service instead of pinning a model + provider.
`typical_tps` is an output-tokens-per-second estimate used purely to seed the
latency-aware router before live measurements accumulate.

Only models whose provider is *enabled* (has an API key) are routable. The full
catalogue is still exposed (e.g. via `/v1/models`) so the UI can show what would
become available with a key.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass(frozen=True)
class ModelSpec:
    id: str                       # model id as the provider's API expects it
    provider: str                 # "groq" | "openai" | "gemini" | "anthropic"
    tier: str                     # "fast" | "balanced" | "quality"
    input_price: float            # USD / 1M input tokens
    output_price: float           # USD / 1M output tokens
    context_window: int
    typical_tps: float            # seed estimate, output tok/s
    vision: bool = False
    # Rough general-capability score (0-100), seeded from public leaderboards.
    # Used as the escalation ladder when a user rejects an answer, and for any
    # future quality-aware routing. Treat as a tunable default.
    quality: int = 60

    def blended_price(self, in_out_ratio: float = 3.0) -> float:
        """Rough blended $/1M assuming `in_out_ratio` input:output tokens."""
        total = in_out_ratio + 1.0
        return (self.input_price * in_out_ratio + self.output_price) / total


# Default catalogue. Keep ordered cheap -> expensive within each tier.
# Prices verified mid-2026; providers rotate models, so verify current
# IDs/prices at each provider's pricing page.
_DEFAULT_MODELS: List[ModelSpec] = [
    # ---- Groq (open-weight models on LPUs; configured by default) ----
    ModelSpec("llama-3.1-8b-instant", "groq", "fast", 0.05, 0.08, 131_072, 840.0, quality=55),
    ModelSpec("gemma2-9b-it", "groq", "fast", 0.20, 0.20, 8_192, 500.0, quality=52),
    ModelSpec("openai/gpt-oss-20b", "groq", "fast", 0.10, 0.50, 131_072, 1000.0, quality=60),
    ModelSpec("qwen/qwen3-32b", "groq", "balanced", 0.29, 0.59, 131_072, 400.0, quality=68),
    ModelSpec("openai/gpt-oss-120b", "groq", "balanced", 0.15, 0.60, 131_072, 500.0, quality=72),
    ModelSpec("llama-3.3-70b-versatile", "groq", "quality", 0.59, 0.79, 131_072, 394.0, quality=74),
    ModelSpec(
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "groq", "quality", 0.11, 0.34, 131_072, 460.0, vision=True, quality=70,
    ),

    # ---- OpenAI (key-gated) ----
    ModelSpec("gpt-4o-mini", "openai", "fast", 0.15, 0.60, 128_000, 90.0, vision=True, quality=71),
    ModelSpec("gpt-4.1-mini", "openai", "balanced", 0.40, 1.60, 1_047_576, 80.0, vision=True, quality=78),
    ModelSpec("gpt-4.1", "openai", "quality", 2.00, 8.00, 1_047_576, 70.0, vision=True, quality=88),
    ModelSpec("gpt-4o", "openai", "quality", 2.50, 10.00, 128_000, 80.0, vision=True, quality=85),

    # ---- Google Gemini (key-gated, via OpenAI-compat endpoint) ----
    ModelSpec("gemini-2.0-flash-lite", "gemini", "fast", 0.075, 0.30, 1_048_576, 200.0, vision=True, quality=62),
    ModelSpec("gemini-2.0-flash", "gemini", "fast", 0.10, 0.40, 1_048_576, 180.0, vision=True, quality=70),
    ModelSpec("gemini-2.5-flash", "gemini", "balanced", 0.30, 2.50, 1_048_576, 150.0, vision=True, quality=80),
    ModelSpec("gemini-2.5-pro", "gemini", "quality", 1.25, 10.00, 1_048_576, 120.0, vision=True, quality=90),

    # ---- Anthropic / Claude (key-gated, native Messages API) ----
    ModelSpec("claude-haiku-4-5", "anthropic", "fast", 1.00, 5.00, 200_000, 120.0, vision=True, quality=76),
    ModelSpec("claude-sonnet-4-6", "anthropic", "balanced", 3.00, 15.00, 1_000_000, 90.0, vision=True, quality=90),
    ModelSpec("claude-opus-4-8", "anthropic", "quality", 5.00, 25.00, 1_000_000, 70.0, vision=True, quality=96),
]

# SLA tiers expressed as a target p95 latency budget (ms) for the LLM call.
# The router prefers the cheapest model whose observed p95 fits the budget.
TIER_SLA_MS: Dict[str, float] = {
    "fast": 1500.0,
    "balanced": 4000.0,
    "quality": 15000.0,
}


@dataclass
class ModelRegistry:
    models: Dict[str, ModelSpec] = field(default_factory=dict)
    # Providers the router may route to (those with an API key). Defaults to
    # every provider in the catalogue so unit tests and tooling see the full
    # set; main.py narrows it to actually-enabled providers at startup.
    enabled_providers: Set[str] = field(default_factory=set)

    @classmethod
    def default(cls) -> "ModelRegistry":
        models = {m.id: m for m in _DEFAULT_MODELS}
        return cls(models=models, enabled_providers={m.provider for m in models.values()})

    def get(self, model_id: str) -> ModelSpec | None:
        return self.models.get(model_id)

    def by_tier(self, tier: str) -> List[ModelSpec]:
        return [m for m in self.models.values() if m.tier == tier]

    def all(self) -> List[ModelSpec]:
        return list(self.models.values())

    def ids(self) -> List[str]:
        return list(self.models.keys())

    # ---- provider gating -------------------------------------------------
    def set_enabled_providers(self, providers: Set[str]) -> None:
        self.enabled_providers = set(providers)

    def is_routable(self, spec: ModelSpec) -> bool:
        return spec.provider in self.enabled_providers

    def routable(self) -> List[ModelSpec]:
        """Models whose provider is enabled — the router's candidate universe."""
        return [m for m in self.models.values() if m.provider in self.enabled_providers]

    def routable_by_tier(self, tier: str) -> List[ModelSpec]:
        return [m for m in self.routable() if m.tier == tier]

    def reconcile(self, provider: str, available_ids: Set[str]) -> List[str]:
        """Drop catalogue entries for `provider` that it no longer serves.

        Returns the removed ids (for logging). We never *add* unknown ids
        automatically because we lack pricing/latency metadata for them.
        """
        removed = [
            mid
            for mid, spec in self.models.items()
            if spec.provider == provider and mid not in available_ids
        ]
        for mid in removed:
            self.models.pop(mid, None)
        return removed


registry = ModelRegistry.default()
