"""Central configuration for the inference gateway.

All settings are environment-driven so the same image runs unchanged in
docker-compose and Kubernetes. Values here are deliberately conservative
defaults; production overrides come from the ConfigMap / Secret.
"""
from __future__ import annotations

import os
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ---- Service ---------------------------------------------------------
    app_name: str = "llm-inference-gateway"
    environment: str = Field(default="dev")
    log_level: str = Field(default="INFO")
    host: str = "0.0.0.0"
    port: int = 8000

    # ---- Providers -------------------------------------------------------
    # Each provider is enabled only if its API key is present. Groq, OpenAI,
    # and Gemini all speak the OpenAI-compatible Chat Completions wire format
    # (Gemini via its OpenAI-compat endpoint); Anthropic uses its native
    # /v1/messages API. A provider with no key stays registered but is skipped
    # by the router and reported as "available with a key" to the UI.
    groq_api_key: str = Field(default="", description="GROQ_API_KEY")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1")

    openai_api_key: str = Field(default="", description="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1")

    gemini_api_key: str = Field(default="", description="GEMINI_API_KEY")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai"
    )

    anthropic_api_key: str = Field(default="", description="ANTHROPIC_API_KEY")
    anthropic_base_url: str = Field(default="https://api.anthropic.com/v1")
    anthropic_version: str = Field(default="2023-06-01")

    upstream_timeout_s: float = 60.0
    upstream_max_retries: int = 2

    # ---- Redis -----------------------------------------------------------
    redis_url: str = Field(default="redis://localhost:6379/0")

    # ---- Rate limiting (token bucket, per tenant) ------------------------
    # Defaults applied when a tenant has no explicit override.
    default_rate_rps: float = 5.0          # steady-state requests/sec
    default_rate_burst: int = 20           # bucket capacity

    # ---- Quota (per tenant, sliding daily token budget) ------------------
    default_daily_token_quota: int = 2_000_000

    # ---- Semantic cache --------------------------------------------------
    cache_enabled: bool = True
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_dim: int = 384               # all-MiniLM-L6-v2 output dim
    cache_similarity_threshold: float = 0.92  # cosine sim required for a hit
    cache_ttl_s: int = 3600                # entries expire from Redis after this
    cache_max_entries: int = 50_000        # FAISS index soft cap before pruning
    faiss_index_path: str = Field(default="/data/faiss/index.bin")

    # ---- Dynamic batching (embedding micro-batcher) ----------------------
    batch_max_size: int = 32
    batch_max_delay_ms: int = 8            # max time a request waits to batch

    # ---- Routing ---------------------------------------------------------
    # EWMA smoothing for observed per-model latency (0..1, higher = more reactive)
    latency_ewma_alpha: float = 0.3
    # When no SLA is given, this tier is used.
    default_tier: str = "balanced"

    # ---- Chat UI ---------------------------------------------------------
    # Tenant API key the bundled UI uses to authenticate to the gateway. This is
    # the gateway's own per-tenant key (NOT a provider key) — the server injects
    # it into the page so the UI works without anyone pasting a key. Defaults to
    # the seeded `acme` demo tenant.
    ui_api_key: str = Field(default="sk-acme-demo-key")

    # ---- Conversations + feedback routing --------------------------------
    # Conversations are persisted in Redis so history survives reloads and the
    # gateway knows which model produced each answer (needed to escalate above
    # it). Entries expire after this TTL so storage stays bounded.
    conversation_ttl_s: int = 60 * 60 * 24 * 30  # 30 days
    # When on, a typed expression of dissatisfaction (detected by a cheap LLM
    # classifier) auto-reroutes the turn to a higher-quality model.
    disapproval_detection: bool = True

    @property
    def is_prod(self) -> bool:
        return self.environment.lower() in {"prod", "production"}


@lru_cache
def get_settings() -> Settings:
    return Settings()


# Convenience module-level singleton.
settings = get_settings()
