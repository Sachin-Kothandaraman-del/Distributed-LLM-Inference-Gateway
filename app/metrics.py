"""Prometheus instrumentation.

Every metric carries enough labels to slice by tenant and model in Grafana,
which is what makes per-tenant cost attribution and per-model latency SLOs
possible. Keep cardinality sane: tenant + model + a small fixed status set.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ---- Request lifecycle ---------------------------------------------------
REQUESTS = Counter(
    "gateway_requests_total",
    "Total inference requests received.",
    ["tenant", "model", "status"],  # status: ok|error|rate_limited|quota_exceeded
)

REQUEST_LATENCY = Histogram(
    "gateway_request_latency_seconds",
    "End-to-end gateway latency including cache + upstream.",
    ["tenant", "model"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
)

UPSTREAM_LATENCY = Histogram(
    "gateway_upstream_latency_seconds",
    "Latency of the Groq upstream call only (cache misses).",
    ["model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
)

# ---- Tokens / cost -------------------------------------------------------
TOKENS = Counter(
    "gateway_tokens_total",
    "Tokens processed, split by direction.",
    ["tenant", "model", "direction"],  # direction: prompt|completion
)

COST_USD = Counter(
    "gateway_estimated_cost_usd_total",
    "Estimated upstream spend in USD (prompt+completion priced per model).",
    ["tenant", "model"],
)

# ---- Cache ---------------------------------------------------------------
CACHE_LOOKUPS = Counter(
    "gateway_cache_lookups_total",
    "Semantic cache lookups by outcome.",
    ["result"],  # hit|miss
)

CACHE_SIMILARITY = Histogram(
    "gateway_cache_hit_similarity",
    "Cosine similarity of served cache hits.",
    buckets=(0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 1.0),
)

CACHE_SIZE = Gauge(
    "gateway_cache_entries",
    "Current number of vectors in the FAISS index.",
)

# ---- Rate limit / quota --------------------------------------------------
RATE_LIMITED = Counter(
    "gateway_rate_limited_total",
    "Requests rejected by the token-bucket limiter.",
    ["tenant"],
)

QUOTA_REMAINING = Gauge(
    "gateway_quota_tokens_remaining",
    "Remaining daily token quota per tenant (best-effort snapshot).",
    ["tenant"],
)

# ---- Routing -------------------------------------------------------------
ROUTER_DECISIONS = Counter(
    "gateway_router_decisions_total",
    "Model chosen by the latency-aware router.",
    ["tier", "model"],
)

MODEL_EWMA_LATENCY = Gauge(
    "gateway_model_ewma_latency_seconds",
    "Router's current EWMA latency estimate per model.",
    ["model"],
)

# ---- Batching ------------------------------------------------------------
EMBED_BATCH_SIZE = Histogram(
    "gateway_embed_batch_size",
    "Number of prompts coalesced per embedding batch.",
    buckets=(1, 2, 4, 8, 16, 24, 32),
)
