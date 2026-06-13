# Multi-Provider LLM Inference Gateway

A multi-tenant inference gateway that fronts **four LLM providers behind one
OpenAI-compatible API** — Groq, OpenAI, Google Gemini, and Anthropic (Claude).
A provider is enabled when its API key is present; otherwise it stays registered
and the router simply skips it. On top of provider routing it adds the
production concerns a raw model endpoint lacks: per-tenant auth, token-bucket
rate limiting, daily quota enforcement, a **semantic cache** (sentence
embeddings + FAISS, scoped per tenant), a **latency-aware cost/SLA router** that
picks the cheapest model meeting your SLA *across providers*, cross-provider
**failover**, and full **Prometheus + Grafana** observability. A built-in
**chat UI** is served at `/`.

```
client ─Bearer key→ [ auth ]→[ rate limit ]→[ quota ]→[ semantic cache ]
                                                            │ miss
                                                            ▼
                                              [ router ] cheapest-within-SLA
                                                            │  across providers
                                                            ▼
  metrics ← [ meter ] ← [ provider ]  ── Groq | OpenAI | Gemini | Claude
                            ▲  └ on error, fail over to next provider
                            └ store in cache
```

Providers speak two wire formats behind one `Provider` interface: Groq, OpenAI,
and Gemini use the **OpenAI Chat Completions** shape (one shared base class);
Anthropic uses its native **/v1/messages** API (its own adapter). The gateway
only ever sees a normalized result, never provider-specific JSON. The chat
endpoint itself is **OpenAI-compatible**, so existing SDKs point at the gateway
by changing only `base_url`.

---

## Why these pieces

| Resume capability | Where it lives |
|---|---|
| Multi-provider abstraction (Groq/OpenAI/Gemini/Claude) + cross-provider failover | `app/providers/` (`base.py`, `manager.py`, per-provider adapters) |
| Multi-tenant gateway, token-bucket rate limiting, per-tenant quota | `app/auth.py`, `app/rate_limit.py` (atomic Redis Lua), `app/quota.py` |
| Semantic caching (sentence embeddings + FAISS), scoped per tenant/tier | `app/cache/semantic_cache.py` |
| Dynamic request batching | `app/batching/batcher.py` |
| Latency-aware router selecting models by cost/SLA across providers | `app/router/model_router.py`, `app/router/registry.py` |
| Feedback routing: typed disapproval auto-escalates to a higher-quality model | `app/intent.py`, `app/router/model_router.py` (`escalate`) |
| Persistent conversation history + multi-turn context | `app/conversations.py` (Redis) |
| Prometheus + Grafana instrumentation | `app/metrics.py`, `monitoring/` |
| Built-in chat UI (history sidebar) | `app/web/index.html` |

### A note on batching vs. vLLM

The original design used vLLM, where *continuous batching* of token generation
happens inside the model server. With hosted providers as the backend (Groq,
OpenAI, Gemini, Anthropic), decode-time batching is handled server-side. So in
this gateway the batchable local work is the **embedding step** (coalescing many
cache-key embeddings into one forward pass) plus **single-flight coalescing** of
identical in-flight upstream requests. That's an honest adaptation of the idea
to the new backend.

---

## Quickstart (Docker Compose)

```bash
cp .env.example .env
#   set GROQ_API_KEY=gsk_...   (get one at https://console.groq.com)
#   optionally also set OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY —
#   any you leave blank stay disabled and are skipped by the router.

docker compose up --build
#   brings up: gateway (:8000), redis, prometheus (:9090), grafana (:3000)
#   the one-shot `seed` service creates two demo tenants
```

Then open the **chat UI** at <http://localhost:8000> — it shows which providers
are configured, lets you pick a tier or pin a specific model, and displays the
provider/model/cost/cache metadata for every reply.

Demo tenants (created by `scripts/seed_tenants.py`):

| tenant | API key | rps / burst | daily quota | tiers |
|---|---|---|---|---|
| `acme`  | `sk-acme-demo-key`  | 5 / 20 | 2,000,000 | fast, balanced, quality |
| `hobby` | `sk-hobby-demo-key` | 1 / 3  | 100,000   | fast only |

Send a request:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-acme-demo-key" \
  -H "Content-Type: application/json" \
  -d '{
        "tier": "fast",
        "messages": [{"role":"user","content":"What is the capital of France?"}]
      }' | jq
```

Response includes gateway metadata:

```json
{
  "model": "llama-3.1-8b-instant",
  "choices": [{ "message": {"role":"assistant","content":"Paris."}, "finish_reason":"stop" }],
  "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
  "cached": false,
  "routed_from_tier": "fast",
  "estimated_cost_usd": 0.00000084
}
```

Fire the scripted demo (cache hit on a paraphrase, tier routing, rate-limit trip):

```bash
docker compose exec gateway python -m scripts.demo
```

Open Grafana at <http://localhost:3000> (anonymous viewer enabled; admin/admin)
— the **LLM Inference Gateway** dashboard is auto-provisioned.

---

## API

### `POST /v1/chat/completions`

| field | type | notes |
|---|---|---|
| `model` | string? | Pin a specific Groq model. If omitted, the router chooses. |
| `tier` | `fast`\|`balanced`\|`quality`? | Class of service. Defaults to `balanced`. |
| `sla_ms` | number? | Max acceptable p95 latency; overrides the tier's budget. |
| `messages` | array | Standard chat messages. |
| `temperature` | number | `0.0` enables single-flight request coalescing. |
| `max_tokens` | int? | Forwarded upstream. |
| `cache` | bool | Allow serving from / writing to the semantic cache. Default `true`. |

Auth: `Authorization: Bearer <key>` or `X-API-Key: <key>`.

The response carries gateway metadata including `provider` and `model` (which
provider/model actually served the request), `routed_from_tier`, `cached` +
`cache_similarity`, and `estimated_cost_usd`.

Other endpoints: `GET /` (chat UI), `GET /v1/providers` (which providers are
configured + their catalogue; public), `GET /v1/models` (authed),
`GET /healthz`, `GET /readyz`, `GET /metrics`.

---

## How the router decides

1. **Explicit `model`** that the tenant's tier allows, and whose provider is
   configured → used directly (no failover).
2. Otherwise pick a budget: `sla_ms` if given, else the tier's target p95
   (`fast` 1.5s, `balanced` 4s, `quality` 15s).
3. Among candidate models **across all enabled providers** (the chosen tier and
   any cheaper allowed tier) whose **observed** latency fits the budget, choose
   the **cheapest** by blended $/1M tokens.
4. If nothing fits the SLA, fall back to the lowest-latency candidate so the
   request still succeeds.
5. The router returns an **ordered candidate list**; if the chosen upstream
   errors, the gateway fails over to the next — preferring a *different
   provider* — before giving up.

Observed latency is an **EWMA** updated from every upstream call
(`LATENCY_EWMA_ALPHA`), so routing adapts to live conditions instead of static
guesses. The catalogue (`app/router/registry.py`) carries each provider's
published pricing and is reconciled per-provider against `GET /models` at
startup.

Default catalogue (USD / 1M tokens) — only models whose provider has a key are
routable; the rest show in `/v1/models` as `available: false`:

| provider | model | tier | input | output |
|---|---|---|---|---|
| groq | `llama-3.1-8b-instant` | fast | 0.05 | 0.08 |
| groq | `openai/gpt-oss-120b` | balanced | 0.15 | 0.60 |
| groq | `llama-3.3-70b-versatile` | quality | 0.59 | 0.79 |
| openai | `gpt-4o-mini` | fast | 0.15 | 0.60 |
| openai | `gpt-4.1` | quality | 2.00 | 8.00 |
| gemini | `gemini-2.0-flash` | fast | 0.10 | 0.40 |
| gemini | `gemini-2.5-pro` | quality | 1.25 | 10.00 |
| anthropic | `claude-haiku-4-5` | fast | 1.00 | 5.00 |
| anthropic | `claude-sonnet-4-6` | balanced | 3.00 | 15.00 |
| anthropic | `claude-opus-4-8` | quality | 5.00 | 25.00 |

> Abridged — see `app/router/registry.py` for the full list. Providers rotate
> models and prices; treat the table as a default and verify current values at
> each provider's pricing page.

---

## Semantic cache

On each request the prompt is embedded with `all-MiniLM-L6-v2` (384-d,
L2-normalized) and searched against a FAISS `IndexFlatIP` (inner product on
normalized vectors == cosine similarity). A neighbor at or above
`CACHE_SIMILARITY_THRESHOLD` (default `0.92`) whose payload is still live in
Redis is served as a hit. Vectors live in FAISS (persisted to
`FAISS_INDEX_PATH`); response payloads live in Redis with a TTL so memory stays
bounded and stale answers expire.

Tune the threshold to taste: lower = more hits but looser matches; higher =
stricter. The headline ~35% hit rate / ~40% cost reduction depends heavily on
how repetitive your traffic is.

---

## Metrics (Prometheus)

`gateway_requests_total{tenant,model,status}`,
`gateway_request_latency_seconds`, `gateway_upstream_latency_seconds{model}`,
`gateway_tokens_total{tenant,model,direction}`,
`gateway_estimated_cost_usd_total{tenant,model}`,
`gateway_cache_lookups_total{result}`, `gateway_cache_hit_similarity`,
`gateway_cache_entries`, `gateway_rate_limited_total{tenant}`,
`gateway_quota_tokens_remaining{tenant}`,
`gateway_router_decisions_total{tier,model}`,
`gateway_model_ewma_latency_seconds{model}`, `gateway_embed_batch_size`.

The Grafana dashboard plots token throughput, cache hit rate, per-model p95,
spend-by-tenant, router selection mix, and rate-limit rejections.

---

## Kubernetes

```bash
kubectl apply -f k8s/00-config.yaml      # namespace, ConfigMap, Secret (set GROQ_API_KEY!)
kubectl apply -f k8s/10-redis.yaml
kubectl apply -f k8s/20-gateway.yaml     # Deployment (3 replicas) + Service + HPA
```

The token bucket and quota counters live in shared Redis, so the limit is
consistent across replicas. **FAISS caveat:** each pod keeps its own in-memory
vector index (Redis payloads are shared, so a hit on any pod still resolves).
For a globally shared vector index across replicas, swap the per-pod FAISS index
for a dedicated vector DB (Qdrant / Milvus) — the `SemanticCache` interface is
the single seam to change.

---

## Local development & tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# unit tests (no heavy deps needed; cache disabled)
CACHE_ENABLED=false GROQ_API_KEY=test pytest tests/ -v

# run the app directly (needs a local Redis on :6379)
GROQ_API_KEY=gsk_... uvicorn app.main:app --reload
python -m scripts.seed_tenants
```

---

## Configuration

All settings are environment-driven (`app/config.py`); see `.env.example` for
the full list with defaults. Key ones: `GROQ_API_KEY`, `REDIS_URL`,
`CACHE_SIMILARITY_THRESHOLD`, `CACHE_TTL_S`, `DEFAULT_RATE_RPS`,
`DEFAULT_RATE_BURST`, `DEFAULT_DAILY_TOKEN_QUOTA`, `LATENCY_EWMA_ALPHA`,
`DEFAULT_TIER`.

## Project layout

```
app/
  main.py                 FastAPI app, endpoints, admission control, UI serving
  gateway.py              request pipeline orchestration + cross-provider failover
  config.py  schemas.py   settings (per-provider keys) + Pydantic models
  auth.py                 API-key -> tenant resolution
  rate_limit.py           Redis Lua token bucket (EVALSHA + EVAL fallback)
  quota.py                daily token quota
  metrics.py              Prometheus metrics
  redis_client.py         shared async Redis pool
  cache/semantic_cache.py embeddings + FAISS + Redis payloads (scoped per tenant/tier)
  batching/batcher.py     async embedding micro-batcher
  router/registry.py      multi-provider model catalogue + pricing + provider gating
  router/model_router.py  latency-aware cost/SLA router (ordered candidates)
  providers/base.py       Provider interface + OpenAI-compat base + single-flight coalescing
  providers/manager.py    instantiates + gates providers by API key, dispatches by name
  providers/{groq,openai,gemini}_provider.py   OpenAI-compatible adapters
  providers/anthropic_provider.py              native /v1/messages adapter
  web/index.html          built-in chat UI
k8s/                      ConfigMap/Secret, Redis, Deployment/Service/HPA
monitoring/               prometheus.yml + Grafana provisioning & dashboard
scripts/                  seed_tenants.py, demo.py
tests/                    unit tests
```

## License

MIT (sample/portfolio project).
