"""FastAPI entrypoint for the multi-provider inference gateway."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import conversations
from app.auth import require_tenant
from app.cache.semantic_cache import semantic_cache
from app.config import settings
from app.gateway import handle_chat
from app.metrics import QUOTA_REMAINING, RATE_LIMITED, REQUESTS
from app.providers.base import UpstreamError
from app.providers.manager import provider_manager
from app.quota import quota_manager
from app.rate_limit import rate_limiter
from app.redis_client import close_redis, get_redis
from app.router.registry import registry
from app.schemas import ChatCompletionRequest, ChatCompletionResponse, TenantConfig

logging.basicConfig(level=settings.log_level)
log = logging.getLogger("gateway")

_WEB_DIR = os.path.join(os.path.dirname(__file__), "web")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm providers (only those with an API key actually open a client).
    await provider_manager.startup()
    enabled = provider_manager.enabled_names()
    registry.set_enabled_providers(enabled)
    log.info("Enabled providers: %s", sorted(enabled) or "(none — set an API key)")

    await semantic_cache.startup()

    # Reconcile each enabled provider's catalogue against its live model list.
    for provider, upstream_ids in (await provider_manager.discover()).items():
        if not upstream_ids:
            continue  # discovery is best-effort; keep the static catalogue
        catalogue_ids = {m.id for m in registry.all() if m.provider == provider}
        # Safety net: if the live list shares NO ids with our catalogue it's
        # almost certainly an id-format mismatch or API quirk, not a truly empty
        # catalogue — skip rather than silently disabling a configured provider.
        if catalogue_ids and not (catalogue_ids & set(upstream_ids)):
            log.warning(
                "Skipping %s reconcile: live ids don't overlap catalogue (e.g. %s)",
                provider, list(upstream_ids)[:3],
            )
            continue
        removed = registry.reconcile(provider, set(upstream_ids))
        if removed:
            log.warning("Dropped %s models not served upstream: %s", provider, removed)
    log.info("Gateway ready. Routable models: %s", [m.id for m in registry.routable()])
    try:
        yield
    finally:
        await semantic_cache.shutdown()
        await provider_manager.shutdown()
        await close_redis()


app = FastAPI(title=settings.app_name, version="2.0.0", lifespan=lifespan)

if os.path.isdir(_WEB_DIR):
    app.mount("/static", StaticFiles(directory=_WEB_DIR), name="static")


# --------------------------------------------------------------------------
# Admission control dependency: rate limit + quota, layered after auth.
# --------------------------------------------------------------------------
async def admit(tenant: TenantConfig = Depends(require_tenant)) -> TenantConfig:
    rl = await rate_limiter.acquire(tenant.tenant_id, tenant.rate_rps, tenant.rate_burst)
    if not rl.allowed:
        RATE_LIMITED.labels(tenant.tenant_id).inc()
        REQUESTS.labels(tenant.tenant_id, "none", "rate_limited").inc()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded.",
            headers={"Retry-After": str(max(1, int(rl.retry_after_s) + 1))},
        )

    q = await quota_manager.check(tenant.tenant_id, tenant.daily_token_quota)
    QUOTA_REMAINING.labels(tenant.tenant_id).set(q.remaining)
    if not q.allowed:
        REQUESTS.labels(tenant.tenant_id, "none", "quota_exceeded").inc()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Daily token quota exhausted ({q.used}/{q.limit}).",
        )
    return tenant


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def index():
    path = os.path.join(_WEB_DIR, "index.html")
    if not os.path.exists(path):
        return JSONResponse({"detail": "UI not bundled"}, status_code=404)
    with open(path, "r", encoding="utf-8") as f:
        html = f.read()
    # Inject the gateway tenant key from server config so the UI authenticates
    # without asking the user to paste one.
    html = html.replace("__GATEWAY_API_KEY__", settings.ui_api_key)
    return HTMLResponse(html)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/readyz")
async def readyz():
    try:
        await get_redis().ping()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"redis unavailable: {exc}")
    return {
        "status": "ready",
        "providers": sorted(provider_manager.enabled_names()),
        "models": [m.id for m in registry.routable()],
    }


@app.get("/v1/providers")
async def list_providers():
    """Public: which providers are configured + their catalogue. Drives the UI's
    provider pills and model picker. Exposes no secrets."""
    return {"object": "list", "data": provider_manager.status()}


@app.get("/v1/models")
async def list_models(_: TenantConfig = Depends(require_tenant)):
    enabled = provider_manager.enabled_names()
    return {
        "object": "list",
        "data": [
            {
                "id": m.id,
                "object": "model",
                "provider": m.provider,
                "tier": m.tier,
                "available": m.provider in enabled,
                "input_price_per_1m": m.input_price,
                "output_price_per_1m": m.output_price,
                "context_window": m.context_window,
                "vision": m.vision,
            }
            for m in registry.all()
        ],
    }


@app.get("/v1/conversations")
async def list_conversations(tenant: TenantConfig = Depends(require_tenant)):
    return {"object": "list", "data": await conversations.list_for(tenant.tenant_id)}


@app.get("/v1/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: str, tenant: TenantConfig = Depends(require_tenant)
):
    conv = await conversations.get(tenant.tenant_id, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    return conv


@app.delete("/v1/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str, tenant: TenantConfig = Depends(require_tenant)
):
    await conversations.delete(tenant.tenant_id, conversation_id)
    return {"deleted": conversation_id}


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    req: ChatCompletionRequest,
    tenant: TenantConfig = Depends(admit),
):
    if req.stream:
        # Streaming is intentionally out of scope for the cache/route demo;
        # return a clear error rather than silently ignoring the flag.
        raise HTTPException(status_code=400, detail="stream=true not supported by gateway.")
    try:
        return await handle_chat(req, tenant)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except UpstreamError as exc:
        raise HTTPException(status_code=exc.status_code or 502, detail=exc.detail)


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    log.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": "internal error"})
