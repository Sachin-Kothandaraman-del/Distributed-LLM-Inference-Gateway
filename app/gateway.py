"""Gateway orchestration — the request pipeline.

Conversation-aware flow for a chat completion (rate-limit + quota pre-checks
happen in the route handler before we get here):

    load conversation history (Redis) ─> build full context
        ▼
    persist the new user turn
        ▼
    is the new message disapproval of the last answer?  (cheap LLM classifier)
        │ yes → escalate above the model that produced the last answer
        │ no  → route normally by tier/SLA/cost
        ▼
    semantic cache lookup (skipped when escalating)
        │ miss
        ▼
    provider.chat ─> with cross-provider failover
        ▼
    meter tokens + cost, update EWMA, store in cache, persist the assistant turn
        ▼
    return completion (+ conversation_id, escalation metadata)
"""
from __future__ import annotations

import time
import uuid
from typing import List, Optional

from app import conversations
from app.cache.semantic_cache import semantic_cache
from app.config import settings
from app.intent import is_disapproval
from app.metrics import (
    COST_USD,
    REQUEST_LATENCY,
    REQUESTS,
    ROUTER_DECISIONS,
    TOKENS,
)
from app.providers.base import UpstreamError
from app.providers.manager import provider_manager
from app.quota import quota_manager
from app.router.model_router import router
from app.router.registry import registry
from app.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    TenantConfig,
    Usage,
)


def _estimate_cost(model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
    spec = registry.get(model_id)
    if spec is None:
        return 0.0
    return (
        prompt_tokens / 1_000_000 * spec.input_price
        + completion_tokens / 1_000_000 * spec.output_price
    )


def _cache_scope(req: ChatCompletionRequest, tenant: TenantConfig) -> str:
    """Cache namespace. Scoping by tenant prevents one tenant's answer from
    being served to another (data isolation); scoping by the requested tier
    prevents a cheap-tier answer satisfying a quality-tier request."""
    tier = req.tier or settings.default_tier
    return f"{tenant.tenant_id}|{tier}"


def _last_user_text(msgs: List[ChatMessage]) -> Optional[str]:
    for m in reversed(msgs):
        if m.role == "user":
            return m.content
    return None


async def handle_chat(
    req: ChatCompletionRequest, tenant: TenantConfig
) -> ChatCompletionResponse:
    started = time.perf_counter()

    # ---- 1. Conversation: load history, establish id --------------------------
    conv_id = req.conversation_id
    history: List[dict] = []
    if conv_id:
        conv = await conversations.get(tenant.tenant_id, conv_id)
        if conv is None:
            conv_id = None  # stale id — start a fresh conversation
        else:
            history = conv["messages"]
    if not conv_id:
        first = _last_user_text(req.messages) or "New chat"
        conv_id = await conversations.create(tenant.tenant_id, first)

    history_msgs = [ChatMessage(role=t["role"], content=t["content"]) for t in history]
    context_msgs = history_msgs + list(req.messages)

    # Persist the incoming user turn(s) before answering.
    for m in req.messages:
        await conversations.append_turn(
            tenant.tenant_id, conv_id, {"role": m.role, "content": m.content}
        )

    # ---- 2. Disapproval detection → escalation decision -----------------------
    escalate = False
    escalated_from: Optional[str] = None
    prev_assistant = next((t for t in reversed(history) if t["role"] == "assistant"), None)
    new_user_text = _last_user_text(req.messages)
    if (
        settings.disapproval_detection
        and req.model is None  # an explicit model pin overrides auto-escalation
        and prev_assistant is not None
        and new_user_text
        and await is_disapproval(prev_assistant.get("content", ""), new_user_text)
    ):
        escalate = True
        escalated_from = prev_assistant.get("model")

    scope = _cache_scope(req, tenant)
    use_cache = req.cache and not escalate  # never serve a cached answer on a redo

    # ---- 3. Semantic cache ----------------------------------------------------
    if use_cache:
        hit = await semantic_cache.lookup(context_msgs, scope)
        if hit is not None:
            payload, sim = hit
            model_id = payload["model"]
            usage = payload["usage"]
            TOKENS.labels(tenant.tenant_id, model_id, "prompt").inc(usage["prompt_tokens"])
            TOKENS.labels(tenant.tenant_id, model_id, "completion").inc(usage["completion_tokens"])
            REQUESTS.labels(tenant.tenant_id, model_id, "ok").inc()
            REQUEST_LATENCY.labels(tenant.tenant_id, model_id).observe(
                time.perf_counter() - started
            )
            await conversations.append_turn(
                tenant.tenant_id, conv_id,
                {"role": "assistant", "content": payload["content"],
                 "model": model_id, "provider": payload.get("provider"), "cached": True},
            )
            return ChatCompletionResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
                created=int(time.time()),
                model=model_id,
                provider=payload.get("provider"),
                choices=[ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=payload["content"]),
                    finish_reason="cached",
                )],
                usage=Usage(**usage),
                cached=True,
                cache_similarity=sim,
                conversation_id=conv_id,
            )

    # ---- 4. Route (escalate on disapproval, else cheapest-within-SLA) ---------
    if escalate:
        candidates = [router.escalate(escalated_from, tenant.allowed_tiers)]
    else:
        candidates = router.plan(
            model=req.model, tier=req.tier, sla_ms=req.sla_ms,
            allowed_tiers=tenant.allowed_tiers,
        )

    # ---- 5. Upstream call, with cross-provider failover -----------------------
    result = None
    decision = None
    last_error: Optional[UpstreamError] = None
    for cand in candidates:
        provider = provider_manager.get(cand.provider)
        try:
            result, upstream_latency = await provider.chat(
                model=cand.model_id,
                messages=context_msgs,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            )
        except UpstreamError as exc:
            last_error = exc
            REQUESTS.labels(tenant.tenant_id, cand.model_id, "error").inc()
            continue
        decision = cand
        router.observe(cand.model_id, upstream_latency)
        break

    if result is None or decision is None:
        raise last_error or UpstreamError(502, "no provider could serve the request")

    model_id = decision.model_id
    ROUTER_DECISIONS.labels(tier=decision.tier, model=model_id).inc()

    # ---- 6. Meter tokens, cost, quota -----------------------------------------
    TOKENS.labels(tenant.tenant_id, model_id, "prompt").inc(result.prompt_tokens)
    TOKENS.labels(tenant.tenant_id, model_id, "completion").inc(result.completion_tokens)
    cost = _estimate_cost(model_id, result.prompt_tokens, result.completion_tokens)
    COST_USD.labels(tenant.tenant_id, model_id).inc(cost)
    await quota_manager.consume(tenant.tenant_id, result.total_tokens)

    # ---- 7. Cache (not on a redo) + persist the assistant turn ----------------
    if use_cache:
        await semantic_cache.store(
            context_msgs, scope,
            {
                "model": model_id,
                "provider": decision.provider,
                "content": result.content,
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.total_tokens,
                },
            },
        )
    await conversations.append_turn(
        tenant.tenant_id, conv_id,
        {"role": "assistant", "content": result.content, "model": model_id,
         "provider": decision.provider, "escalated": escalate},
    )

    REQUESTS.labels(tenant.tenant_id, model_id, "ok").inc()
    REQUEST_LATENCY.labels(tenant.tenant_id, model_id).observe(time.perf_counter() - started)

    return ChatCompletionResponse(
        id=result.upstream_id or f"chatcmpl-{uuid.uuid4().hex[:24]}",
        created=int(time.time()),
        model=model_id,
        provider=decision.provider,
        choices=[ChatChoice(
            index=0,
            message=ChatMessage(role="assistant", content=result.content),
            finish_reason=result.finish_reason,
        )],
        usage=Usage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
        ),
        cached=False,
        routed_from_tier=decision.tier,
        estimated_cost_usd=round(cost, 8),
        conversation_id=conv_id,
        escalated=escalate,
        escalated_from=escalated_from,
    )
