"""Anthropic (Claude) upstream client.

Unlike Groq/OpenAI/Gemini, Anthropic is NOT OpenAI-compatible: it uses the
native Messages API (`POST /v1/messages`) with a different request and response
shape. This adapter is the "second family" the provider abstraction exists for
— it maps our normalized request to Anthropic's wire format and maps the
response back to a `ChatResult`, so the gateway never sees the difference.

Key wire differences handled here:
  * auth via `x-api-key` + `anthropic-version` headers (not bearer);
  * `system` is a top-level field, not a message role;
  * `max_tokens` is required;
  * the response carries `content` as a list of blocks and usage as
    `input_tokens` / `output_tokens`.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.config import settings
from app.metrics import UPSTREAM_LATENCY
from app.providers.base import ChatResult, Provider, UpstreamError
from app.schemas import ChatMessage

# Anthropic requires max_tokens; use this when the caller doesn't pin one.
_DEFAULT_MAX_TOKENS = 1024


class AnthropicProvider(Provider):
    name = "anthropic"

    def _headers(self) -> Dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": settings.anthropic_version,
            "content-type": "application/json",
        }

    async def chat(self, model, messages, temperature=0.7, max_tokens=None):
        if self._client is None:
            raise UpstreamError(503, f"provider '{self.name}' is not configured", self.name)

        # Anthropic takes the system prompt as a top-level field, and only
        # user/assistant turns in `messages`.
        system_txt = "\n".join(m.content for m in messages if m.role == "system")
        convo = [
            {"role": ("assistant" if m.role == "assistant" else "user"), "content": m.content}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        body: Dict[str, Any] = {
            "model": model,
            "messages": convo,
            "max_tokens": max_tokens or _DEFAULT_MAX_TOKENS,
            "temperature": temperature,
        }
        if system_txt:
            body["system"] = system_txt

        last_exc: Optional[Exception] = None
        for attempt in range(settings.upstream_max_retries + 1):
            start = time.perf_counter()
            try:
                resp = await self._client.post("/messages", json=body)
                latency = time.perf_counter() - start
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt < settings.upstream_max_retries:
                        await asyncio.sleep(0.25 * (2 ** attempt))
                        continue
                    raise UpstreamError(resp.status_code, resp.text[:300], self.name)
                if resp.status_code >= 400:
                    raise UpstreamError(resp.status_code, resp.text[:300], self.name)
                UPSTREAM_LATENCY.labels(model=model).observe(latency)
                return self._parse(resp.json(), model), latency
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < settings.upstream_max_retries:
                    await asyncio.sleep(0.25 * (2 ** attempt))
                    continue
                raise UpstreamError(504, f"transport error: {exc}", self.name) from exc
        raise UpstreamError(500, f"exhausted retries: {last_exc}", self.name)

    @staticmethod
    def _parse(raw: Dict[str, Any], model: str) -> ChatResult:
        # `content` is a list of typed blocks; concatenate the text ones.
        blocks = raw.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = raw.get("usage") or {}
        pt = int(usage.get("input_tokens", 0))
        ct = int(usage.get("output_tokens", 0))
        return ChatResult(
            content=text,
            finish_reason=raw.get("stop_reason") or "stop",
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
            model=raw.get("model", model),
            upstream_id=raw.get("id"),
        )

    async def list_models(self) -> List[str]:
        if self._client is None:
            return []
        try:
            resp = await self._client.get("/models")
            resp.raise_for_status()
            return [m["id"] for m in resp.json().get("data", [])]
        except Exception:
            return []
