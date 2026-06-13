"""Provider abstraction.

A `Provider` turns a normalized chat request into a normalized `ChatResult`,
hiding each upstream's wire format from the rest of the gateway. The gateway
never branches on *who* served a request — it only ever sees a `ChatResult`.

Two families cover all four backends:

  * `OpenAICompatProvider` — any upstream that speaks the OpenAI Chat
    Completions wire format: Groq, OpenAI, and Google Gemini (via its
    OpenAI-compatible endpoint). Subclasses just set `name` and are constructed
    with the right base_url + key.
  * `AnthropicProvider` — Claude's native /v1/messages API, which has a
    different request and response shape (see anthropic_provider.py).

Cross-cutting concerns live in the base: bounded-timeout HTTP with retry on
transient errors, single-flight coalescing of identical in-flight requests, and
upstream-latency metrics. Because each provider instance owns its own in-flight
map, coalescing keys never collide across providers.
"""
from __future__ import annotations

import abc
import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.config import settings
from app.metrics import UPSTREAM_LATENCY
from app.schemas import ChatMessage


class UpstreamError(RuntimeError):
    """Raised when a provider's upstream call fails. Carries an HTTP status the
    gateway can surface to the caller."""

    def __init__(self, status_code: int, detail: str, provider: str = "") -> None:
        super().__init__(f"{provider or 'upstream'} error {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail
        self.provider = provider


@dataclass
class ChatResult:
    """Normalized, provider-agnostic chat completion."""

    content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    upstream_id: Optional[str] = None


class Provider(abc.ABC):
    """Base class for all upstream providers."""

    name: str = "provider"

    def __init__(self, *, api_key: str, base_url: str) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._client: Optional[httpx.AsyncClient] = None

    @property
    def enabled(self) -> bool:
        """A provider is usable only if it has an API key configured."""
        return bool(self.api_key)

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    async def startup(self) -> None:
        if not self.enabled:
            return
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=settings.upstream_timeout_s,
            headers=self._headers(),
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=32),
        )

    async def shutdown(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    @abc.abstractmethod
    async def chat(
        self,
        model: str,
        messages: List[ChatMessage],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Tuple[ChatResult, float]:
        """Return (normalized result, upstream latency seconds)."""

    async def list_models(self) -> List[str]:
        """Best-effort model discovery for startup reconciliation."""
        return []


class OpenAICompatProvider(Provider):
    """Talks the OpenAI Chat Completions wire format (`POST /chat/completions`).

    Covers Groq, OpenAI, and Gemini's OpenAI-compatible endpoint. Subclasses
    only differ by `name`, base_url, and key.
    """

    def __init__(self, *, api_key: str, base_url: str) -> None:
        super().__init__(api_key=api_key, base_url=base_url)
        self._inflight: Dict[str, asyncio.Future] = {}
        self._inflight_lock = asyncio.Lock()

    @staticmethod
    def _coalesce_key(
        model: str, messages: List[ChatMessage], temperature: float, max_tokens: Optional[int]
    ) -> str:
        raw = json.dumps(
            {
                "m": model,
                "t": temperature,
                "mt": max_tokens,
                "msgs": [(x.role, x.content) for x in messages],
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    async def chat(self, model, messages, temperature=0.7, max_tokens=None):
        # Deterministic requests (temperature == 0) are eligible for single-flight
        # coalescing; sampled ones are not, since callers expect variety.
        if temperature != 0.0:
            return await self._do_chat(model, messages, temperature, max_tokens)

        key = self._coalesce_key(model, messages, temperature, max_tokens)
        async with self._inflight_lock:
            existing = self._inflight.get(key)
            if existing is not None:
                return await existing
            fut: asyncio.Future = asyncio.get_event_loop().create_future()
            self._inflight[key] = fut
        try:
            result = await self._do_chat(model, messages, temperature, max_tokens)
            if not fut.done():
                fut.set_result(result)
            return result
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            async with self._inflight_lock:
                self._inflight.pop(key, None)

    def _build_body(self, model, messages, temperature, max_tokens) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        return body

    async def _do_chat(self, model, messages, temperature, max_tokens):
        if self._client is None:
            raise UpstreamError(503, f"provider '{self.name}' is not configured", self.name)
        body = self._build_body(model, messages, temperature, max_tokens)

        last_exc: Optional[Exception] = None
        for attempt in range(settings.upstream_max_retries + 1):
            start = time.perf_counter()
            try:
                resp = await self._client.post("/chat/completions", json=body)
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
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = raw.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        tt = int(usage.get("total_tokens", pt + ct))
        return ChatResult(
            content=msg.get("content") or "",
            finish_reason=choice.get("finish_reason") or "stop",
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=tt,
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
            return []  # discovery is best-effort
