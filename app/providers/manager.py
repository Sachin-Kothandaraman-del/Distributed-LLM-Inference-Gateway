"""Provider manager.

Instantiates every supported provider, enables the ones that have an API key,
and dispatches chat requests by provider name. Disabled providers (no key) stay
registered so the catalogue and chat UI can show them as "available with a key"
— the router simply skips them.
"""
from __future__ import annotations

import logging
from typing import Dict, List

from app.config import settings
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.base import Provider, UpstreamError
from app.providers.gemini_provider import GeminiProvider
from app.providers.groq_provider import GroqProvider
from app.providers.openai_provider import OpenAIProvider

log = logging.getLogger("gateway.providers")


class ProviderManager:
    def __init__(self) -> None:
        self._providers: Dict[str, Provider] = {
            "groq": GroqProvider(api_key=settings.groq_api_key, base_url=settings.groq_base_url),
            "openai": OpenAIProvider(
                api_key=settings.openai_api_key, base_url=settings.openai_base_url
            ),
            "gemini": GeminiProvider(
                api_key=settings.gemini_api_key, base_url=settings.gemini_base_url
            ),
            "anthropic": AnthropicProvider(
                api_key=settings.anthropic_api_key, base_url=settings.anthropic_base_url
            ),
        }

    def get(self, name: str) -> Provider:
        p = self._providers.get(name)
        if p is None:
            raise UpstreamError(500, f"unknown provider '{name}'", name)
        return p

    def is_enabled(self, name: str) -> bool:
        p = self._providers.get(name)
        return p is not None and p.enabled

    def enabled_names(self) -> set[str]:
        return {n for n, p in self._providers.items() if p.enabled}

    async def startup(self) -> None:
        for name, p in self._providers.items():
            if p.enabled:
                await p.startup()
                log.info("Provider '%s' enabled.", name)
            else:
                log.info("Provider '%s' registered but disabled (no API key).", name)

    async def shutdown(self) -> None:
        for p in self._providers.values():
            await p.shutdown()

    async def discover(self) -> Dict[str, List[str]]:
        """Per-provider live model lists, for startup reconciliation."""
        out: Dict[str, List[str]] = {}
        for name, p in self._providers.items():
            if p.enabled:
                out[name] = await p.list_models()
        return out

    def status(self) -> List[dict]:
        """Provider/enabled/model summary for the UI's provider pills."""
        from app.router.registry import registry  # local import avoids a cycle

        result = []
        for name, p in self._providers.items():
            models = [m.id for m in registry.all() if m.provider == name]
            result.append({"provider": name, "enabled": p.enabled, "models": models})
        return result


provider_manager = ProviderManager()
