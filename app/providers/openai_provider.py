"""OpenAI upstream client.

OpenAI is the reference Chat Completions API, so this is a thin subclass of
OpenAICompatProvider. Enabled only when OPENAI_API_KEY is set.
"""
from __future__ import annotations

from app.providers.base import OpenAICompatProvider


class OpenAIProvider(OpenAICompatProvider):
    name = "openai"
