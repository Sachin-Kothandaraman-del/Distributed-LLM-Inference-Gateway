"""Groq upstream client.

Groq serves an OpenAI-compatible Chat Completions API, so it's a thin subclass
of OpenAICompatProvider — the base handles HTTP, retries, single-flight
coalescing, normalization, and model discovery.
"""
from __future__ import annotations

from app.providers.base import OpenAICompatProvider


class GroqProvider(OpenAICompatProvider):
    name = "groq"
