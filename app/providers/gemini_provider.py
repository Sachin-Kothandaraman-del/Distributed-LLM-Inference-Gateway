"""Google Gemini upstream client.

Gemini exposes an OpenAI-compatible endpoint
(`https://generativelanguage.googleapis.com/v1beta/openai`) that accepts the
same `/chat/completions` request shape and bearer auth, so it reuses the
OpenAICompatProvider machinery unchanged for chat. Enabled only when
GEMINI_API_KEY is set.

The one quirk is model discovery: Gemini's `/models` returns ids prefixed with
`models/` (e.g. `models/gemini-2.0-flash`). We strip that prefix so the ids line
up with our bare catalogue ids — otherwise startup reconciliation would think
Gemini serves none of our models and drop the whole catalogue.
"""
from __future__ import annotations

from typing import List

from app.providers.base import OpenAICompatProvider


class GeminiProvider(OpenAICompatProvider):
    name = "gemini"

    async def list_models(self) -> List[str]:
        ids = await super().list_models()
        return [i[len("models/"):] if i.startswith("models/") else i for i in ids]
