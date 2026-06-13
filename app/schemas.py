"""API schemas. The chat endpoint is intentionally OpenAI/Groq-compatible so
existing client SDKs can point at the gateway by only changing base_url.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionRequest(BaseModel):
    # `model` is optional: if omitted, the gateway routes by `tier`.
    model: Optional[str] = None
    tier: Optional[Literal["fast", "balanced", "quality"]] = None
    messages: List[ChatMessage]
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    stream: bool = False

    # If set, the gateway loads this conversation's stored history as context,
    # appends the messages above, and persists the exchange. Omit to start a new
    # conversation (the id is returned in the response).
    conversation_id: Optional[str] = None

    # Gateway-specific knobs (ignored by upstream).
    sla_ms: Optional[float] = Field(
        default=None, description="Max acceptable p95 latency in ms; overrides tier budget."
    )
    cache: bool = Field(default=True, description="Allow serving from semantic cache.")


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatChoice]
    usage: Usage

    # Gateway metadata (non-standard, useful for debugging / clients).
    provider: Optional[str] = None
    cached: bool = False
    cache_similarity: Optional[float] = None
    routed_from_tier: Optional[str] = None
    estimated_cost_usd: float = 0.0

    # Conversation + feedback-routing metadata.
    conversation_id: Optional[str] = None
    escalated: bool = False              # rerouted up because the user was unhappy
    escalated_from: Optional[str] = None  # model whose answer was rejected


class TenantConfig(BaseModel):
    tenant_id: str
    api_key: str
    rate_rps: float
    rate_burst: int
    daily_token_quota: int
    allowed_tiers: List[str] = Field(default_factory=lambda: ["fast", "balanced", "quality"])
