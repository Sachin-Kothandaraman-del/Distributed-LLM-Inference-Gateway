"""Disapproval detection.

When a user replies to an assistant answer, decide whether that reply expresses
dissatisfaction ("that's wrong", "nope", "are you sure?", "not what I asked").
If so, the gateway re-answers the turn with a higher-quality model.

Primary path: a cheap LLM classifier — the cheapest routable model reads the
previous answer + the new message and returns YES/NO. It's robust to arbitrary
phrasing, costs a fraction of a cent, and runs in ~50ms. If no provider is
configured or the call fails, we fall back to a keyword heuristic so detection
degrades gracefully instead of breaking the turn.
"""
from __future__ import annotations

import logging

from app.providers.manager import provider_manager
from app.router.registry import registry
from app.schemas import ChatMessage

log = logging.getLogger("gateway.intent")

_SYS = "You are a strict intent classifier. Reply with exactly one word: YES or NO."

# Fallback only — used when no model is available or the classifier errors.
_KEYWORDS = (
    "wrong", "incorrect", "not right", "not correct", "that's not", "thats not",
    "nope", "no that", "isn't right", "isnt right", "doesn't", "doesnt",
    "not what i", "try again", "bad answer", "not good", "not helpful", "useless",
    "makes no sense", "are you sure", "that's false", "thats false", "rubbish",
    "wrong answer", "be better", "do better",
)


def _keyword_disapproval(msg: str) -> bool:
    m = msg.lower().strip()
    if m in ("no", "nope", "wrong", "incorrect"):
        return True
    return any(k in m for k in _KEYWORDS)


def _classifier_spec():
    routable = registry.routable()
    if not routable:
        return None
    return min(routable, key=lambda s: s.blended_price())


async def is_disapproval(prev_answer: str, user_msg: str) -> bool:
    spec = _classifier_spec()
    if spec is None:
        return _keyword_disapproval(user_msg)

    prompt = (
        f"PREVIOUS ASSISTANT ANSWER:\n{prev_answer[:1000]}\n\n"
        f"USER'S NEW MESSAGE:\n{user_msg[:500]}\n\n"
        "Does the user's new message express dissatisfaction with the previous "
        "answer — i.e., they think it is wrong, inadequate, or they want a better "
        "answer? Reply YES or NO."
    )
    messages = [
        ChatMessage(role="system", content=_SYS),
        ChatMessage(role="user", content=prompt),
    ]
    try:
        provider = provider_manager.get(spec.provider)
        result, _ = await provider.chat(
            model=spec.id, messages=messages, temperature=0.0, max_tokens=5
        )
        return result.content.strip().upper().startswith("Y")
    except Exception as exc:  # network / provider error — don't break the turn
        log.warning("disapproval classifier failed (%s); using keyword fallback", exc)
        return _keyword_disapproval(user_msg)
