"""Tiny demo driver. Fires a few requests to show off the gateway:
  * a cache MISS then a near-duplicate that should be a semantic cache HIT,
  * tier-based routing (no explicit model),
  * a burst that trips the rate limiter.

Usage:
    python -m scripts.demo            # against http://localhost:8000
    GATEWAY_URL=... API_KEY=... python -m scripts.demo
"""
import asyncio
import os

import httpx

GATEWAY = os.getenv("GATEWAY_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "sk-acme-demo-key")
HEADERS = {"Authorization": f"Bearer {API_KEY}"}


async def ask(client, content, tier="fast", cache=True, temperature=0.0):
    r = await client.post(
        f"{GATEWAY}/v1/chat/completions",
        headers=HEADERS,
        json={
            "tier": tier,
            "cache": cache,
            "temperature": temperature,
            "messages": [{"role": "user", "content": content}],
        },
    )
    return r


async def main():
    async with httpx.AsyncClient(timeout=60) as client:
        print("== 1) first ask (expect cache miss, routed) ==")
        r = await ask(client, "What is the capital of France?")
        j = r.json()
        print(f"  model={j.get('model')} cached={j.get('cached')} "
              f"tier={j.get('routed_from_tier')} cost=${j.get('estimated_cost_usd')}")

        print("== 2) paraphrase (expect semantic cache HIT) ==")
        r = await ask(client, "Tell me the capital city of France, please.")
        j = r.json()
        print(f"  cached={j.get('cached')} similarity={j.get('cache_similarity')}")

        print("== 3) quality tier routing ==")
        r = await ask(client, "Write a haiku about distributed systems.", tier="quality")
        j = r.json()
        print(f"  model={j.get('model')} tier={j.get('routed_from_tier')}")

        print("== 4) burst to trip rate limiter ==")
        results = await asyncio.gather(
            *[ask(client, f"unique prompt {i}", cache=False) for i in range(30)],
            return_exceptions=True,
        )
        codes = {}
        for res in results:
            if isinstance(res, Exception):
                codes["exc"] = codes.get("exc", 0) + 1
            else:
                codes[res.status_code] = codes.get(res.status_code, 0) + 1
        print(f"  status code distribution: {codes}")


if __name__ == "__main__":
    asyncio.run(main())
