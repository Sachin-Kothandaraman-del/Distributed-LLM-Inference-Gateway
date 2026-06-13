"""Server-side conversation store (Redis).

Conversations persist across reloads and are the source of truth for context +
history. Each assistant turn records the model/provider that produced it, which
is what lets the gateway escalate *above* the last model when a user is
dissatisfied.

Layout (per tenant, so conversations are isolated):
  conv:meta:<tenant>:<id>   JSON  {id, title, created_at, updated_at}
  conv:msgs:<tenant>:<id>   JSON  [ {role, content, model?, provider?, ...} ]
  conv:index:<tenant>       ZSET  id -> updated_at (for recency-ordered listing)

Everything carries a TTL so storage stays bounded.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import List, Optional

from app.config import settings
from app.redis_client import get_redis

_META = "conv:meta:"
_MSGS = "conv:msgs:"
_INDEX = "conv:index:"


def _meta_key(t: str, c: str) -> str:
    return f"{_META}{t}:{c}"


def _msgs_key(t: str, c: str) -> str:
    return f"{_MSGS}{t}:{c}"


def _index_key(t: str) -> str:
    return f"{_INDEX}{t}"


async def create(tenant_id: str, title: str) -> str:
    cid = uuid.uuid4().hex[:16]
    now = time.time()
    meta = {"id": cid, "title": (title or "New chat")[:60], "created_at": now, "updated_at": now}
    r = get_redis()
    ttl = settings.conversation_ttl_s
    pipe = r.pipeline()
    pipe.set(_meta_key(tenant_id, cid), json.dumps(meta), ex=ttl)
    pipe.set(_msgs_key(tenant_id, cid), json.dumps([]), ex=ttl)
    pipe.zadd(_index_key(tenant_id), {cid: now})
    await pipe.execute()
    return cid


async def get(tenant_id: str, cid: str) -> Optional[dict]:
    r = get_redis()
    meta_raw = await r.get(_meta_key(tenant_id, cid))
    if not meta_raw:
        return None
    msgs_raw = await r.get(_msgs_key(tenant_id, cid))
    meta = json.loads(meta_raw)
    meta["messages"] = json.loads(msgs_raw) if msgs_raw else []
    return meta


async def append_turn(tenant_id: str, cid: str, turn: dict) -> None:
    r = get_redis()
    meta_raw = await r.get(_meta_key(tenant_id, cid))
    if not meta_raw:
        return  # conversation expired or was deleted
    meta = json.loads(meta_raw)
    msgs_raw = await r.get(_msgs_key(tenant_id, cid))
    msgs = json.loads(msgs_raw) if msgs_raw else []
    msgs.append({**turn, "ts": time.time()})

    now = time.time()
    meta["updated_at"] = now
    if meta.get("title", "New chat") == "New chat" and turn.get("role") == "user":
        meta["title"] = (turn.get("content") or "New chat")[:60]

    ttl = settings.conversation_ttl_s
    pipe = r.pipeline()
    pipe.set(_meta_key(tenant_id, cid), json.dumps(meta), ex=ttl)
    pipe.set(_msgs_key(tenant_id, cid), json.dumps(msgs), ex=ttl)
    pipe.zadd(_index_key(tenant_id), {cid: now})
    await pipe.execute()


async def list_for(tenant_id: str, limit: int = 50) -> List[dict]:
    r = get_redis()
    ids = await r.zrevrange(_index_key(tenant_id), 0, limit - 1)
    out: List[dict] = []
    for cid in ids:
        meta_raw = await r.get(_meta_key(tenant_id, cid))
        if meta_raw:
            out.append(json.loads(meta_raw))
        else:
            await r.zrem(_index_key(tenant_id), cid)  # prune expired entries
    return out


async def delete(tenant_id: str, cid: str) -> None:
    r = get_redis()
    pipe = r.pipeline()
    pipe.delete(_meta_key(tenant_id, cid))
    pipe.delete(_msgs_key(tenant_id, cid))
    pipe.zrem(_index_key(tenant_id), cid)
    await pipe.execute()
