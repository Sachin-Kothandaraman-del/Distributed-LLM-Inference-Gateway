"""Semantic caching layer.

Flow on a request:
  1. Build a cache key text from (model-agnostic) prompt content.
  2. Embed it (via the dynamic batcher) -> L2-normalized vector.
  3. Search the FAISS index for the nearest stored prompt.
  4. If cosine similarity >= threshold AND the payload is still live in Redis,
     serve the cached completion. Otherwise it's a miss.

Design notes
------------
* FAISS holds vectors keyed by an integer id; the actual response payloads live
  in Redis (`cache:payload:<id>`) with a TTL so memory is bounded and entries
  expire. The id<->key bookkeeping is kept in Redis too so the index can be
  rebuilt after a restart.
* We use IndexIDMap over IndexFlatIP with normalized vectors, so inner product
  == cosine similarity. Flat index is exact; for >~1M vectors swap in
  IndexIVFFlat. The index is guarded by a lock since FAISS isn't thread-safe
  for concurrent add/search.
* Embeddings are cached by content hash so identical prompts skip the encoder.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

from app.batching.batcher import EmbeddingBatcher
from app.config import settings
from app.metrics import CACHE_LOOKUPS, CACHE_SIMILARITY, CACHE_SIZE
from app.redis_client import get_redis
from app.schemas import ChatMessage

_PAYLOAD_PREFIX = "cache:payload:"
_NEXTID_KEY = "cache:nextid"
_IDMAP_KEY = "cache:idmap"  # hash: id -> payload_key (for rebuild)


def _normalize(vecs: np.ndarray) -> np.ndarray:
    import faiss

    vecs = np.atleast_2d(vecs.astype("float32"))
    faiss.normalize_L2(vecs)
    return vecs


def messages_to_key(messages: List[ChatMessage]) -> str:
    """Canonical text used for semantic comparison.

    We include system + user/assistant turns so context differences produce
    different cache neighborhoods, but ignore volatile fields. The last user
    turn dominates similarity in practice, which is the desired behavior.
    """
    return "\n".join(f"{m.role}: {m.content.strip()}" for m in messages)


class SemanticCache:
    def __init__(self) -> None:
        self._model = None  # SentenceTransformer, lazily loaded
        self._index = None  # faiss.IndexIDMap, lazily loaded
        self._batcher: Optional[EmbeddingBatcher] = None
        self._lock = threading.Lock()
        self._embed_memo: dict[str, np.ndarray] = {}

    # ---- lifecycle -------------------------------------------------------
    async def startup(self) -> None:
        if not settings.cache_enabled:
            return
        import faiss
        from sentence_transformers import SentenceTransformer

        # Load embedding model (blocking) off the event loop.
        self._model = await asyncio.to_thread(SentenceTransformer, settings.embedding_model)
        base = faiss.IndexFlatIP(settings.embedding_dim)
        self._index = faiss.IndexIDMap(base)
        self._load_index()
        self._batcher = EmbeddingBatcher(self._encode_sync)
        self._batcher.start()
        CACHE_SIZE.set(self._index.ntotal)

    async def shutdown(self) -> None:
        if self._batcher:
            await self._batcher.stop()
        self._save_index()

    # ---- persistence -----------------------------------------------------
    def _load_index(self) -> None:
        import faiss

        path = settings.faiss_index_path
        if os.path.exists(path):
            try:
                loaded = faiss.read_index(path)
                self._index = faiss.IndexIDMap(loaded) if not isinstance(
                    loaded, faiss.IndexIDMap
                ) else loaded
            except Exception:
                pass  # corrupt index -> start fresh

    def _save_index(self) -> None:
        if self._index is None:
            return
        import faiss

        path = settings.faiss_index_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            faiss.write_index(self._index, path)
        except Exception:
            pass

    # ---- embedding -------------------------------------------------------
    def _encode_sync(self, texts: List[str]) -> np.ndarray:
        assert self._model is not None
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=False)
        return _normalize(np.asarray(vecs))

    async def _embed(self, text: str) -> np.ndarray:
        h = hashlib.sha256(text.encode()).hexdigest()
        memo = self._embed_memo.get(h)
        if memo is not None:
            return memo
        assert self._batcher is not None
        vec = await self._batcher.embed(text)
        vec = _normalize(vec)[0]
        # Bound the memo so it can't grow unbounded.
        if len(self._embed_memo) < 10_000:
            self._embed_memo[h] = vec
        return vec

    # ---- lookup / store --------------------------------------------------
    async def lookup(
        self, messages: List[ChatMessage], scope: str
    ) -> Optional[Tuple[dict, float]]:
        """Look up a cached completion within `scope`.

        `scope` (e.g. "<tenant_id>|<tier>") isolates entries so one tenant's
        answer is never served to another, and a cheap-tier answer never
        satisfies a quality-tier request. We search the top-k nearest vectors
        and return the best one whose stored scope matches — a single top-1
        search could otherwise miss a same-scope neighbor sitting just behind a
        closer out-of-scope vector.
        """
        if not settings.cache_enabled or self._index is None:
            return None
        key_text = messages_to_key(messages)
        vec = await self._embed(key_text)
        query = vec.reshape(1, -1)

        with self._lock:
            if self._index.ntotal == 0:
                CACHE_LOOKUPS.labels(result="miss").inc()
                return None
            k = min(5, self._index.ntotal)
            sims, ids = self._index.search(query, k)

        r = get_redis()
        for sim_raw, id_raw in zip(sims[0], ids[0]):
            sim = float(sim_raw)
            cand_id = int(id_raw)
            if cand_id < 0 or sim < settings.cache_similarity_threshold:
                break  # neighbors are sorted by similarity; nothing better remains
            payload = await r.get(f"{_PAYLOAD_PREFIX}{cand_id}")
            if payload is None:
                continue  # vector outlived its payload (TTL)
            entry = json.loads(payload)
            if entry.get("_scope") != scope:
                continue  # different tenant/tier — not a hit for this caller
            CACHE_LOOKUPS.labels(result="hit").inc()
            CACHE_SIMILARITY.observe(sim)
            return entry["data"], sim

        CACHE_LOOKUPS.labels(result="miss").inc()
        return None

    async def store(self, messages: List[ChatMessage], scope: str, payload: dict) -> None:
        if not settings.cache_enabled or self._index is None:
            return
        key_text = messages_to_key(messages)
        vec = await self._embed(key_text)

        r = get_redis()
        entry_id = int(await r.incr(_NEXTID_KEY))
        await r.set(
            f"{_PAYLOAD_PREFIX}{entry_id}",
            json.dumps({"_scope": scope, "data": payload}),
            ex=settings.cache_ttl_s,
        )
        await r.hset(_IDMAP_KEY, str(entry_id), f"{_PAYLOAD_PREFIX}{entry_id}")

        with self._lock:
            self._index.add_with_ids(
                vec.reshape(1, -1), np.array([entry_id], dtype="int64")
            )
            ntotal = self._index.ntotal
            # Soft prune: if we exceed the cap, drop the oldest ids.
            if ntotal > settings.cache_max_entries:
                drop = ntotal - settings.cache_max_entries
                oldest = np.array(
                    range(entry_id - ntotal + 1, entry_id - ntotal + 1 + drop),
                    dtype="int64",
                )
                self._index.remove_ids(oldest)
        CACHE_SIZE.set(self._index.ntotal)


semantic_cache = SemanticCache()
