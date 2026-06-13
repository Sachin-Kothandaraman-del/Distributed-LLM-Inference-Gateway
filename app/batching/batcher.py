"""Dynamic request batching for the embedding step.

Computing sentence embeddings one prompt at a time wastes the model's
vectorized throughput. This batcher collects embedding requests arriving
within a short window (`batch_max_delay_ms`) or until `batch_max_size` is
reached, runs them through the encoder in a single forward pass off the event
loop, and fans the results back to each awaiting caller.

This is the gateway-appropriate analogue of vLLM-style continuous batching:
since token generation happens on Groq's side, the batchable local work is
embedding computation (and, by the cache layer, in-flight request coalescing).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Callable, List

import numpy as np

from app.config import settings
from app.metrics import EMBED_BATCH_SIZE


@dataclass
class _PendingItem:
    text: str
    future: asyncio.Future = field(default_factory=asyncio.Future)


class EmbeddingBatcher:
    def __init__(
        self,
        encode_fn: Callable[[List[str]], np.ndarray],
        max_size: int | None = None,
        max_delay_ms: int | None = None,
    ) -> None:
        # encode_fn is synchronous (model.encode); we run it in a thread.
        self._encode_fn = encode_fn
        self._max_size = max_size or settings.batch_max_size
        self._max_delay = (max_delay_ms or settings.batch_max_delay_ms) / 1000.0
        self._queue: asyncio.Queue[_PendingItem] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="embedding-batcher")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def embed(self, text: str) -> np.ndarray:
        item = _PendingItem(text=text)
        await self._queue.put(item)
        return await item.future

    async def _collect_batch(self) -> List[_PendingItem]:
        first = await self._queue.get()
        batch = [first]
        deadline = asyncio.get_event_loop().time() + self._max_delay
        while len(batch) < self._max_size:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                break
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                batch.append(item)
            except asyncio.TimeoutError:
                break
        return batch

    async def _run(self) -> None:
        while True:
            batch = await self._collect_batch()
            texts = [it.text for it in batch]
            EMBED_BATCH_SIZE.observe(len(batch))
            try:
                # Offload the CPU-bound encode to a worker thread.
                vectors = await asyncio.to_thread(self._encode_fn, texts)
                for it, vec in zip(batch, vectors):
                    if not it.future.done():
                        it.future.set_result(np.asarray(vec, dtype="float32"))
            except Exception as exc:  # propagate to every waiter in the batch
                for it in batch:
                    if not it.future.done():
                        it.future.set_exception(exc)
